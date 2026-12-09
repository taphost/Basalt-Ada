// src/models/qwen4exp/serve/prompt.cpp - prompt operations for the persistent engine.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/prefill/chunk_plan.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_engine.hpp"

namespace basalt::models::qwen4exp::serve {

namespace {
// The ring depth of a read laid out for an idle card: deeper than any chunk needs, so the layout takes its own.
constexpr int kFullRing = 1 << 20;
}  // namespace

int64_t QfnEngine::part_slots(const PfPart& p, int64_t c) {
    return serve_loans::cache_slots_for(*p.cache, basalt::prefill::Prefill::bytes_needed(g, *p.ses, c));
}

uint64_t QfnEngine::part_bytes(const PfPart& p, int32_t first) {
    basalt::core::ExpertCache& xc = *p.cache;
    return xc.slot_offsets() ? (uint64_t) (xc.bytes() - (int64_t) xc.slot_offsets()[first])
                             : (uint64_t) (xc.slots() - first) *
                                   (uint64_t) basalt::kernels::cpu::expert_layout().max_blob;
}

// A layer split's prompt paths, one per stage, each handing its chunk's rows to the next.  A stage's cache is sized
// before its prompt path's own buffers are priced, so a chunk that does not fit is tried one size smaller, down to
// 512 tokens, instead of stopping the start.
int QfnEngine::init_prompt_paths() {   // 0: ready; 1: failed (err set); 2: failed with "do not fit"
    for (size_t i = 0; i < stages.size(); ++i) {
        GpuStage& st = *stages[i];
        st.sp.set_stage(st.lb, i + 1 < stages.size() ? st.le : -1, i + 1 < stages.size() ? &stages[i + 1]->sp : nullptr);
        const basalt::core::OnDevice on(st.dev);
        void* sb = nullptr;              // this stage's own loan, out of its own cache
        uint64_t sbb = 0;
        // `first < 0`: no loan was taken (nothing was lendable), so this stage allocates its own buffers
        if (i + 1 < pf_parts.size() && pf_parts[i + 1].first >= 0) {
            sb = st.cache.device_slot(pf_parts[i + 1].first);
            sbb = part_bytes(pf_parts[i + 1], pf_parts[i + 1].first);
        }
        if (!st.sp.init(st.wt, g, st.ss, srcp, &st.cache, host_res.data(), o.prefill_chunk, (void*) st.stream,
                        err, sb, sbb)) {
            err = "layer split, CUDA" + std::to_string(st.dev) + " prompt path: " + err;
            return err.find("do not fit") != std::string::npos ? 2 : 1;
        }
    }
    if (multi_gpu) sp.set_stage(0, split_at[0], &stages[0]->sp);
    if (!multi_gpu && o.batch <= 0 && !o.no_pool) { sp.set_cpu_pool(&pool); sp.set_cpu_share(o.prefill_cpu_share); }   // the pool is idle while a prompt is read
    if (!sp.init(wt, g, ss, srcp, &xcache, host_res.data(), o.prefill_chunk, main_cs, err, borrow, borrow_bytes))
        return err.find("do not fit") != std::string::npos ? 2 : 1;
    return 0;
}

// ---- the prompt-time split's stages on the tier cards.  A stage's place, from the end of its tier's slots: the
// weights, the session (for the whole context here; for its prompt's cells and layers at each read), then the
// prompt buffers.  The layout is made over live slots and writes nothing until a read lends them.
bool QfnEngine::split_region(PromptStage& st, int64_t cells, int64_t chunk, int64_t l0, int64_t l1, uint8_t*& w_at, uint8_t*& s_at, uint8_t*& b_at) {
    const basalt::core::ExpertCache& pc = st.tier->cache();
    uint8_t* base = const_cast<uint8_t*>(pc.device_slot(0));
    auto down = [](uint8_t* p) { return (uint8_t*) ((uintptr_t) p & ~(uintptr_t) 255); };
    w_at = down(base + pc.bytes() - st.image_bytes);
    s_at = down(w_at - basalt::core::prompt_session_bytes(g, cells, l0, l1));
    basalt::core::prompt_session_carve(g, cells, K, s_at, st.ss, l0, l1);
    b_at = down(s_at - basalt::prefill::Prefill::bytes_needed(g, st.ss, chunk));
    // the loan leaves the tier a tenth of its slots, as the main card's
    return b_at >= base + pc.bytes() / 10;
}

int QfnEngine::init_prompt() {
    if ((!no_spec && (o.spec < 2 || (o.mtp.empty() && !o.dflash2))) || o.prefill_chunk <= 0 ||
        (graph_hits && (thits.d_res == nullptr || host_res.empty()))) {
        basalt::log::error("basalt serve", "needs --spec T (0 for none; T >= 2 also needs the model's draft layer) "
                             "and --prefill CHUNK (and a fillable "
                             "--expert-cache; the graphed hit path additionally needs an expert profile)");
        return 2;
    }

    borrow = nullptr;
    borrow_bytes = 0;
    lend_first = -1;          // the first slot the prompt path may borrow (its largest chunk)

    // a cache too small to lend the prompt path its buffers would make it allocate them on top - on a card
    // whose cache already filled its reserve, that is the over-subscription the auto sizing avoids - so the
    // chunk is the largest one every participant can lend (a smaller chunk only reads slower)
    if (pf_borrow && d_res != nullptr) {
        pf_parts.push_back({&xcache, &ss, &sp, -1, 0, multi_gpu ? split_at[0] : g.n_layers, -1, -1, 0, {}});
        for (auto& st : stages)
            pf_parts.push_back({&st->cache, &st->ss, &st->sp, st->dev, st->lb, st->le, -1, -1, 0, {}});
        // The two tests plan_lend makes for CUDA0 alone, one participant at a time: a loan must leave the
        // 128-slot floor.  The percentage cap is an auto-chunk rule and only the auto scan applies it - an
        // explicit --prefill is the operator's number, and a loan of it only has to fit.  With one participant
        // (no split) this reduces to plan_lend exactly, so the single-GPU loan is unchanged from main.
        auto fits_one = [&](const PfPart& p, int64_t c, bool cap) -> bool {
            const int64_t k = part_slots(p, c);
            if (k <= 0 || k + 128 > p.cache->slots()) return false;
            return !(cap && k * 100 > auto_lend_pct * p.cache->slots());
        };
        // `only`: CUDA0's cache alone (what one GPU would choose, for the log below); null: every one
        auto fits = [&](int64_t c, bool cap, const PfPart* only = nullptr) -> bool {
            if (only != nullptr) return fits_one(*only, c, cap);
            for (const PfPart& p : pf_parts)
                if (!fits_one(p, c, cap)) return false;
            return true;
        };
        auto scan = [&](const PfPart* only) -> int64_t {
            if (!o.prefill_auto) {   // an explicit --prefill is the operator's number, and a loan of it only has to fit
                for (int64_t c = o.prefill_chunk; c >= 256; c /= 2)
                    if (fits(c, false, only)) return c;
                return 0;
            }
            // the largest chunk on the 256-token grid that `only` - or, with null, every stage - can lend, under
            // the operator's ceiling (auto_ceiling keeps a bare `auto` at 8192)
            return engine_local::biggest_chunk(auto_ceiling, [&](int64_t t) -> bool { return fits(t, true, only); });
        };
        const int64_t chunk = scan(nullptr);
        // A small card in a layer split caps every stage's chunk.  Named when it bites, so the regression is one
        // log line: each stage that cannot fund the chunk CUDA0 alone would read in.
        const int64_t alone = pf_parts.size() > 1 ? scan(&pf_parts[0]) : chunk;
        if (chunk > 0 && alone > chunk) {
            for (size_t i = 1; i < pf_parts.size(); ++i) {
                const PfPart& p = pf_parts[i];
                if (fits_one(p, alone, o.prefill_auto)) continue;
                const int dev = p.dev < 0 ? 0 : p.dev;
                cudaDeviceProp prop{};
                if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
                    (void) cudaGetLastError();
                    prop.name[0] = 0;
                }
                const std::string pct =
                    o.prefill_auto ? ", and lend at most " + std::to_string(auto_lend_pct) + "%" : "";
                basalt::log::warn("basalt serve", "prompt chunk %lld tokens, not %lld: CUDA%d (%s) "
                                     "has %lld expert-cache slots, and a %lld-token chunk borrows %lld of them "
                                     "(it must keep 128%s) - prompts read slower than on CUDA0 alone",
                             (long long) chunk, (long long) alone, dev, prop.name,
                             (long long) p.cache->slots(), (long long) alone,
                             (long long) part_slots(p, alone), pct.c_str());
            }
        }
        if (chunk > 0) {
            if (o.prefill_auto)
                // the resolved ring: a chunk under stream_all_min() gets the staging slots and those for copies
                // ahead of its routing.  This is what `init` lays out, and what the INFO line reports to the Monitor tab.
                basalt::log::info("basalt serve", "prompt chunk auto: %lld tokens, a %lld-slot ring",
                             (long long) chunk,
                             (long long) basalt::prefill::Prefill::ring_slots_for(chunk));
            else if (chunk != o.prefill_chunk)
                basalt::log::info("basalt serve", "prompt chunk %lld -> %lld tokens so its buffers fit in "
                                     "every expert cache", (long long) o.prefill_chunk, (long long) chunk);
            o.prefill_chunk = chunk;
            for (PfPart& p : pf_parts) {
                p.first = (int32_t) (p.cache->slots() - part_slots(p, chunk));
                p.first_now = p.first;
            }
            // a split stage whose card still has room for the chunk's buffers (its cache already holds every
            // expert of its layers, so auto stopped short of its VRAM) keeps them as its own instead of borrowing
            // cache slots: nothing of it is lent, streamed during the prompt or refilled after it.  Room = the
            // buffers + 1.5 GiB (the verify windows, the draft head, cuBLAS workspaces made after this).  Layer
            // splits only - one GPU keeps its loan.
            if (pf_parts.size() > 1) {
                for (PfPart& p : pf_parts) {
                    const basalt::core::OnDevice on(p.dev);
                    size_t fb = 0, tb = 0;
                    if (basalt::core::gpu_mem_info(&fb, &tb) != cudaSuccess) { (void) cudaGetLastError(); continue; }
                    const uint64_t need = basalt::prefill::Prefill::bytes_needed(g, *p.ses, chunk);
                    if ((uint64_t) fb >= need + (3ull << 29)) {
                        basalt::log::info("basalt serve", "  CUDA%d keeps its own prompt buffers (%.2f GiB of "
                                             "%.2f GiB free): no loan", p.dev < 0 ? 0 : p.dev,
                                     (double) need / 1073741824.0, (double) fb / 1073741824.0);
                        p.first = -1;
                        p.first_now = -1;
                    }
                }
            }
            lend_first = pf_parts[0].first;
            borrow = lend_first >= 0 ? xcache.device_slot(lend_first) : nullptr;
            borrow_bytes = lend_first >= 0 ? part_bytes(pf_parts[0], lend_first) : 0;
        } else if (o.prefill_auto) {
            o.prefill_chunk = 1024;   // nothing lendable: small buffers of its own
        } else if (pf_parts.size() > 1) {
            // An explicit chunk no stage can lend in full.  main falls back to the prompt path's own buffers
            // here and so do we, rather than refusing to start - but say what every stage has, because a split
            // stage that has to allocate these on top of a cache that already filled its VRAM will not fit,
            // and `init` would otherwise report only that the buffers do not fit.
            basalt::log::info("basalt serve", "no stage can lend the prompt path its %lld-token buffers, so "
                                 "each stage allocates its own:", (long long) o.prefill_chunk);
            for (const PfPart& p : pf_parts)
                basalt::log::info("basalt serve", "  CUDA%d has %lld slots, and a %lld-token chunk needs "
                                     "the last %lld of them", p.dev < 0 ? 0 : p.dev,
                             (long long) p.cache->slots(), (long long) o.prefill_chunk,
                             (long long) part_slots(p, o.prefill_chunk));
        }
    } else if (o.prefill_auto && d_res == nullptr) {
        o.prefill_chunk = 1024;   // no expert cache at all: small buffers of its own
    }
    any_loan = borrow != nullptr;
    for (size_t i = 1; i < pf_parts.size(); ++i) any_loan = any_loan || pf_parts[i].first >= 0;
    if (any_loan) {
        if (borrow != nullptr)
            basalt::log::info("basalt serve", "the prompt path borrows %lld CUDA0 cache slots (%.2f GiB)",
                         (long long) (xcache.slots() - lend_first), (double) borrow_bytes / 1073741824.0);
        for (size_t i = 1; i < pf_parts.size(); ++i)   // one loan per stage, from that stage's own cache
            if (pf_parts[i].first >= 0) basalt::log::info("basalt serve", "  CUDA%d prompt path borrows %lld of its %lld slots (%.2f GiB)",
                         pf_parts[i].dev, (long long) (pf_parts[i].cache->slots() - pf_parts[i].first),
                         (long long) pf_parts[i].cache->slots(),
                         (double) part_bytes(pf_parts[i], pf_parts[i].first) / 1073741824.0);
    } else {
        basalt::log::info("basalt serve", "the prompt path allocates its own buffers (too few cache slots to borrow)");
    }

    {
        // First by arithmetic: a prompt path without a loan allocates its buffers, so the chunk must leave headroom
        // on that device (a chunk that fits to the last MiB leaves the GEMM library nothing: its GEMMs would then
        // fail to launch).  `bytes_needed` is the same count `init` makes.
        const int64_t kHeadroom = 512ll << 20;
        auto own_fits = [&](int64_t c, int& dev_out, int64_t& need_out, int64_t& free_out) -> bool {
            for (size_t i = 0; i <= stages.size(); ++i) {
                const bool loan = i == 0 ? borrow != nullptr : (i < pf_parts.size() && pf_parts[i].first >= 0);
                if (loan) continue;
                const int dev = i == 0 ? -1 : stages[i - 1]->dev;
                const basalt::core::OnDevice on(dev);
                size_t fb = 0, tb = 0;
                basalt::core::gpu_mem_info(&fb, &tb);
                const int64_t need = (int64_t) basalt::prefill::Prefill::bytes_needed(g, i == 0 ? ss : stages[i - 1]->ss, c);
                if (need + kHeadroom > (int64_t) fb) {
                    dev_out = dev < 0 ? 0 : dev; need_out = need; free_out = (int64_t) fb;
                    return false;
                }
            }
            return true;
        };
        int dev = 0;
        int64_t need = 0, fb = 0;
        if (!own_fits(o.prefill_chunk, dev, need, fb)) {
            int64_t c = 0;
            for (const int64_t s : kStepChunks) {
                int d2 = 0;
                int64_t n2 = 0, f2 = 0;
                if (s < o.prefill_chunk && own_fits(s, d2, n2, f2)) { c = s; break; }
            }
            if (c > 0) {
                basalt::log::warn("basalt serve", "a %lld-token chunk's prompt buffers need %lld MiB on CUDA%d, "
                                     "%lld MiB free: %lld-token chunks", (long long) o.prefill_chunk,
                             (long long) (need >> 20), dev, (long long) (fb >> 20), (long long) c);
                o.prefill_chunk = c;
            }
        }
    }
    for (;;) {
        const int r = init_prompt_paths();
        if (r == 0) break;
        int64_t next = 0;
        for (const int64_t c : kStepChunks)
            if (c < o.prefill_chunk) { next = c; break; }
        if (r == 2 && next > 0) {
            basalt::log::warn("basalt serve", "%s: trying a %lld-token chunk", err.c_str(), (long long) next);
            // start the prompt paths over (a failed init may hold buffers), and consume the failed allocation's
            // error: it is sticky, and the next launch check would report "out of memory" for a kernel
            for (auto& stp : stages) {
                const basalt::core::OnDevice on(stp->dev);
                stp->sp.reset();
                (void) cudaGetLastError();
            }
            sp.reset();
            (void) cudaGetLastError();
            o.prefill_chunk = next;
            if (any_loan) {                  // smaller loans for the smaller chunk
                for (PfPart& p : pf_parts)
                    if (p.first >= 0) {
                        p.first = (int32_t) (p.cache->slots() - part_slots(p, next));
                        p.first_now = p.first;
                    }
                lend_first = pf_parts[0].first;
                borrow = lend_first >= 0 ? xcache.device_slot(lend_first) : nullptr;
                borrow_bytes = lend_first >= 0 ? part_bytes(pf_parts[0], lend_first) : 0;
            }
            err.clear();
            continue;
        }
        basalt::log::error("basalt serve", "%s", err.c_str());
        if (err.find("fit") != std::string::npos)   // say what frees VRAM
            basalt::log::error("basalt serve", "the GPU has too little free VRAM for the prompt path: move images "
                                 "to the CPU (--vision cpu) or off, close other programs using the GPU, use a shorter "
                                 "context, or read prompts in smaller chunks (--prefill 512)");
        return 1;
    }
    if (peer.valid() && o.peer_exclusive) sp.set_ring_peer(&peer);
    if (peer.valid()) {
        if (!sp.set_peer(&peer, err)) {   // the routed-only chunks' rows, up to kPeerSlowRows
            basalt::log::warn("basalt serve", "%s - the prompt path stays on the primary GPU", err.c_str());
            err.clear();
        }
        split_peer_rows = sp.peer_routed_rows_max();
    }

    // its buffers' and the hand-off buffers' size; a larger chunk reads on CUDA0
    split_chunk_max = read_cap();
    split_ready = split_stages >= 2 && !pstages.empty();
    // the longest chunk every stage's lent slots hold beside its weights and session: the prompt buffers of a chunk grow
    // with the expert format, so a card may take only a shorter chunk than the main card reads
    if (split_ready && split_chunk_max >= 4096) {
        const int64_t cells = std::min<int64_t>(o.max_context, kSplitRefCells);
        int64_t fit = 0;
        for (const int64_t c : {split_chunk_max, int64_t{24576}, int64_t{16384}, int64_t{12288}, int64_t{8192}, int64_t{6144},
                                int64_t{4096}}) {
            if (c > split_chunk_max) continue;
            bool all = true;
            for (const auto& stp : pstages) {
                uint8_t *w_at = nullptr, *s_at = nullptr, *b_at = nullptr;
                all = all && split_region(*stp, cells, c, stp->lo, stp->hi, w_at, s_at, b_at);
            }
            if (all) { fit = c; break; }
        }
        if (fit > 0 && fit < split_chunk_max) {
            basalt::log::info("basalt serve", "prompt split: chunks of at most %lld tokens fit the tier cards' slots",
                              (long long) fit);
            split_chunk_max = fit;
        }
        split_chunk_cap = split_chunk_max;
    }
    const int64_t hand_rows = basalt::prefill::split_hand_rows(
        split_chunk_max, o.prompt_split_finite_draft_rows());
    for (size_t j = 0; split_ready && j < pstages.size(); ++j) {
        PromptStage& st = *pstages[j];
        const basalt::core::OnDevice on(st.dev);
        size_t fb0 = 0, tb0 = 0;
        basalt::core::gpu_mem_info(&fb0, &tb0);
        uint8_t *w_at = nullptr, *s_at = nullptr, *b_at = nullptr;
        // (a read of the longest prompt the start sizes the regions for must fit; a longer one checks its own fit)
        bool ok = split_chunk_max >= 1024 &&
                  split_region(st, std::min<int64_t>(o.max_context, kSplitRefCells), split_chunk_max, st.lo, st.hi,
                               w_at, s_at, b_at);
        ok = ok && cudaStreamCreateWithFlags(&st.stream, cudaStreamNonBlocking) == cudaSuccess &&
             st.state_in.init(0, st.dev, 8u << 20, err) && st.state_back.init(st.dev, 0, 8u << 20, err);
        if (ok) {
            st.res.assign((size_t) (g.n_layers * g.n_expert), basalt::core::kNotResident);
            st.sp.set_stage(st.lo, -1, nullptr);
            ok = st.sp.init(st.wt, g, st.ss, srcp, &st.tier->cache(), st.res.data(), split_chunk_max,
                            (void*) st.stream, err, b_at, (uint64_t) (s_at - b_at));
        }
        // Intermediate stages retain the draft window in the same two pinned buffers as the main card.
        ok = ok && (j == 0 || st.sp.reserve_hand_off(hand_rows, err));
        // a read's kernels and small buffers load on the card outside the lent slots: a card without room for them
        // beside its stage declines here, before a read could fail on them
        constexpr size_t kStageFreeMin = 256ull << 20;
        size_t fb = 0, tb = 0;
        if (ok && basalt::core::gpu_mem_info(&fb, &tb) == cudaSuccess && fb < kStageFreeMin) {
            ok = false;
            err = std::to_string(fb >> 20) + " MiB free beside its stage, a read needs " +
                  std::to_string(kStageFreeMin >> 20) + "; --peer-reserve-mib";
        }
        if (ok) {
            st.sp.set_ring_remote(host_res.data(), &xcache, 0);
            basalt::log::info("basalt serve", "prompt split: CUDA%d can take layers %lld-%lld of a long prompt (chunks up "
                                 "to %lld tokens, links %.1f/%.1f GB/s); %zu MiB free on it (%zu before)", st.dev,
                              (long long) st.lo, (long long) st.hi - 1, (long long) split_chunk_max,
                              main_link_gbps, st.link_gbps, fb >> 20, fb0 >> 20);
        } else {
            basalt::log::warn("basalt serve", "prompt split: off (CUDA%d: %s)", st.dev,
                              err.empty() ? "too few tier slots" : err.c_str());
            err.clear();
            (void) cudaGetLastError();
            split_ready = false;
        }
    }
    // Both buffers also retain rows needed by the draft layer when its window spans more than two chunks.
    if (split_ready) split_hand_rows = hand_rows;
    if (split_ready && !sp.reserve_hand_off(hand_rows, err)) {
        basalt::log::warn("basalt serve", "prompt split: off (%s)", err.c_str());
        err.clear();
        split_ready = false;
    }
    split_hist_tokens = 0;
    if (split_ready && pstages.size() >= 2)
        basalt::log::info("basalt serve", "prompt split: up to %d stages over CUDA0 and %zu tier cards", split_stages,
                          pstages.size());
    return 0;
}

struct QfnEngine::LoanEvents {
    LoanReturn& job;
    std::string error;
    bool copy_failed;

    // Snapshot the worker's error after acquiring done; reading its tail requires joining.
    explicit LoanEvents(LoanReturn& job)
        : job(job), copy_failed(job.done.load(std::memory_order_acquire) && !job.copy_error.empty()) {}

    bool failed() const { return copy_failed || !error.empty(); }
    void remember(cudaError_t status) {
        if (status == cudaSuccess) return;
        if (error.empty()) error = cudaGetErrorString(status);
        (void) cudaGetLastError();
    }

    serve_loans::LoanEvent query(size_t batch) {
        using serve_loans::LoanEvent;
        if (batch >= job.recorded.load(std::memory_order_acquire)) return LoanEvent::Pending;
        const cudaError_t status = cudaEventQuery(job.events[batch]);
        if (status == cudaSuccess) {
            // Retire the worker before the final batch can clear its entries.
            const size_t count = job.state.entries.size();
            if (serve_loans::loan_return_batch_end(batch * serve_loans::kLoanReturnBatch, count) == count) join();
            return LoanEvent::Landed;
        }
        if (status == cudaErrorNotReady) return LoanEvent::Pending;
        remember(status);
        return LoanEvent::Failed;
    }

    void join() {
        if (!job.worker.joinable()) return;
        job.worker.join();
        copy_failed = !job.copy_error.empty();
        if (!copy_failed || job.tail != nullptr) {
            const size_t recorded = job.recorded.load(std::memory_order_relaxed);
            cudaEvent_t last = job.tail;
            if (last == nullptr && recorded != 0) last = job.events[recorded - 1];
            if (last == nullptr) return;
            const cudaError_t status = cudaEventSynchronize(last);
            if (status == cudaSuccess) return;
            remember(status);
        }
        // A failed fence must not leave copies running against slots the next read can reuse.
        remember(cudaStreamSynchronize(job.stream));
    }
};

bool QfnEngine::begin_loan_return(PfPart& p, const std::vector<uint32_t>& hist) {
    // Only the single-slot doorbell path is known to send a temporarily missing expert to the CPU.
    LoanReturn& job = loan_return_;
    if (!loan_return_ready_ || !loan_part_complete_ || o.adapt_swaps == 0 ||
        o.batch > 1 || slots_running_ > 1 || o.no_pool || o.diag_fixed_experts ||
        pipe_on || !stages.empty() || peer.valid() || !xpeers.empty() || !ver.loan_cpu_misses() ||
        d_res == nullptr || p.cache != &xcache || p.lent.empty() ||
        srcp != &src || ba_job || xq_stage != 0 || !pending.empty() || job.state.active() || job.residency_pending)
        return false;

    auto entries = p.lent;
    serve_loans::order_loan_return(entries, hist, prof_rank);
    std::vector<const uint8_t*> blobs;
    blobs.reserve(entries.size());
    for (const auto& [expert, slot] : entries) {
        const int64_t layer = expert / g.n_expert, id = expert % g.n_expert;
        const uint8_t* blob = src.resident_blob(layer, id);
        if (blob == nullptr || !src.pinned(layer, id) || xcache.device_slot(slot) == nullptr ||
            host_res[(size_t) expert] != basalt::core::kNotResident)
            return false;   // pageable or file-backed copies keep the synchronous path
        blobs.push_back(blob);
    }

    const basalt::core::OnDevice on(0);
    if (job.stream == nullptr) {
        if (cudaStreamCreateWithFlags(&job.stream, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    const size_t batches = (entries.size() + serve_loans::kLoanReturnBatch - 1) / serve_loans::kLoanReturnBatch;
    job.events.reserve(batches);
    while (job.events.size() < batches) {
        cudaEvent_t event = nullptr;
        if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        job.events.push_back(event);
    }
    job.state.begin(std::move(entries), host_res.size());
    job.recorded.store(0, std::memory_order_relaxed);
    job.done.store(false, std::memory_order_relaxed);
    job.windows = 0;
    try {
        job.worker = std::thread([this, blobs = std::move(blobs)] {
            copy_loan_batches(blobs);
            loan_return_.done.store(true, std::memory_order_release);
        });
    } catch (const std::system_error&) {
        job.state.clear();
        return false;
    }
    p.lent.clear();
    p.lent_chunk = 0;
    basalt::log::info("basalt batch", "async loan return: %zu slots, batch %zu", job.state.entries.size(),
                      serve_loans::kLoanReturnBatch);
    return true;
}

void QfnEngine::copy_loan_batches(const std::vector<const uint8_t*>& blobs) {
    LoanReturn& job = loan_return_;
    if (const cudaError_t device = cudaSetDevice(0); device != cudaSuccess) {
        job.copy_error = cudaGetErrorString(device);
        return;
    }
    const auto& layout = basalt::kernels::cpu::expert_layout();
    size_t batch = 0;
    for (size_t first = 0; first < job.state.entries.size();) {
        const size_t last = serve_loans::loan_return_batch_end(first, job.state.entries.size());
        for (size_t i = first; i < last; ++i) {
            const auto& [expert, slot] = job.state.entries[i];
            if (!xcache.fill_slot(slot, blobs[i], job.stream, job.copy_error,
                                  (int64_t) layout.blob_bytes(expert / g.n_expert)))
                break;
        }
        if (!job.copy_error.empty()) break;
        const cudaEvent_t event = job.events[batch];
        if (const cudaError_t record = cudaEventRecord(event, job.stream); record != cudaSuccess) {
            job.copy_error = cudaGetErrorString(record);
            break;
        }
        ++batch;
        job.recorded.store(batch, std::memory_order_release);
        if (const cudaError_t landed = cudaEventSynchronize(event); landed != cudaSuccess) {
            job.copy_error = cudaGetErrorString(landed);
            return;
        }
        first = last;
    }
    if (!job.copy_error.empty()) {
        // Fence the partial batch for draining, not for publication.
        (void) cudaGetLastError();
        const cudaEvent_t event = job.events[batch];
        if (cudaEventRecord(event, job.stream) == cudaSuccess) job.tail = event;
        else (void) cudaGetLastError();
    }
}

bool QfnEngine::finish_loan_return(bool wait, std::string& e) {
    LoanReturn& job = loan_return_;
    if (!job.state.active() && !job.residency_pending) return true;
    const basalt::core::OnDevice on(0);
    cudaError_t upload_error = cudaSuccess;
    auto upload = [&] {
        const cudaError_t status = res_put(d_res);
        job.residency_pending = status != cudaSuccess;
        if (job.residency_pending) {
            if (upload_error == cudaSuccess) upload_error = status;
            (void) cudaGetLastError();
        }
        return !job.residency_pending;
    };
    if (!job.state.active()) {
        if (upload()) return true;
    } else {
        LoanEvents events(job);
        const size_t total = job.state.entries.size();
        if (const auto restored = job.state.finish(wait, events, host_res, upload)) {
            const std::string& copy_error = job.copy_error.empty() ? events.error : job.copy_error;
            if (!copy_error.empty() || upload_error != cudaSuccess) {
                basalt::log::warn("basalt batch", "async loan return: %zu/%zu slots landed; copies: %s; residency: %s",
                                  *restored, total, copy_error.empty() ? "ok" : copy_error.c_str(),
                                  upload_error == cudaSuccess ? "ok" : cudaGetErrorString(upload_error));
            } else {
                basalt::log::info("basalt batch", "async loan return: restored %zu slots, %zu windows before full publication",
                                  *restored, job.windows);
            }
            job.recorded.store(0, std::memory_order_relaxed);
            job.windows = 0;
            job.tail = nullptr;
            job.copy_error.clear();
        }
    }
    if (!job.residency_pending) return true;
    e = std::string("expert loan residency: ") + cudaGetErrorString(upload_error);
    return false;
}

}  // namespace basalt::models::qwen4exp::serve
