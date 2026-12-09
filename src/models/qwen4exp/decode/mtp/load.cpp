#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/device_copy.hpp"
#include "common.hpp"

namespace basalt::core {

using namespace mtp_detail;

namespace {

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

bool mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped | (peer_portable() ? cudaHostAllocPortable : 0)) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

}  // namespace

bool MtpDrafter::load(const MtpFiles& files, const ModelGeometry& g, SessionState& ss, int max_t, LoadPlan& plan, std::string& err,
                      int64_t window) {
    cudaGetDevice(&device_);   // a layer split's last stage on another GPU: the drafter lives there
    g_ = &g;
    ss_ = &ss;
    if (ple_ss_ == nullptr) ple_ss_ = &ss;
    max_t_ = max_t;
    draft_vocab_ = files.draft_vocab;
    if (max_t < 1 || max_t > kMtpChainMax) { err = "mtp: max_t out of range"; return false; }
    // the two reads below are the whole "drafter files" cost; reported apart from the rest of the stage
    const auto t_files = std::chrono::steady_clock::now();
    // the draft layer's dense weights and experts, as one load phase
    // ---- the index and the dense weights
    {
        if (!parse_index(files.index, tensors_, err)) return false;
        if (files.dense.empty() || !files.dense.exists()) { err = "mtp: cannot read " + files.dense.path; return false; }
        const int dense_file = plan.file(files.dense.path);
        const uint64_t dense_in = files.dense.size();
        uint64_t dense_size = dense_in;
        std::vector<uint64_t> from;   // each tensor's offset in the file's dense section, before it is re-placed
        if (basalt::kernels::hc8_only()) {   // the hyper-connection matrices as 8-bit copies only: out of the blob
            uint64_t kept = 0, staged = 0;
            for (Tensor& t : tensors_) {
                if (t.off + t.bytes > dense_in) { err = "mtp: the dense index names bytes past the dense section: " + t.name; return false; }
                from.push_back(t.off);
                const bool hc = is_hc8_matrix(t);
                if (hc) {   // the 8-bit copy from the model file's table
                    t.dev = hc8_table_adopt("mtp." + t.name, nullptr, (int) t.rows, (int) t.cols, plan);
                    if (t.dev == nullptr) { err = "mtp: no 8-bit copy of " + t.name; return false; }
                    staged += t.bytes;
                    continue;
                }
                const uint64_t off = (kept + 255) & ~(uint64_t) 255;
                kept = off + t.bytes;
                t.off = off;
            }
            dense_size = kept;
            basalt::log::info("basalt hc8", "the draft layer's hyper-connection matrices as 8-bit copies only (%.1f MiB "
                                 "of bf16 left out)", (double) staged / 1048576.0);
        }
        const cudaError_t alloc = cudaMalloc((void**) &dense_, dense_size);
        if (alloc != cudaSuccess) {
            size_t free_bytes = 0, total_bytes = 0;
            const cudaError_t info = basalt::core::gpu_mem_info(&free_bytes, &total_bytes);
            err = "mtp: dense weights allocation failed (" + std::string(cudaGetErrorString(alloc)) +
                  "), requested " + std::to_string(dense_size >> 20) + " MiB, CUDA0 free " +
                  (info == cudaSuccess ? std::to_string(free_bytes >> 20) + " MiB" : "unknown");
            return false;
        }
        if (basalt::kernels::hc8_only()) {
            (void) cudaMemset(dense_, 0, (size_t) dense_size);   // the gaps between the matrices read as zero
            for (size_t i = 0; i < tensors_.size(); ++i) {
                if (is_hc8_matrix(tensors_[i])) continue;
                LoadItem it;
                it.file = dense_file;
                it.off = files.dense.offset + from[i];
                it.bytes = tensors_[i].bytes;
                it.dev = (uint8_t*) dense_ + tensors_[i].off;
                it.device = device_;
                plan.add(it);
            }
        } else {
            LoadItem it;
            it.file = dense_file;
            it.off = files.dense.offset;
            it.bytes = dense_size;
            it.dev = dense_;
            it.device = device_;
            plan.add(it);
        }
        vram_ += dense_size;
        dense_bytes_ = dense_size;
    }
    // ---- the MTP draft layer's routed experts, one blob each (all in VRAM on >16 GiB GPUs; mapped pinned RAM + hot VRAM LRU cache on <=16 GiB)
    {
        const uint64_t blob = g.s2_blob_bytes();
        mtp_n_expert_ = files.experts.size() >= blob ? (int64_t) (files.experts.size() / blob) : g.n_expert;
        const uint64_t bytes = (uint64_t) mtp_n_expert_ * blob;
        if (files.experts.empty() || !files.experts.exists() || files.experts.size() < bytes) {
            err = "mtp: " + files.experts.path + " is missing or shorter than the draft layer's experts";
            return false;
        }
        const int want_slots = vram_slots_for_device(mtp_n_expert_);
        bool ram_backed = false;
        if (want_slots > 0 && want_slots < mtp_n_expert_) {
            void* h_ptr = nullptr;
            void* d_ptr = nullptr;
            if (cudaHostAlloc(&h_ptr, bytes, cudaHostAllocMapped | (peer_portable() ? cudaHostAllocPortable : 0)) == cudaSuccess &&
                cudaHostGetDevicePointer(&d_ptr, h_ptr, 0) == cudaSuccess) {
                const uint64_t vbytes = (uint64_t) want_slots * blob;
                if (cudaMalloc((void**) &experts_, vbytes) == cudaSuccess &&
                    cudaMalloc((void**) &expert_ptrs_, (size_t) mtp_n_expert_ * sizeof(unsigned long long)) == cudaSuccess &&
                    mapped((size_t) mtp_n_expert_ * sizeof(uint32_t) + 64, (void**) &h_ehits_, (void**) &m_ehits_)) {
                    experts_host_ = (uint8_t*) h_ptr;
                    experts_host_dev_ = (uint64_t) (uintptr_t) d_ptr;
                    mtp_vram_slots_ = want_slots;
                    h_eptr_.resize((size_t) mtp_n_expert_);
                    prev_ehits_.assign((size_t) mtp_n_expert_, 0);
                    mtp_score_.assign((size_t) mtp_n_expert_, 0.0f);
                    mtp_slot_of_.assign((size_t) mtp_n_expert_, -1);
                    mtp_slot_exp_.resize((size_t) want_slots);
                    for (int e = 0; e < mtp_n_expert_; ++e) {
                        if (e < want_slots) {
                            mtp_slot_of_[(size_t) e] = e;
                            mtp_slot_exp_[(size_t) e] = e;
                            h_eptr_[(size_t) e] = (unsigned long long) (experts_ + (size_t) e * blob);
                        } else {
                            h_eptr_[(size_t) e] = (unsigned long long) (experts_host_dev_ + (uint64_t) e * blob);
                        }
                    }
                    LoadItem it;
                    it.file = plan.file(files.experts.path);
                    it.off = files.experts.offset;
                    it.bytes = bytes;
                    it.host = experts_host_;
                    plan.add(it);
                    plan.after_reads([this, blob, want_slots](std::string& perr) -> bool {
                        const OnDevice on_device(device_);
                        const size_t vbytes_ = (size_t) want_slots * (size_t) blob;
                        if (cudaMemcpy(experts_, experts_host_, vbytes_, cudaMemcpyHostToDevice) != cudaSuccess ||
                            cudaMemcpy(expert_ptrs_, h_eptr_.data(), h_eptr_.size() * sizeof(unsigned long long),
                                       cudaMemcpyHostToDevice) != cudaSuccess) {
                            perr = "mtp: failed to seed initial VRAM expert cache";
                            return false;
                        }
                        return true;
                    });
                    vram_ += vbytes + (uint64_t) mtp_n_expert_ * sizeof(unsigned long long);
                    ram_backed = true;
                } else {
                    cudaGetLastError();
                    if (experts_) { cudaFree(experts_); experts_ = nullptr; }
                    if (expert_ptrs_) { cudaFree(expert_ptrs_); expert_ptrs_ = nullptr; }
                    if (h_ehits_) { cudaFreeHost(h_ehits_); h_ehits_ = m_ehits_ = nullptr; }
                    cudaFreeHost(h_ptr);
                }
            } else {
                cudaGetLastError();
                if (h_ptr) cudaFreeHost(h_ptr);
            }
        }
        if (!ram_backed) {
            if (cudaMalloc((void**) &experts_, bytes) != cudaSuccess) { err = "mtp: the 512 experts do not fit in VRAM"; return false; }
            LoadItem it;
            it.file = plan.file(files.experts.path);
            it.off = files.experts.offset;
            it.bytes = bytes;
            it.dev = experts_;
            it.device = device_;
            plan.add(it);
            vram_ += bytes;
        }
    }
    const char* required[] = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
                              "self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.shared_expert.gate_proj.weight",
                              "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"};
    for (const char* n : required) if (!q8(n)) { err = std::string("mtp: ") + n + " is missing (q8_0)"; return false; }

    // ---- the layer's own K/V (dense attention: no indexer state is read)
    const basalt::kernels::QsaShapes s = shapes_of(g);
    const int64_t max_cells = ss.qsa_states[ss.qsa_primary()].max_cells;
    // KV streaming: the drafter only reads its last `window` cells, so with streaming on its K/V is a ring of the
    // window (plus the cells a round writes ahead of its queries) over a host copy, refilled on a resume. The host copy
    // is pinned after the expert arena has pinned what it could: if it does not fit, the K/V stays whole in VRAM.
    // A window that reaches every cell keeps the K/V whole (-1): the drafter has no resolve to stream it.
    const bool windowed = window > 0 && window < max_cells;
    int64_t ring = windowed ? window + 4 * (int64_t) max_t + 64 : -1;
    // with a store per batch slot (below) a store keeps the last pages of its sequence, the window and the cells a turn
    // may roll back, as a ring (page p at p % ring); a streamed ring then reaches as far back, so every page a store
    // keeps has its place in it when the sequence is swapped in
    const int64_t store_ring = windowed ? (window + kStoreRollback + 4 * (int64_t) max_t + 64 + s.page_size - 1) /
                                              s.page_size + 1
                                        : 0;
    if (windowed && n_stores_ > 0) ring = store_ring * s.page_size;
    // K8V4 never applies to the drafter: its own attention paths (below, and src/core/verify/) handle whole formats
    // only, whatever ring shape it takes (a window, or -1: fully resident).
    const bool kv_hybrid_was = qsa_kv_hybrid();
    const bool kv_int8_was = qsa_kv_int8();
    qsa_set_kv_hybrid(false);
    if (kv_hybrid_was) qsa_set_kv_int8(true);   // the drafter under --kv k8v4: plain INT8
    // the draft K/V is elastic like the layers' (its arena grows and shrinks with the session's), except where a
    // store per batch slot copies whole pools
    const int64_t kv_elastic_was = qsa_kv_elastic();
    if (n_stores_ > 0) qsa_set_kv_elastic(0);
    uint64_t sb = qsa_state_bytes(g, max_cells, false, ring);
    if (cudaMalloc(&state_arena_, sb) != cudaSuccess) { err = "mtp: the K/V state does not fit"; return false; }
    if (qsa_state_init(g, max_cells, state_arena_, st_, &ss.qsa_states[ss.qsa_primary()], ring) == 0) {
        if (st_.kv_mode == 0) { err = "mtp: state init failed"; return false; }
        basalt::log::warn("basalt mtp", "no pinned RAM left for the draft layer's K/V copy; keeping it in VRAM");
        cudaGetLastError();
        cudaFree(state_arena_);
        st_ = QsaState{};
        ring = -1;   // fully resident
        sb = qsa_state_bytes(g, max_cells, false, ring);
        if (cudaMalloc(&state_arena_, sb) != cudaSuccess) { err = "mtp: the K/V state does not fit"; return false; }
        if (qsa_state_init(g, max_cells, state_arena_, st_, &ss.qsa_states[ss.qsa_primary()], ring) == 0) { err = "mtp: state init failed"; return false; }
    }
    qsa_set_kv_int8(kv_int8_was);
    qsa_set_kv_hybrid(kv_hybrid_was);
    qsa_set_kv_elastic(kv_elastic_was);
    if (st_.kv_arena != nullptr) ss.kv_extra.push_back(st_.kv_arena);
    qsa_state_zero(st_, g, nullptr);
    cudaDeviceSynchronize();
    vram_ += sb;
    cur_ = n_stores_;
    uint64_t draft_kv_bytes = sb;
    if (n_stores_ > 0) {   // one K/V per slot beside the working one (batch windows)
        KvArr lay[4];
        const int na = kv_layout(lay);
        if ((st_.kv_mode != 0 && st_.kv_mode != 2) || na == 0) {
            basalt::log::warn("basalt mtp", "batch windows need the draft layer's K/V whole or a ring; no drafts there");
            n_stores_ = cur_ = 0;
        } else {
            store_arena_.assign((size_t) n_stores_ + 1, nullptr);
            store_hi_.assign((size_t) n_stores_ + 1, 0);
            store_lo_.assign((size_t) n_stores_ + 1, 0);
            store_pages_.assign((size_t) n_stores_ + 1, st_.n_pages);
            const int64_t ps0 = shapes_of(g).page_size;
            for (size_t id = 0; id < store_cells_.size() && (int) id < n_stores_; ++id)
                store_pages_[id] = std::min<int64_t>(st_.n_pages, (store_cells_[id] + ps0 - 1) / ps0);
            const int64_t ring_pages = store_ring > 0 ? store_ring : st_.n_pages;
            store_ring_.assign((size_t) n_stores_ + 1, 0);
            for (size_t id = 0; id < store_arena_.size(); ++id) store_ring_[id] = std::min(store_pages_[id], ring_pages);
            store_ps_ = 0;
            for (int i = 0; i < na; ++i) { store_off_[i] = store_ps_; store_ps_ += lay[i].page_bytes; }
            const int64_t ahead = 4 * (int64_t) max_t_ + 64 + 2 * ps0;
            for (size_t id = 0; id < store_arena_.size(); ++id) {
                KvArena* a = new KvArena();
                if (!a->open({store_ps_}, store_ring_[id], ps0, err)) { delete a; return false; }
                a->set_ring(ahead);
                store_arena_[id] = a;
                if (!lazy_stores_ && !a->map(a->max_cells(), err)) return false;
                draft_kv_bytes += a->mapped_bytes();
                vram_ += a->mapped_bytes();
            }
        }
    }
    uint64_t draft_kv_max = draft_kv_bytes;
    if (st_.kv_arena != nullptr) {   // the elastic working K/V: what is backed now, and what the whole context takes
        draft_kv_bytes += st_.kv_arena->mapped_bytes();
        draft_kv_max += st_.kv_arena->bytes_for(st_.kv_arena->max_cells());
    }
    LoadProgress::kv(LoadProgress::cuda(device_), draft_kv_bytes, max_cells, "draft", draft_kv_max);

    // ---- buffers
    window_ = (window > 0 && window < max_cells) ? window : 0;
    cap_ = (((window_ > 0 ? window_ : max_cells) + 63) / 64) * 64;
    attn_scratch_floats_ = (int64_t) basalt::kernels::qsa_decode_attn_scratch_floats(cap_, s);
    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t R2 = 2 * T;   // step/pos rows: T catch-up rows + up to T-2 chain steps
    bool ok = mapped(T * 4 + 64, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(R2 * 4 * 4 + 64, (void**) &h_step_, (void**) &m_step_) &&
              mapped(R2 * NH * 4 + 64, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped(64, (void**) &h_row_, (void**) &m_row_) &&
              mapped(T * 4 + 64, (void**) &h_out_, (void**) &m_out_) &&
              mapped(T * 4 + 64, (void**) &h_prob_, (void**) &m_prob_);
    if (!ok) { err = "mtp: mapped staging failed"; return false; }
    auto carve = [&](Bump& b) {
        tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(R2 * 4); pos_ = b.take<int32_t>(R2 * NH); row_ = b.take<int32_t>(4);
        ident_ = b.take<int32_t>(T * (uint64_t) cap_);
        Rin_ = b.take<float>(T * HC * N); R_ = b.take<float>(T * HC * N);
        emb_ = b.take<float>(T * N); en_ = b.take<float>(T * N); e2_ = b.take<float>(T * N);
        hn_ = b.take<float>(T * HC * N); h2_ = b.take<float>(T * HC * N);
        mixed_ = b.take<float>(T * N); inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
        lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); bo_ = b.take<float>(T * N);
        xn_ = b.take<float>(T * HC * N);
        xq_ = b.take<uint8_t>(basalt::kernels::native_q8_1_bytes((int) (NH * HD), 8));
        xq2_ = b.take<uint8_t>(basalt::kernels::native_q8_1_bytes((int) (NH * HD), 8));
        xqr_ = b.take<uint8_t>(basalt::kernels::native_q8_1_bytes((int) N, 1));
        qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
        kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
        attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
        attn_scratch_ = b.take<float>((uint64_t) attn_scratch_floats_);   // the full layer runs one row at a time
        logits_ = b.take<float>(T * (uint64_t) mtp_n_expert_); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
        shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); y_ = b.take<float>(T * N);
        sample_ = b.take<float>(T * N);
        hit_slot_ = b.take<int32_t>(T * K); hit_dst_ = b.take<int32_t>(T * K); hit_count_ = b.take<int32_t>(4);
        grp_ptr_ = b.take<unsigned long long>(T * K); grp_start_ = b.take<int32_t>(T * K + 1);
        grp_counts_ = b.take<int32_t>(4);
        hit_xq_ = b.take<uint8_t>(T * (N / 32) * 34); hit_xs_ = b.take<float>(T * (N / 32));
        hit_scratch_ = b.take<uint8_t>(basalt::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff));
        sh_scratch_ = (float*) b.take<uint8_t>(basalt::kernels::shared_expert_scratch_bytes(g.n_ff));
        out_ids_ = b.take<int32_t>(T + 4);
        probs_ = b.take<float>(T + 4);
        dummy_inj_ = b.take<float>(HC);
    };
    Bump count;
    carve(count);
    if (cudaMalloc(&arena_, count.used) != cudaSuccess) { err = "mtp: buffers do not fit"; return false; }
    cudaMemset(arena_, 0, count.used);
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    vram_ += count.used;
    if (n_stores_ > 0) {
        if (cudaMalloc((void**) &rstage_, T * HC * N * sizeof(float)) != cudaSuccess) { err = "mtp: row staging"; return false; }
        vram_ += T * HC * N * sizeof(float);
        if (cudaMalloc((void**) &rkeep_, kKeepRows * HC * N * sizeof(float)) != cudaSuccess) { err = "mtp: row copy"; return false; }
        vram_ += kKeepRows * HC * N * sizeof(float);
        pend_R_.assign((size_t) n_stores_ + 1, nullptr);
        pend_tok_.assign((size_t) n_stores_ + 1, std::vector<int32_t>{});
        pend_cell0_.assign((size_t) n_stores_ + 1, 0);
        for (float*& r : pend_R_) {
            if (cudaMalloc((void**) &r, (size_t) kPendRows * HC * N * sizeof(float)) != cudaSuccess) { err = "mtp: row staging"; return false; }
            vram_ += (uint64_t) kPendRows * HC * N * sizeof(float);
        }
    }
    {
        std::vector<int32_t> id((size_t) (T * (uint64_t) cap_));
        for (uint64_t t = 0; t < T; ++t)
            for (int64_t i = 0; i < cap_; ++i) id[(size_t) (t * (uint64_t) cap_ + (uint64_t) i)] = (int32_t) i;
        basalt::core::device_copy(ident_, id.data(), id.size() * 4, cudaMemcpyHostToDevice);
    }
    const int prio = 0;
    if (cudaStreamCreateWithPriority(&cs_, cudaStreamNonBlocking, prio) != cudaSuccess) { err = "mtp: stream"; return false; }
    if (cudaStreamCreateWithPriority(&cs2_, cudaStreamNonBlocking, prio) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "mtp: second stream";
        return false;
    }
    basalt::kernels::hc_fused_init();
    if (cudaStreamCreateWithPriority(&cs3_, cudaStreamNonBlocking, prio) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_pf_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_pfj_, cudaEventDisableTiming) != cudaSuccess) {
        err = "mtp: prefetch stream";
        return false;
    }
    {
        if (basalt::kernels::hc8_enabled()) {   // the draft layer's reads on 8-bit copies too
            const int LR = (int) g.hc_lr, D = (int) (g.hc * g.n_embd), HCn = (int) g.hc;
            for (const char* p : {"attn_hyper_connection.", "mlp_hyper_connection.", "hyper_connection_mixer."}) {
                const std::string s(p);
                // the copies of the matrices the blob still holds in bf16, from the model file's table
                auto prepare = [&](const std::string& n, int rows, int cols) {
                    const uint16_t* w = bf16(n.c_str());
                    if (w == nullptr || hc8_table_adopt("mtp." + n, w, rows, cols, plan) != nullptr) return true;
                    err = "mtp: no 8-bit copy of " + n;
                    return false;
                };
                if (!prepare(s + "input_mix_weight_down.weight", LR, D) || !prepare(s + "input_mix_weight_up.weight", D, LR) ||
                    !prepare(s + "block_inject_weight.weight", HCn, D))
                    return false;
            }
        }
    }
    if (basalt::core::diagnostics().profile && cudaMalloc((void**) &gstamp_, 16) == cudaSuccess)
        cudaMemset(gstamp_, 0, 16);
    const double files_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_files).count();
    const uint64_t blob = g.s2_blob_bytes();
    if (mtp_vram_slots_ > 0) {
        basalt::log::info("basalt mtp", "draft layer loaded, %.0f MiB of VRAM (experts %.0f MiB [%d/%d VRAM LRU + %.0f MiB mapped RAM], dense %.0f), files read in %.2f s",
                     (double) vram_ / 1048576.0, (double) mtp_vram_slots_ * blob / 1048576.0,
                     mtp_vram_slots_, (int) mtp_n_expert_, (double) mtp_n_expert_ * blob / 1048576.0,
                     (double) tensors_.back().off / 1048576.0, files_s);
    } else {
        basalt::log::info("basalt mtp", "draft layer loaded, %.0f MiB of VRAM (experts %.0f, dense %.0f), files read in %.2f s (%.0f MiB/s)",
                     (double) vram_ / 1048576.0, (double) mtp_n_expert_ * blob / 1048576.0,
                     (double) tensors_.back().off / 1048576.0, files_s,
                     files_s > 0 ? ((double) mtp_n_expert_ * blob + (double) tensors_.back().off) /
                                       1048576.0 / files_s : 0.0);
    }
    return true;
}


}
