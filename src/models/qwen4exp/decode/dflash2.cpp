#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include "basalt/core/pinned.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/q8_mma.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace basalt::core {
namespace {

uint64_t q8_bytes(int64_t rows, int64_t cols) {
    return (uint64_t) rows * (uint64_t) (cols / 32) * 34ull;
}

void q8_gemm(basalt::kernels::q8mma::Table table, const basalt::kernels::wgemm::Call& c,
             const void* act, int T, const basalt::kernels::wgemm::Workspace& ws, cudaStream_t stream) {
    if (c.fmt == basalt::kernels::wgemm::Format::Q8 &&
        c.epi == basalt::kernels::wgemm::Epilogue::Store &&
        basalt::kernels::q8mma::takes(table, c.K, T)) {
        basalt::kernels::q8mma::Seg sg[basalt::kernels::q8mma::kMaxSegs];
        for (int i = 0; i < c.n; ++i) {
            sg[i] = {c.m[i].w, c.m[i].w + c.m[i].rows * c.K, (int) c.m[i].rows, c.m[i].y, c.m[i].ld_y};
        }
        basalt::kernels::q8mma::run(table, sg, c.n, c.K, static_cast<const uint16_t*>(act), T, stream);
        return;
    }
    basalt::kernels::wgemm::gemm(c, act, T, ws, stream);
}

int env_shift() {
#ifdef _WIN32
    char* s = nullptr;
    size_t len = 0;
    if (_dupenv_s(&s, &len, "BASALT_DFLASH2_SHIFT") != 0 || s == nullptr) return 1;
    const int val = (*s == '\0') ? 1 : std::atoi(s);
    std::free(s);
    return val;
#else
    const char* s = std::getenv("BASALT_DFLASH2_SHIFT");
    if (s == nullptr || *s == '\0') return 1;
    return std::atoi(s);
#endif
}

bool env_head_whole() {
#ifdef _WIN32
    char* s = nullptr;
    size_t len = 0;
    if (_dupenv_s(&s, &len, "BASALT_DFLASH2_HEAD") != 0 || s == nullptr) return false;
    const bool whole = (std::strcmp(s, "whole") == 0);
    std::free(s);
    return whole;
#else
    const char* s = std::getenv("BASALT_DFLASH2_HEAD");
    return s != nullptr && std::strcmp(s, "whole") == 0;
#endif
}

bool cells_apart(int64_t cpos, int n, int64_t bpos, int b, int64_t cap) {
    return bpos >= cpos + n ? bpos + b - cpos <= cap : cpos >= bpos + b && cpos + n - bpos <= cap;
}

void build_pos3_ptr(int32_t* out, int n, int64_t pos0) {
    for (int i = 0; i < n; ++i) {
        const int32_t p = (int32_t) (pos0 + i);
        out[i * 3 + 0] = p;
        out[i * 3 + 1] = p;
        out[i * 3 + 2] = p;
    }
}

}  // namespace

QfnDflash2::~QfnDflash2() { release(); }

void QfnDflash2::release() {
    if (commit_stream_) { cudaStreamSynchronize(commit_stream_); cudaStreamDestroy(commit_stream_); commit_stream_ = nullptr; }
    if (commit_start_ev_) { cudaEventDestroy(commit_start_ev_); commit_start_ev_ = nullptr; }
    if (commit_done_ev_) { cudaEventDestroy(commit_done_ev_); commit_done_ev_ = nullptr; }
    for (cudaEvent_t e : commit_ev_) {
        if (e) cudaEventDestroy(e);
    }
    commit_ev_.clear();
    for (cudaGraphExec_t g : draft_graphs_) {
        if (g) cudaGraphExecDestroy(g);
    }
    draft_graphs_.clear();
    graphs_on_ = true;
    draft_rounds_ = 0;
    commit_pending_ = false;
    commit_store_ = 0;
    commit_n_ = 0;
    commit_pos0_ = 0;
    commit_next_l_ = 0;
    mask_x_set_ = false;
    d_mask_x_ = nullptr;
    d_mask_ids_ = nullptr;
    d_pairs_ = nullptr;
    stores_.clear();
    n_slots_ = 0;
    max_batch_pass_ = 1;
    d_c_act_ = nullptr;
    d_c_xn_ = nullptr;
    d_c_k_ = nullptr;
    d_c_v_ = nullptr;
    d_c_pos_ = nullptr;
    c_wg_ws_ = basalt::kernels::wgemm::Workspace{};
    if (h_c_pos_) { cudaFreeHost(h_c_pos_); h_c_pos_ = nullptr; }
    if (ctx_ev_) { cudaEventDestroy(ctx_ev_); ctx_ev_ = nullptr; }
    if (ctx_stage_) { cudaFreeHost(ctx_stage_); ctx_stage_ = nullptr; }
    if (h_pos_) { cudaFreeHost(h_pos_); h_pos_ = nullptr; }
    h_tok_ = nullptr;
    if (h_out_ids_) { cudaFreeHost(h_out_ids_); h_out_ids_ = nullptr; }
    if (h_out_probs_) { cudaFreeHost(h_out_probs_); h_out_probs_ = nullptr; }
    d_row_ids_ = nullptr;
    head_mode_ = Dflash2Head::Whole;
    n_base_ = n_scored_ = 0;
    for (void* p : owned_dev_) {
        if (p) cudaFree(p);
    }
    owned_dev_.clear();
    if (pred_host_) { cudaFreeHost(pred_host_); pred_host_ = nullptr; }
    if (succ_host_) { cudaFreeHost(succ_host_); succ_host_ = nullptr; }
    d_pred_ = d_succ_ = nullptr;
    d_q_ids_ = nullptr;
    d_q_p_ = nullptr;
    loaded_ = false;
}

void* QfnDflash2::dev_alloc(size_t bytes, std::string& err) {
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) {
        err = std::string("dflash2 cudaMalloc (") + std::to_string(bytes >> 20) + " MiB): " + cudaGetErrorString(e);
        return nullptr;
    }
    owned_dev_.push_back(p);
    vram_bytes_ += (uint64_t) bytes;
    return p;
}

bool QfnDflash2::present(const ModelFile& mf) {
    return mf.find("dflash2/data") != nullptr && mf.meta().get("dflash2") != nullptr;
}

bool QfnDflash2::plan_bytes(const ModelFile& mf, const ModelGeometry& g, int max_verify_S,
                            uint64_t& out_bytes, std::string& err, int n_slots) {
    out_bytes = 0;
    const Json* df = mf.meta().get("dflash2");
    if (!df || !df->is_object()) {
        err = "dflash2: missing meta[\"dflash2\"]";
        return false;
    }
    auto get_i = [&](const char* k, int def) -> int {
        const Json* j = df->get(k);
        return (j && j->is_number()) ? (int) j->i64() : def;
    };
    const int n_layers = get_i("n_layers", 5);
    const int H = get_i("hidden_size", (int) g.n_embd);
    const int FF = get_i("intermediate_size", 6144);
    const int n_head = get_i("n_head", 16);
    const int n_kv = get_i("n_head_kv", 2);
    const int head_dim = get_i("head_dim", 128);
    const int sw = get_i("sliding_window", 2048);
    const int B = get_i("block_size", 8);
    const int cg = get_i("conv_group_size", 16);
    const int sel_rank = get_i("selector_rank", 256);
    const Json* t_arr = df->get("target_layer_ids");
    const int n_targets = (t_arr && t_arr->is_array() && !t_arr->items.empty()) ? (int) t_arr->items.size() : 5;

    const int aq = n_head * head_dim;
    const int kv = n_kv * head_dim;
    const int dyn_rows = 4 * (H / cg);
    const int ring_cap = sw + kRingExtra;

    uint64_t b = 0;
    // Q8_0 projections on GPU (fc + 5 layers' attn/ffn/conv)
    b += (uint64_t) n_targets * q8_bytes(H, H);
    b += (uint64_t) n_layers * (q8_bytes(aq, H) + 2 * q8_bytes(kv, H) + q8_bytes(H, aq) +
                                2 * q8_bytes(FF, H) + q8_bytes(H, FF) + 2 * q8_bytes(dyn_rows, H));
    // Norms + conv bases + selector.hidden (pred/succ live in mapped pinned host RAM)
    b += (uint64_t) (2 + n_layers * 10) * (uint64_t) H * sizeof(float);
    b += (uint64_t) sel_rank * (uint64_t) H * sizeof(uint16_t);
    // Fixed FP16 sliding-window KV ring per store + taps + scratch/workspace margin
    const uint64_t n_stores = (uint64_t) std::max(0, n_slots) + 1ull;
    b += n_stores * (uint64_t) n_layers * 2 * (uint64_t) ring_cap * (uint64_t) kv * sizeof(uint16_t);
    b += (uint64_t) n_targets * ((uint64_t) std::max(8, max_verify_S) * (uint64_t) H * sizeof(float) +
                                 (uint64_t) sw * (uint64_t) H * sizeof(uint16_t));
    b += (uint64_t) (B - 1) * 262144ull * sizeof(float);  // upper bound (listed mode uses ~1.2 MiB)
    b += (uint64_t) (B - 1) * (uint64_t) H * sizeof(float);  // d_mask_x_
    b += (uint64_t) basalt::kernels::candidate_path_pair_floats(std::max(1, B - 1), 16) * sizeof(float);  // d_pairs_
    b += (n_slots > 0 ? 44ull : 26ull) << 20;  // scratch + commit/draft wgemm workspaces
    out_bytes = b;
    return true;
}

void QfnDflash2::note_prompt(const int32_t* ids, int64_t n) {
    if (!loaded_ || head_mode_ != Dflash2Head::Listed || !ids || n <= 0) return;
    std::lock_guard<std::mutex> lk(ctx_mu_);
    ctx_rows_.note_prompt(ids, n);
}

void QfnDflash2::note_prompt(const int64_t* ids, int64_t n) {
    if (!loaded_ || head_mode_ != Dflash2Head::Listed || !ids || n <= 0) return;
    std::lock_guard<std::mutex> lk(ctx_mu_);
    ctx_rows_.note_prompt(ids, n);
}

int QfnDflash2::tap_slot(int layer) const {
    for (size_t i = 0; i < tap_layers_.size(); ++i) {
        if (tap_layers_[i] == layer) return (int) i;
    }
    return -1;
}

float* QfnDflash2::verify_tap_ptr(int slot) {
    if (slot < 0 || slot >= (int) verify_tap_.size()) return nullptr;
    return verify_tap_[(size_t) slot];
}

void QfnDflash2::reset_store(int store, int64_t resume_pos) {
    if (store < 0 || store >= (int) stores_.size()) return;
    if (commit_pending_ && commit_store_ == store && commit_stream_) {
        cudaStreamSynchronize(commit_stream_);
        commit_pending_ = false;
        commit_next_l_ = 0;
    }
    Store& st = stores_[(size_t) store];
    st.kv_pos = std::max<int64_t>(0, resume_pos);
    st.kv_start = std::max<int64_t>(0, st.kv_pos - sliding_window_);
}

void QfnDflash2::reset(int64_t resume_pos) {
    reset_store(main_store(), resume_pos);
}

void QfnDflash2::forget_before(int store, int64_t pos) {
    if (store < 0 || store >= (int) stores_.size()) return;
    if (commit_pending_ && commit_store_ == store && commit_stream_) {
        cudaStreamSynchronize(commit_stream_);
        commit_pending_ = false;
        commit_next_l_ = 0;
    }
    Store& st = stores_[(size_t) store];
    st.kv_start = std::max<int64_t>(pos, 0);
    if (pos > 0) st.kv_pos = std::max(st.kv_pos, st.kv_start);
}

void QfnDflash2::skip_prompt_gap(int store, int64_t tail) {
    if (store < 0 || store >= (int) stores_.size()) return;
    Store& st = stores_[(size_t) store];
    if (st.kv_start > 0) st.kv_start = std::max(st.kv_start, tail);
}

bool QfnDflash2::copy_store(int src_store, int dst_store, int64_t upto, cudaStream_t stream, std::string& err) {
    if (!loaded_) return true;
    if (src_store < 0 || src_store >= (int) stores_.size() || dst_store < 0 || dst_store >= (int) stores_.size()) {
        err = "dflash2 copy_store: store out of range";
        return false;
    }
    if (src_store == dst_store) return true;
    if (!join_commit(stream, err)) return false;
    if (upto <= 0) {
        reset_store(dst_store, 0);
        return true;
    }
    const int kv = n_kv_ * head_dim_;
    const size_t kv_bytes = (size_t) ring_cap_ * (size_t) kv * sizeof(uint16_t);
    const Store& src = stores_[(size_t) src_store];
    Store& dst = stores_[(size_t) dst_store];
    for (int l = 0; l < n_layers_; ++l) {
        if (cudaMemcpyAsync(dst.dk[(size_t) l], src.dk[(size_t) l], kv_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(dst.dv[(size_t) l], src.dv[(size_t) l], kv_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            err = "dflash2 copy_store: cudaMemcpyAsync failed";
            return false;
        }
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "dflash2 copy_store: cudaStreamSynchronize failed";
        return false;
    }
    dst.kv_pos = std::min(src.kv_pos, upto);
    dst.kv_start = std::clamp(src.kv_start, std::max<int64_t>(0, dst.kv_pos - sliding_window_), dst.kv_pos);
    return true;
}

bool QfnDflash2::load(const ModelFile& mf, const ModelGeometry& g, const NativeHead* head,
                      int max_verify_S, LoadPlan& reads, std::string& err, int n_slots) {
    release();
    vram_bytes_ = 0;
    host_bytes_ = 0;
    n_slots_ = std::max(0, n_slots);

    const Json* df = mf.meta().get("dflash2");
    if (!df || !df->is_object() || mf.find("dflash2/data") == nullptr) {
        err = "dflash2: missing dflash2/data section or meta[\"dflash2\"]";
        return false;
    }
    if (!head || !head->loaded()) {
        err = "dflash2: native_head must be loaded first";
        return false;
    }
    head_ = head;
    n_vocab_ = head_->n_out();
    max_verify_S_ = std::max(8, max_verify_S);

    auto get_i = [&](const char* k, int def) -> int {
        const Json* j = df->get(k);
        return (j && j->is_number()) ? (int) j->i64() : def;
    };
    auto get_f = [&](const char* k, float def) -> float {
        const Json* j = df->get(k);
        return (j && j->is_number()) ? (float) j->num() : def;
    };

    n_layers_ = get_i("n_layers", 5);
    hidden_size_ = get_i("hidden_size", (int) g.n_embd);
    intermediate_size_ = get_i("intermediate_size", 6144);
    n_head_ = get_i("n_head", 16);
    n_kv_ = get_i("n_head_kv", 2);
    head_dim_ = get_i("head_dim", 128);
    sliding_window_ = get_i("sliding_window", 2048);
    ring_cap_ = sliding_window_ + kRingExtra;
    block_size_ = get_i("block_size", 8);
    const Json* causal_j = df->get("is_causal");
    is_causal_ = causal_j ? causal_j->b : true;
    rope_theta_ = get_f("rope_theta", 10000000.0f);
    eps_ = get_f("rms_norm_eps", 1e-6f);
    mask_token_id_ = get_i("mask_token_id", 248077);
    conv_group_ = get_i("conv_group_size", 16);
    selector_rank_ = get_i("selector_rank", 256);
    selector_top_k_ = get_i("selector_top_k", 16);

    if (hidden_size_ != g.n_embd || hidden_size_ % conv_group_ != 0 || head_->n_in() != hidden_size_) {
        err = "dflash2: incompatible hidden_size or conv_group_size";
        return false;
    }

    const Json* t_arr = df->get("target_layer_ids");
    if (!t_arr || !t_arr->is_array() || t_arr->items.empty() || (int) t_arr->items.size() > kMaxTargets) {
        err = "dflash2: invalid target_layer_ids";
        return false;
    }
    const int shift = env_shift();
    target_layers_.clear();
    tap_layers_.clear();
    for (const Json& it : t_arr->items) {
        const int tid = (int) it.i64();
        target_layers_.push_back(tid);
        tap_layers_.push_back(tid + shift);
    }

    const Json* tensors = df->get("tensors");
    if (!tensors || !tensors->is_object()) {
        err = "dflash2: missing tensors table in meta[\"dflash2\"]";
        return false;
    }

    const FileRange sec = mf.range("dflash2/data");
    const int fidx = reads.file(sec.path);
    int dev = 0;
    cudaGetDevice(&dev);

    auto queue_dev = [&](const std::string& name, void* dst, uint64_t expect_bytes) -> bool {
        const Json* tj = tensors->get(name);
        if (!tj || !tj->is_object()) {
            err = "dflash2: missing tensor " + name;
            return false;
        }
        const uint64_t off = (uint64_t) tj->get("offset")->u64();
        const uint64_t nb = (uint64_t) tj->get("bytes")->u64();
        if (expect_bytes != 0 && nb != expect_bytes) {
            err = "dflash2: tensor " + name + " size mismatch (" + std::to_string(nb) + " vs " + std::to_string(expect_bytes) + ")";
            return false;
        }
        LoadItem it;
        it.file = fidx;
        it.off = sec.offset + off;
        it.bytes = nb;
        it.dev = dst;
        it.device = dev;
        reads.add(it);
        return true;
    };

    auto alloc_q8 = [&](const std::string& name, int64_t rows, int64_t cols, uint8_t*& out_ptr) -> bool {
        const uint64_t nb = q8_bytes(rows, cols);
        out_ptr = (uint8_t*) dev_alloc((size_t) nb, err);
        if (!out_ptr) return false;
        pending_q8_.push_back({out_ptr, rows, cols});
        return queue_dev(name, out_ptr, nb);
    };

    auto alloc_f32 = [&](const std::string& name, int64_t count, float*& out_ptr) -> bool {
        const uint64_t nb = (uint64_t) count * sizeof(float);
        out_ptr = (float*) dev_alloc((size_t) nb, err);
        if (!out_ptr) return false;
        return queue_dev(name, out_ptr, nb);
    };

    const int n_targets = (int) target_layers_.size();
    fc_.assign((size_t) n_targets, nullptr);
    for (int j = 0; j < n_targets; ++j) {
        if (!alloc_q8("fc." + std::to_string(j) + ".weight", hidden_size_, hidden_size_, fc_[(size_t) j])) return false;
    }
    if (!alloc_f32("hidden_norm.weight", hidden_size_, hidden_norm_)) return false;
    if (!alloc_f32("norm.weight", hidden_size_, norm_)) return false;

    const int groups = hidden_size_ / conv_group_;
    const int dyn_rows = 2 * 2 * groups;
    const int aq = n_head_ * head_dim_;
    const int kv = n_kv_ * head_dim_;

    layers_.resize((size_t) n_layers_);
    for (int l = 0; l < n_layers_; ++l) {
        LayerWeights& L = layers_[(size_t) l];
        const std::string p = "blk." + std::to_string(l) + ".";
        if (!alloc_q8(p + "attn_q.weight", aq, hidden_size_, L.attn_q)) return false;
        if (!alloc_q8(p + "attn_k.weight", kv, hidden_size_, L.attn_k)) return false;
        if (!alloc_q8(p + "attn_v.weight", kv, hidden_size_, L.attn_v)) return false;
        if (!alloc_q8(p + "attn_output.weight", hidden_size_, aq, L.attn_output)) return false;
        if (!alloc_q8(p + "ffn_gate.weight", intermediate_size_, hidden_size_, L.ffn_gate)) return false;
        if (!alloc_q8(p + "ffn_up.weight", intermediate_size_, hidden_size_, L.ffn_up)) return false;
        if (!alloc_q8(p + "ffn_down.weight", hidden_size_, intermediate_size_, L.ffn_down)) return false;
        if (!alloc_q8(p + "attn_conv.weight", dyn_rows, hidden_size_, L.attn_conv)) return false;
        if (!alloc_q8(p + "ffn_conv.weight", dyn_rows, hidden_size_, L.ffn_conv)) return false;
        if (!alloc_f32(p + "attn_norm.weight", hidden_size_, L.attn_norm)) return false;
        if (!alloc_f32(p + "ffn_norm.weight", hidden_size_, L.ffn_norm)) return false;
        if (!alloc_f32(p + "attn_q_norm.weight", head_dim_, L.q_norm)) return false;
        if (!alloc_f32(p + "attn_k_norm.weight", head_dim_, L.k_norm)) return false;
        if (!alloc_f32(p + "attn_conv.base", 4ll * hidden_size_, L.attn_conv_base)) return false;
        if (!alloc_f32(p + "ffn_conv.base", 4ll * hidden_size_, L.ffn_conv_base)) return false;
    }

    {
        const uint64_t nb = (uint64_t) selector_rank_ * (uint64_t) hidden_size_ * sizeof(uint16_t);
        sel_hidden_ = (uint16_t*) dev_alloc((size_t) nb, err);
        if (!sel_hidden_ || !queue_dev("selector.hidden.weight", sel_hidden_, nb)) return false;
    }

    auto alloc_mapped_cb = [&](const std::string& name, uint16_t*& host_ptr, const uint16_t*& dev_ptr) -> bool {
        const Json* tj = tensors->get(name);
        if (!tj || !tj->is_object()) {
            err = "dflash2: missing tensor " + name;
            return false;
        }
        const uint64_t off = (uint64_t) tj->get("offset")->u64();
        const uint64_t nb = (uint64_t) tj->get("bytes")->u64();
        const uint64_t expect = (uint64_t) n_vocab_ * (uint64_t) selector_rank_ * sizeof(uint16_t);
        if (nb != expect) {
            err = "dflash2: codebook " + name + " size mismatch";
            return false;
        }
        if (cudaHostAlloc((void**) &host_ptr, (size_t) nb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            err = "dflash2: cudaHostAllocMapped failed for " + name;
            return false;
        }
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, host_ptr, 0) != cudaSuccess) {
            err = "dflash2: cudaHostGetDevicePointer failed for " + name;
            return false;
        }
        dev_ptr = (const uint16_t*) dp;
        host_bytes_ += nb;
        LoadItem it;
        it.file = fidx;
        it.off = sec.offset + off;
        it.bytes = nb;
        it.host = (uint8_t*) host_ptr;
        reads.add(it);
        return true;
    };
    if (!alloc_mapped_cb("selector.pred", pred_host_, d_pred_)) return false;
    if (!alloc_mapped_cb("selector.succ", succ_host_, d_succ_)) return false;

    // Fixed sliding-window FP16 KV ring per store: [ring_cap][n_kv][head_dim] per layer.
    const int num_stores = n_slots_ + 1;
    const size_t kv_bytes = (size_t) ring_cap_ * (size_t) kv * sizeof(uint16_t);
    stores_.resize((size_t) num_stores);
    for (int st = 0; st < num_stores; ++st) {
        stores_[(size_t) st].dk.resize((size_t) n_layers_, nullptr);
        stores_[(size_t) st].dv.resize((size_t) n_layers_, nullptr);
        for (int l = 0; l < n_layers_; ++l) {
            stores_[(size_t) st].dk[(size_t) l] = (uint16_t*) dev_alloc(kv_bytes, err);
            stores_[(size_t) st].dv[(size_t) l] = (uint16_t*) dev_alloc(kv_bytes, err);
            if (!stores_[(size_t) st].dk[(size_t) l] || !stores_[(size_t) st].dv[(size_t) l]) return false;
        }
    }

    // Tap buffers (verify F32 + prefill tail BF16).
    verify_tap_.resize((size_t) n_targets, nullptr);
    prefill_tap_.resize((size_t) n_targets, nullptr);
    for (int j = 0; j < n_targets; ++j) {
        verify_tap_[(size_t) j] = (float*) dev_alloc((size_t) max_verify_S_ * (size_t) hidden_size_ * sizeof(float), err);
        prefill_tap_[(size_t) j] = (uint16_t*) dev_alloc((size_t) sliding_window_ * (size_t) hidden_size_ * sizeof(uint16_t), err);
        if (!verify_tap_[(size_t) j] || !prefill_tap_[(size_t) j]) return false;
        cudaMemset(verify_tap_[(size_t) j], 0, (size_t) max_verify_S_ * (size_t) hidden_size_ * sizeof(float));
    }

    // Decide head scoring mode (#1423) before sizing draft scratch buffers:
    // Listed (4.9x faster, ~1.5 MiB) when Q8_0 non-planar head is available.
    head_mode_ = Dflash2Head::Whole;
    n_base_ = 0;
    n_scored_ = n_vocab_;
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev);
    const bool q80_rows_ok = !env_head_whole() && cc_major >= 8 && head_->type() == 8 && !head_->planes() &&
                             hidden_size_ >= 1024 && (hidden_size_ % 32) == 0;
    if (q80_rows_ok) {
        std::vector<int32_t> base_ids;
        if (mf.find("mtp/draft_vocab") != nullptr) {
            if (!dflash2_read_list(mf.range("mtp/draft_vocab"), n_vocab_, selector_top_k_, base_ids, err)) {
                return false;
            }
        } else {
            base_ids = dflash2_default_bpe_list(n_vocab_);
        }
        if ((int) base_ids.size() >= selector_top_k_ && (int64_t) base_ids.size() + Dflash2CtxRows::kRows <= n_vocab_) {
            head_mode_ = Dflash2Head::Listed;
            n_base_ = (int) base_ids.size();
            n_scored_ = n_base_ + (int) Dflash2CtxRows::kRows;
            ctx_rows_.reset(n_vocab_, base_ids.data(), n_base_);
            d_row_ids_ = (int32_t*) dev_alloc((size_t) n_scored_ * sizeof(int32_t), err);
            if (!d_row_ids_) return false;
            std::vector<int32_t> init_ids((size_t) n_scored_, -1);
            std::copy(base_ids.begin(), base_ids.end(), init_ids.begin());
            if (cudaMemcpy(d_row_ids_, init_ids.data(), (size_t) n_scored_ * sizeof(int32_t),
                           cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaHostAlloc((void**) &ctx_stage_, (size_t) Dflash2CtxRows::kRows * sizeof(int32_t),
                              cudaHostAllocDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&ctx_ev_, cudaEventDisableTiming) != cudaSuccess) {
                err = "dflash2: failed to initialize listed draft-vocab buffers";
                return false;
            }
            basalt::log::info("basalt dflash2", "draft head: listed (%d base + %lld ctx = %d of %d rows, %s)",
                              n_base_, (long long) Dflash2CtxRows::kRows, n_scored_, n_vocab_,
                              mf.find("mtp/draft_vocab") != nullptr ? "pack mtp/draft_vocab" : "default BPE+special");
        }
    }

    // Scratch buffers (commit_prefill up to kRows=64 rows; draft up to max_batch_pass_ blocks).
    max_batch_pass_ = n_slots_ > 0 ? std::min(n_slots_, head_mode_ == Dflash2Head::Listed ? 8 : 2) : 1;
    const int D1 = std::max(1, block_size_ - 1);
    const int R_max = max_batch_pass_ * block_size_;
    const int D_max = max_batch_pass_ * D1;
    const int max_c = basalt::kernels::wgemm::kRows;  // 64
    const size_t act_b = std::max({basalt::kernels::wgemm::act_bytes(hidden_size_),
                                   basalt::kernels::wgemm::act_bytes(intermediate_size_),
                                   basalt::kernels::wgemm::act_bytes(aq)});
    // wgemm::act_bytes(K) is [16][K] bf16; for up to 64 rows we allocate 4 * act_bytes.
    d_act_ = dev_alloc(act_b * 4, err);
    d_acc_ = (float*) dev_alloc((size_t) max_c * (size_t) hidden_size_ * sizeof(float), err);
    d_x_ = (float*) dev_alloc((size_t) R_max * (size_t) hidden_size_ * sizeof(float), err);
    d_xn_ = (float*) dev_alloc((size_t) std::max(max_c, R_max) * (size_t) hidden_size_ * sizeof(float), err);
    d_tmp_ = (float*) dev_alloc((size_t) std::max(max_c, R_max) * (size_t) hidden_size_ * sizeof(float), err);
    d_dyn_ = (float*) dev_alloc((size_t) R_max * (size_t) dyn_rows * sizeof(float), err);
    d_q_ = (float*) dev_alloc((size_t) R_max * (size_t) aq * sizeof(float), err);
    d_qo_ = (float*) dev_alloc((size_t) R_max * (size_t) aq * sizeof(float), err);
    d_k_ = (float*) dev_alloc((size_t) std::max(max_c, R_max) * (size_t) kv * sizeof(float), err);
    d_v_ = (float*) dev_alloc((size_t) std::max(max_c, R_max) * (size_t) kv * sizeof(float), err);
    d_gate_ = (float*) dev_alloc((size_t) R_max * (size_t) intermediate_size_ * sizeof(float), err);
    d_up_ = (float*) dev_alloc((size_t) R_max * (size_t) intermediate_size_ * sizeof(float), err);

    const size_t attn_sc = basalt::kernels::gqa_decode_scratch_floats(ring_cap_, R_max, n_head_, head_dim_);
    d_attn_scratch_ = (float*) dev_alloc(attn_sc * sizeof(float), err);
    d_head_xq_ = dev_alloc((size_t) max_batch_pass_ * basalt::kernels::native_q8_1_bytes(hidden_size_, block_size_), err);
    d_logits_ = (float*) dev_alloc((size_t) D_max * (size_t) n_scored_ * sizeof(float), err);
    d_sel_h_ = (float*) dev_alloc((size_t) D_max * (size_t) selector_rank_ * sizeof(float), err);
    d_lp_ = (float*) dev_alloc((size_t) D_max * (size_t) basalt::kernels::kLogprobStride * sizeof(float), err);
    d_lp_scratch_ = (float*) dev_alloc(basalt::kernels::row_logprobs_scratch_floats(D_max, n_scored_) * sizeof(float), err);
    d_pos_ = (int32_t*) dev_alloc((size_t) (R_max * 4) * sizeof(int32_t), err);
    d_tok_ = d_pos_ ? d_pos_ + R_max * 3 : nullptr;
    d_out_ids_ = (int32_t*) dev_alloc((size_t) num_stores * (size_t) D1 * sizeof(int32_t), err);
    d_out_probs_ = (float*) dev_alloc((size_t) num_stores * (size_t) D1 * sizeof(float), err);
    d_q_ids_ = (int32_t*) dev_alloc((size_t) num_stores * (size_t) D1 * (size_t) selector_top_k_ * sizeof(int32_t), err);
    d_q_p_ = (float*) dev_alloc((size_t) num_stores * (size_t) D1 * (size_t) selector_top_k_ * sizeof(float), err);
    d_mask_x_ = (float*) dev_alloc((size_t) D1 * (size_t) hidden_size_ * sizeof(float), err);
    d_mask_ids_ = (int32_t*) dev_alloc((size_t) D_max * sizeof(int32_t), err);
    d_pairs_ = (float*) dev_alloc(
        basalt::kernels::candidate_path_pair_floats(D1, selector_top_k_) * sizeof(float), err);

    // Disjoint commit scratch + stream/events for overlapped commit_verify (#1490).
    d_c_act_ = dev_alloc(act_b * 4, err);
    d_c_xn_ = (float*) dev_alloc((size_t) max_c * (size_t) hidden_size_ * sizeof(float), err);
    d_c_k_ = (float*) dev_alloc((size_t) max_c * (size_t) kv * sizeof(float), err);
    d_c_v_ = (float*) dev_alloc((size_t) max_c * (size_t) kv * sizeof(float), err);
    d_c_pos_ = (int32_t*) dev_alloc((size_t) max_c * 3 * sizeof(int32_t), err);

    if (cudaHostAlloc((void**) &h_pos_, (size_t) (R_max * 4) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_out_ids_, (size_t) num_stores * (size_t) D1 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_out_probs_, (size_t) num_stores * (size_t) D1 * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_c_pos_, (size_t) max_c * 3 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
        err = "dflash2: cudaHostAlloc staging failed";
        return false;
    }
    h_tok_ = h_pos_ + R_max * 3;
    if (d_mask_ids_) {
        std::vector<int32_t> mids((size_t) D_max, mask_token_id_);
        if (cudaMemcpy(d_mask_ids_, mids.data(), mids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: mask id upload failed";
            return false;
        }
    }

    int least = 0, greatest = 0;
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    if (cudaStreamCreateWithPriority(&commit_stream_, cudaStreamNonBlocking, greatest) != cudaSuccess ||
        cudaEventCreateWithFlags(&commit_start_ev_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&commit_done_ev_, cudaEventDisableTiming) != cudaSuccess) {
        err = "dflash2: failed to create commit stream/events";
        return false;
    }
    commit_ev_.assign((size_t) n_layers_, nullptr);
    for (cudaEvent_t& ev : commit_ev_) {
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            err = "dflash2: failed to create commit layer event";
            return false;
        }
    }

    if (!d_act_ || !d_acc_ || !d_x_ || !d_xn_ || !d_tmp_ || !d_dyn_ || !d_q_ || !d_qo_ ||
        !d_k_ || !d_v_ || !d_gate_ || !d_up_ || !d_attn_scratch_ || !d_head_xq_ ||
        !d_logits_ || !d_sel_h_ || !d_lp_ || !d_lp_scratch_ || !d_tok_ || !d_pos_ || !d_out_ids_ || !d_out_probs_ ||
        !d_q_ids_ || !d_q_p_ || !d_mask_x_ || !d_mask_ids_ || !d_pairs_ || !d_c_act_ || !d_c_xn_ || !d_c_k_ ||
        !d_c_v_ || !d_c_pos_) {
        return false;
    }

    // Size wgemm workspace across all calls QfnDflash2 makes.
    namespace wg = basalt::kernels::wgemm;
    size_t max_p = 0, max_t = 0;
    auto need = [&](wg::Format fmt, int64_t K, std::initializer_list<int64_t> rows) {
        wg::Call c;
        c.fmt = fmt;
        c.K = K;
        c.n = 0;
        for (int64_t r : rows) c.m[c.n++].rows = r;
        size_t p = 0, t = 0;
        wg::workspace_need(c, p, t);
        max_p = std::max(max_p, p);
        max_t = std::max(max_t, t);
    };
    need(wg::Format::Q8, hidden_size_, {hidden_size_});
    need(wg::Format::Q8, hidden_size_, {kv, kv});
    need(wg::Format::Q8, hidden_size_, {dyn_rows});
    need(wg::Format::Q8, hidden_size_, {aq, kv, kv});
    need(wg::Format::Q8, hidden_size_, {intermediate_size_, intermediate_size_});
    need(wg::Format::Q8, intermediate_size_, {hidden_size_});
    need(wg::Format::Bf16, hidden_size_, {selector_rank_});
    wg_ws_.partial_floats = max_p;
    wg_ws_.tickets_n = max_t;
    wg_ws_.partial = (float*) dev_alloc(max_p * sizeof(float), err);
    wg_ws_.tickets = (int32_t*) dev_alloc(max_t * sizeof(int32_t), err);
    c_wg_ws_.partial_floats = max_p;
    c_wg_ws_.tickets_n = max_t;
    c_wg_ws_.partial = (float*) dev_alloc(max_p * sizeof(float), err);
    c_wg_ws_.tickets = (int32_t*) dev_alloc(max_t * sizeof(int32_t), err);
    if (!wg_ws_.partial || !wg_ws_.tickets || !c_wg_ws_.partial || !c_wg_ws_.tickets) return false;
    cudaMemset(wg_ws_.tickets, 0, max_t * sizeof(int32_t));
    cudaMemset(c_wg_ws_.tickets, 0, max_t * sizeof(int32_t));

    rope_ = basalt::kernels::RopeSpec{};
    rope_.rot = head_dim_;
    rope_.theta = rope_theta_;

    for (int st = 0; st < num_stores; ++st) reset_store(st, 0);
    return true;
}

bool QfnDflash2::finish(std::string& err) {
    if (pending_q8_.empty()) {
        loaded_ = true;
        return true;
    }
    uint64_t max_bytes = 0;
    for (const auto& q : pending_q8_) max_bytes = std::max(max_bytes, q8_bytes(q.rows, q.cols));
    void* tmp = nullptr;
    if (cudaMalloc(&tmp, (size_t) max_bytes) != cudaSuccess) {
        err = "dflash2: out of VRAM converting Q8_0 weights to planes";
        return false;
    }
    for (const auto& q : pending_q8_) {
        const uint64_t nb = q8_bytes(q.rows, q.cols);
        if (cudaMemcpy(tmp, q.ptr, (size_t) nb, cudaMemcpyDeviceToDevice) != cudaSuccess) {
            cudaFree(tmp);
            err = "dflash2: cudaMemcpy failed during q8_planes";
            return false;
        }
        basalt::kernels::wgemm::q8_planes(tmp, q.rows, q.cols, q.ptr, nullptr);
    }
    const cudaError_t e = cudaDeviceSynchronize();
    cudaFree(tmp);
    pending_q8_.clear();
    if (e != cudaSuccess) {
        err = std::string("dflash2 finish: ") + cudaGetErrorString(e);
        return false;
    }
    loaded_ = true;
    basalt::log::info("basalt", "dflash2: %d layers, block=%d, window=%d, causal=%d, taps=[%d,%d,%d,%d,%d], "
                      "%.1f MiB VRAM + %.1f MiB mapped host codebooks",
                      n_layers_, block_size_, sliding_window_, is_causal_ ? 1 : 0,
                      tap_layers_.size() > 0 ? tap_layers_[0] : -1,
                      tap_layers_.size() > 1 ? tap_layers_[1] : -1,
                      tap_layers_.size() > 2 ? tap_layers_[2] : -1,
                      tap_layers_.size() > 3 ? tap_layers_[3] : -1,
                      tap_layers_.size() > 4 ? tap_layers_[4] : -1,
                      (double) vram_bytes_ / 1048576.0, (double) host_bytes_ / 1048576.0);
    return true;
}

bool QfnDflash2::commit_kv_from_acc(int store, int n, int64_t pos0, cudaStream_t stream, std::string& err) {
    namespace wg = basalt::kernels::wgemm;
    build_pos3_ptr(h_c_pos_, n, pos0);
    cudaMemcpyAsync(d_c_pos_, h_c_pos_, (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);

    wg::norm_pack(d_acc_, hidden_norm_, eps_, hidden_size_, n, d_c_act_, d_c_xn_, stream);
    const int kv = n_kv_ * head_dim_;
    Store& st = stores_[(size_t) store];
    for (int l = 0; l < n_layers_; ++l) {
        const LayerWeights& L = layers_[(size_t) l];
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = hidden_size_;
        c.n = 2;
        c.m[0] = {L.attn_k, kv, nullptr, d_c_k_, kv};
        c.m[1] = {L.attn_v, kv, nullptr, d_c_v_, kv};
        q8_gemm(basalt::kernels::q8mma::Table::Split, c, d_c_act_, n, c_wg_ws_, stream);
        basalt::kernels::attn_qk_prepare(nullptr, d_c_k_, d_c_v_, nullptr, L.k_norm, eps_, rope_, d_c_pos_, n, 0, n_kv_,
                                         nullptr, st.dk[(size_t) l], st.dv[(size_t) l], pos0, stream, head_dim_, false,
                                         ring_cap_);
    }
    st.kv_pos = pos0 + n;
    st.kv_start = std::max<int64_t>(std::min(st.kv_start, pos0), st.kv_pos - sliding_window_);
    const cudaError_t e = cudaPeekAtLastError();
    if (e != cudaSuccess) {
        err = std::string("dflash2 commit_kv: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool QfnDflash2::flush_commit_tail(int upto, cudaStream_t cstream, bool record_ev, std::string& err) {
    namespace wg = basalt::kernels::wgemm;
    const int n = commit_n_;
    const int64_t pos0 = commit_pos0_;
    const int kv = n_kv_ * head_dim_;
    Store& st = stores_[(size_t) commit_store_];
    if (commit_next_l_ == 0 && upto > 0) {
        wg::norm_pack(d_acc_, hidden_norm_, eps_, hidden_size_, n, d_c_act_, d_c_xn_, cstream);
    }
    while (commit_next_l_ < upto && commit_next_l_ < n_layers_) {
        const int l = commit_next_l_;
        const LayerWeights& L = layers_[(size_t) l];
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = hidden_size_;
        c.n = 2;
        c.m[0] = {L.attn_k, kv, nullptr, d_c_k_, kv};
        c.m[1] = {L.attn_v, kv, nullptr, d_c_v_, kv};
        q8_gemm(basalt::kernels::q8mma::Table::Split, c, d_c_act_, n, c_wg_ws_, cstream);
        basalt::kernels::attn_qk_prepare(nullptr, d_c_k_, d_c_v_, nullptr, L.k_norm, eps_, rope_, d_c_pos_, n, 0, n_kv_,
                                         nullptr, st.dk[(size_t) l], st.dv[(size_t) l], pos0, cstream, head_dim_, false,
                                         ring_cap_);
        if (record_ev && cudaEventRecord(commit_ev_[(size_t) l], cstream) != cudaSuccess) {
            err = "dflash2: failed to record commit layer event";
            return false;
        }
        ++commit_next_l_;
    }
    if (commit_next_l_ >= n_layers_) {
        if (cudaEventRecord(commit_done_ev_, cstream) != cudaSuccess) {
            err = "dflash2: failed to record commit done event";
            return false;
        }
    }
    return true;
}

bool QfnDflash2::join_commit(cudaStream_t stream, std::string& err) {
    if (!commit_pending_) return true;
    if (commit_next_l_ < n_layers_) {
        if (!flush_commit_tail(n_layers_, commit_stream_, false, err)) return false;
    }
    if (cudaStreamWaitEvent(stream, commit_done_ev_, 0) != cudaSuccess) {
        err = "dflash2: stream wait for commit_done_ev failed";
        return false;
    }
    commit_pending_ = false;
    commit_next_l_ = 0;
    return true;
}

void QfnDflash2::project_verify_taps(int n_rows, int64_t pos0, cudaStream_t stream) {
    namespace wg = basalt::kernels::wgemm;
    build_pos3_ptr(h_c_pos_, n_rows, pos0);
    cudaMemcpyAsync(d_c_pos_, h_c_pos_, (size_t) n_rows * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    const int n_targets = (int) fc_.size();
    for (int j = 0; j < n_targets; ++j) {
        wg::pack(verify_tap_[(size_t) j], hidden_size_, hidden_size_, n_rows, d_c_act_, stream);
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = hidden_size_;
        c.epi = (j == 0) ? wg::Epilogue::Store : wg::Epilogue::Add;
        c.n = 1;
        c.m[0] = {fc_[(size_t) j], hidden_size_, nullptr, d_acc_, hidden_size_};
        wg::gemm(c, d_c_act_, n_rows, c_wg_ws_, stream);
    }
}

bool QfnDflash2::commit_verify(int n_accepted, int64_t pos0, cudaStream_t stream, std::string& err, int store) {
    if (!loaded_ || n_accepted <= 0) return true;
    const int st_idx = store < 0 ? main_store() : store;
    if (st_idx < 0 || st_idx >= (int) stores_.size()) {
        err = "dflash2 commit_verify: invalid store";
        return false;
    }
    if (n_accepted > max_verify_S_) {
        err = "dflash2 commit_verify: n_accepted exceeds max_verify_S";
        return false;
    }
    if (!join_commit(stream, err)) return false;
    if (cudaEventRecord(commit_start_ev_, stream) != cudaSuccess ||
        cudaStreamWaitEvent(commit_stream_, commit_start_ev_, 0) != cudaSuccess) {
        err = "dflash2: failed to fork commit_verify";
        return false;
    }

    project_verify_taps(n_accepted, pos0, commit_stream_);
    commit_store_ = st_idx;
    commit_n_ = n_accepted;
    commit_pos0_ = pos0;
    commit_next_l_ = 0;
    commit_pending_ = true;
    Store& st = stores_[(size_t) commit_store_];
    st.kv_pos = pos0 + n_accepted;
    st.kv_start = std::max(st.kv_start, st.kv_pos - sliding_window_);
    const cudaError_t e = cudaPeekAtLastError();
    if (e != cudaSuccess) {
        err = std::string("dflash2 commit_verify: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool QfnDflash2::commit_after(cudaEvent_t after, int n_rows, int64_t pos0, cudaStream_t join_stream, std::string& err,
                              int store) {
    if (!loaded_ || n_rows <= 0) return true;
    const int st_idx = store < 0 ? main_store() : store;
    if (st_idx < 0 || st_idx >= (int) stores_.size()) {
        err = "dflash2 commit_after: invalid store";
        return false;
    }
    if (n_rows > max_verify_S_) {
        err = "dflash2 commit_after: n_rows exceeds max_verify_S";
        return false;
    }
    if (!join_commit(commit_stream_, err)) return false;
    if (after != nullptr && cudaStreamWaitEvent(commit_stream_, after, 0) != cudaSuccess) {
        err = "dflash2: failed to wait for taps event";
        return false;
    }

    project_verify_taps(n_rows, pos0, commit_stream_);
    commit_store_ = st_idx;
    commit_n_ = n_rows;
    commit_pos0_ = pos0;
    commit_next_l_ = 0;
    commit_pending_ = true;
    if (!flush_commit_tail(n_layers_, commit_stream_, false, err)) return false;
    if (join_stream != nullptr) {
        if (cudaStreamWaitEvent(join_stream, commit_done_ev_, 0) != cudaSuccess) {
            err = "dflash2: failed to join commit_after onto window stream";
            return false;
        }
        commit_pending_ = false;
        commit_next_l_ = 0;
    }
    const cudaError_t e = cudaPeekAtLastError();
    if (e != cudaSuccess) {
        err = std::string("dflash2 commit_after: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

void QfnDflash2::note_commit_kept(int n_kept, int64_t pos0, int store) {
    if (!loaded_) return;
    const int st_idx = store < 0 ? main_store() : store;
    if (st_idx < 0 || st_idx >= (int) stores_.size()) return;
    Store& st = stores_[(size_t) st_idx];
    st.kv_pos = pos0 + std::max(0, n_kept);
    st.kv_start = std::max(st.kv_start, st.kv_pos - sliding_window_);
}

bool QfnDflash2::warm_commit(cudaStream_t stream, std::string& err) {
    if (!loaded_) return true;
    // Run one 1-row commit on commit_stream_ at startup so lazy CUDA modules load on an idle device (#1734).
    if (!commit_after(nullptr, 1, 0, stream, err)) return false;
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "dflash2 warm_commit: stream sync failed";
        return false;
    }
    reset_store(main_store(), 0);
    return true;
}

bool QfnDflash2::commit_verify_batch(const CommitSeg* segs, int n_segs, int total_rows, cudaStream_t stream,
                                     std::string& err) {
    if (!loaded_ || n_segs <= 0 || total_rows <= 0) return true;
    if (total_rows > max_verify_S_) {
        err = "dflash2 commit_verify_batch: total_rows exceeds max_verify_S";
        return false;
    }
    for (int i = 0; i < n_segs; ++i) {
        if (segs[i].store < 0 || segs[i].store >= (int) stores_.size() || segs[i].row0 < 0 ||
            segs[i].count < 0 || segs[i].row0 + segs[i].count > total_rows) {
            err = "dflash2 commit_verify_batch: segment out of range";
            return false;
        }
    }
    if (!join_commit(stream, err)) return false;

    namespace wg = basalt::kernels::wgemm;
    std::memset(h_c_pos_, 0, (size_t) total_rows * 3 * sizeof(int32_t));
    for (int i = 0; i < n_segs; ++i) {
        if (segs[i].count > 0) build_pos3_ptr(h_c_pos_ + (size_t) segs[i].row0 * 3, segs[i].count, segs[i].pos0);
    }
    cudaMemcpyAsync(d_c_pos_, h_c_pos_, (size_t) total_rows * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    const int n_targets = (int) fc_.size();
    for (int j = 0; j < n_targets; ++j) {
        wg::pack(verify_tap_[(size_t) j], hidden_size_, hidden_size_, total_rows, d_c_act_, stream);
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = hidden_size_;
        c.epi = (j == 0) ? wg::Epilogue::Store : wg::Epilogue::Add;
        c.n = 1;
        c.m[0] = {fc_[(size_t) j], hidden_size_, nullptr, d_acc_, hidden_size_};
        wg::gemm(c, d_c_act_, total_rows, c_wg_ws_, stream);
    }
    wg::norm_pack(d_acc_, hidden_norm_, eps_, hidden_size_, total_rows, d_c_act_, d_c_xn_, stream);
    const int kv = n_kv_ * head_dim_;
    for (int l = 0; l < n_layers_; ++l) {
        const LayerWeights& L = layers_[(size_t) l];
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = hidden_size_;
        c.n = 2;
        c.m[0] = {L.attn_k, kv, nullptr, d_c_k_, kv};
        c.m[1] = {L.attn_v, kv, nullptr, d_c_v_, kv};
        q8_gemm(basalt::kernels::q8mma::Table::Split, c, d_c_act_, total_rows, c_wg_ws_, stream);
        for (int i = 0; i < n_segs; ++i) {
            if (segs[i].count <= 0) continue;
            Store& st = stores_[(size_t) segs[i].store];
            const size_t roff = (size_t) segs[i].row0 * (size_t) kv;
            basalt::kernels::attn_qk_prepare(nullptr, d_c_k_ + roff, d_c_v_ + roff, nullptr, L.k_norm, eps_, rope_,
                                             d_c_pos_ + (size_t) segs[i].row0 * 3, segs[i].count, 0, n_kv_, nullptr,
                                             st.dk[(size_t) l], st.dv[(size_t) l], segs[i].pos0, stream, head_dim_, false,
                                             ring_cap_);
        }
    }
    for (int i = 0; i < n_segs; ++i) {
        if (segs[i].count <= 0) continue;
        Store& st = stores_[(size_t) segs[i].store];
        st.kv_pos = segs[i].pos0 + segs[i].count;
        st.kv_start = std::max(st.kv_start, st.kv_pos - sliding_window_);
    }
    const cudaError_t e = cudaPeekAtLastError();
    if (e != cudaSuccess) {
        err = std::string("dflash2 commit_verify_batch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool QfnDflash2::prefill_tap_bf16(int slot, const uint16_t* mixed_bf, int64_t T, int64_t p0, int64_t prompt_end,
                                  cudaStream_t stream, std::string& err) {
    if (!loaded_ || slot < 0 || slot >= (int) prefill_tap_.size()) return true;
    const int64_t keep_from = std::max<int64_t>(0, prompt_end - sliding_window_);
    const int64_t ov_a = std::max(p0, keep_from);
    const int64_t ov_b = std::min(p0 + T, prompt_end);
    if (ov_a >= ov_b) return true;
    const int64_t count = ov_b - ov_a;
    const int64_t src_off = ov_a - p0;
    const int64_t dst_off = ov_a - keep_from;
    if (dst_off < 0 || dst_off + count > sliding_window_) {
        err = "dflash2 prefill_tap_bf16: tail slice out of bounds";
        return false;
    }
    const cudaError_t e = cudaMemcpyAsync(
        prefill_tap_[(size_t) slot] + (size_t) dst_off * (size_t) hidden_size_,
        mixed_bf + (size_t) src_off * (size_t) hidden_size_,
        (size_t) count * (size_t) hidden_size_ * sizeof(uint16_t),
        cudaMemcpyDeviceToDevice, stream);
    if (e != cudaSuccess) {
        err = std::string("dflash2 prefill_tap_bf16: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool QfnDflash2::commit_prefill(int64_t p0, int64_t T, int64_t prompt_end, cudaStream_t stream, std::string& err,
                                int store) {
    if (!loaded_) return true;
    const int st_idx = store < 0 ? main_store() : store;
    if (st_idx < 0 || st_idx >= (int) stores_.size()) {
        err = "dflash2 commit_prefill: invalid store";
        return false;
    }
    if (!join_commit(stream, err)) return false;
    const int64_t keep_from = std::max<int64_t>(0, prompt_end - sliding_window_);
    const int64_t ov_a = std::max(p0, keep_from);
    const int64_t ov_b = std::min(p0 + T, prompt_end);
    if (ov_a >= ov_b) return true;

    namespace wg = basalt::kernels::wgemm;
    const int64_t total = ov_b - ov_a;
    const int64_t base_dst = ov_a - keep_from;
    const int n_targets = (int) fc_.size();
    const int max_c = wg::kRows;  // 64

    for (int64_t off = 0; off < total; off += max_c) {
        const int c = (int) std::min<int64_t>(max_c, total - off);
        for (int j = 0; j < n_targets; ++j) {
            const uint16_t* src = prefill_tap_[(size_t) j] + (size_t) (base_dst + off) * (size_t) hidden_size_;
            basalt::kernels::to_f32(src, d_tmp_, (int64_t) c * (int64_t) hidden_size_, stream);
            wg::pack(d_tmp_, hidden_size_, hidden_size_, c, d_act_, stream);
            wg::Call call;
            call.fmt = wg::Format::Q8;
            call.K = hidden_size_;
            call.epi = (j == 0) ? wg::Epilogue::Store : wg::Epilogue::Add;
            call.n = 1;
            call.m[0] = {fc_[(size_t) j], hidden_size_, nullptr, d_acc_, hidden_size_};
            wg::gemm(call, d_act_, c, wg_ws_, stream);
        }
        if (!commit_kv_from_acc(st_idx, c, ov_a + off, stream, err)) return false;
    }
    return true;
}

void QfnDflash2::draft_pre_attn(int l, int rows, int block_T, cudaStream_t stream) {
    namespace wg = basalt::kernels::wgemm;
    const int H = hidden_size_;
    const int AQ = n_head_ * head_dim_;
    const int KV = n_kv_ * head_dim_;
    const int groups = H / conv_group_;
    const int dyn_rows = 2 * 2 * groups;
    const LayerWeights& L = layers_[(size_t) l];

    wg::norm_pack(d_x_, L.attn_norm, eps_, H, rows, d_act_, d_xn_, stream);
    {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = H;
        c.n = 1;
        c.m[0] = {L.attn_conv, dyn_rows, nullptr, d_dyn_, dyn_rows};
        q8_gemm(basalt::kernels::q8mma::Table::Split, c, d_act_, rows, wg_ws_, stream);
    }
    basalt::kernels::dyn_conv2_bf16(d_xn_, d_dyn_, dyn_rows, L.attn_conv_base, d_act_, rows, H, conv_group_, stream, block_T);
    {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = H;
        c.n = 3;
        c.m[0] = {L.attn_q, AQ, nullptr, d_q_, AQ};
        c.m[1] = {L.attn_k, KV, nullptr, d_k_, KV};
        c.m[2] = {L.attn_v, KV, nullptr, d_v_, KV};
        q8_gemm(basalt::kernels::q8mma::Table::Split, c, d_act_, rows, wg_ws_, stream);
    }
}

void QfnDflash2::draft_post_attn(int l, int rows, int block_T, cudaStream_t stream) {
    namespace wg = basalt::kernels::wgemm;
    const int H = hidden_size_;
    const int FF = intermediate_size_;
    const int AQ = n_head_ * head_dim_;
    const int groups = H / conv_group_;
    const int dyn_rows = 2 * 2 * groups;
    const LayerWeights& L = layers_[(size_t) l];

    {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = AQ;
        c.n = 1;
        c.m[0] = {L.attn_output, H, nullptr, d_tmp_, H};
        q8_gemm(basalt::kernels::q8mma::Table::Projection, c, d_act_, rows, wg_ws_, stream);
    }
    basalt::kernels::dyn_conv2_add(d_tmp_, d_dyn_ + 2 * groups, dyn_rows, L.attn_conv_base + 2 * H, d_x_, rows, H,
                                   conv_group_, stream, block_T);

    wg::norm_pack(d_x_, L.ffn_norm, eps_, H, rows, d_act_, d_xn_, stream);
    {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = H;
        c.n = 1;
        c.m[0] = {L.ffn_conv, dyn_rows, nullptr, d_dyn_, dyn_rows};
        q8_gemm(basalt::kernels::q8mma::Table::Split, c, d_act_, rows, wg_ws_, stream);
    }
    basalt::kernels::dyn_conv2_bf16(d_xn_, d_dyn_, dyn_rows, L.ffn_conv_base, d_act_, rows, H, conv_group_, stream, block_T);
    {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = H;
        c.n = 2;
        c.m[0] = {L.ffn_gate, FF, nullptr, d_gate_, FF};
        c.m[1] = {L.ffn_up, FF, nullptr, d_up_, FF};
        q8_gemm(basalt::kernels::q8mma::Table::SwiGLU, c, d_act_, rows, wg_ws_, stream);
    }
    basalt::kernels::swiglu_bf16(d_gate_, d_up_, d_act_, rows, FF, FF, stream);
    {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = FF;
        c.n = 1;
        c.m[0] = {L.ffn_down, H, nullptr, d_tmp_, H};
        q8_gemm(basalt::kernels::q8mma::Table::Projection, c, d_act_, rows, wg_ws_, stream);
    }
    basalt::kernels::dyn_conv2_add(d_tmp_, d_dyn_ + 2 * groups, dyn_rows, L.ffn_conv_base + 2 * H, d_x_, rows, H,
                                   conv_group_, stream, block_T);
}

void QfnDflash2::draft_head(int n_draft, int store, cudaStream_t stream, bool& head_ok) {
    namespace wg = basalt::kernels::wgemm;
    const int H = hidden_size_;
    wg::norm_pack(d_x_ + H, norm_, eps_, H, n_draft, d_act_, d_xn_, stream);
    if (head_mode_ == Dflash2Head::Listed) {
        basalt::kernels::native_quantize_q8_1(d_xn_, d_head_xq_, H, n_draft, stream);
        head_ok = basalt::kernels::native_q8_0_mmvq_rows(head_->weights(), d_row_ids_, d_head_xq_,
                                                         d_logits_, H, n_scored_, n_draft, stream);
    } else {
        std::string ignored;
        head_ok = head_->run_rows(d_xn_, n_draft, d_head_xq_, d_logits_, stream, ignored);
    }
    {
        wg::Call c;
        c.fmt = wg::Format::Bf16;
        c.K = H;
        c.n = 1;
        c.m[0] = {(const uint8_t*) sel_hidden_, selector_rank_, nullptr, d_sel_h_, selector_rank_};
        wg::gemm(c, d_act_, n_draft, wg_ws_, stream);
    }
    basalt::kernels::row_logprobs(d_logits_, n_draft, head_mode_ == Dflash2Head::Listed ? n_scored_ : n_vocab_,
                                  d_mask_ids_, selector_top_k_, d_lp_, d_lp_scratch_, stream,
                                  head_mode_ == Dflash2Head::Listed ? d_row_ids_ : nullptr);
    (void) store;
}

void QfnDflash2::draft_part(int k, const NativeEmbed* emb, int n_draft, int store, cudaStream_t stream, bool& head_ok) {
    if (k == 0) emb->gather_dev(d_tok_, 1, d_x_, stream);
    else draft_post_attn(k - 1, block_size_, 0, stream);
    if (k < n_layers_) draft_pre_attn(k, block_size_, 0, stream);
    else draft_head(n_draft, store, stream, head_ok);
}

void QfnDflash2::run_draft_part(int k, const NativeEmbed* emb, int n_draft, int store, cudaStream_t stream, bool& head_ok) {
    if (graphs_on_ && n_draft == block_size_ - 1 && draft_graphs_.size() == (size_t) n_layers_ + 1) {
        cudaGraphExec_t& g = draft_graphs_[(size_t) k];
        if (!g) {
            cudaGraph_t graph = nullptr;
            bool ok = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess;
            if (ok) {
                draft_part(k, emb, n_draft, store, stream, head_ok);
                ok = head_ok && cudaStreamEndCapture(stream, &graph) == cudaSuccess &&
                     cudaGraphInstantiateWithFlags(&g, graph, 0) == cudaSuccess;
            }
            if (graph) cudaGraphDestroy(graph);
            if (!ok) {
                (void) cudaGetLastError();
                if (g) cudaGraphExecDestroy(g);
                g = nullptr;
                graphs_on_ = false;
                basalt::log::warn("basalt dflash2", "drafter graphs failed to capture; falling back to direct launches");
            }
        }
        if (g && cudaGraphLaunch(g, stream) == cudaSuccess) return;
        (void) cudaGetLastError();
        graphs_on_ = false;
    }
    draft_part(k, emb, n_draft, store, stream, head_ok);
}

bool QfnDflash2::draft_launch(int32_t anchor, int64_t pos, int max_drafts, cudaStream_t stream, std::string& err,
                              float temp, uint64_t seed, int store_arg) {
    if (!loaded_) {
        err = "dflash2: not loaded";
        return false;
    }
    const NativeEmbed* emb = native_embed();
    if (!emb) {
        err = "dflash2: native_embed is null";
        return false;
    }

    const int B = block_size_;  // 8
    const int D1 = B - 1;
    const int H = hidden_size_;
    const int store = store_arg < 0 ? main_store() : store_arg;
    if (store < 0 || store >= (int) stores_.size()) {
        err = "dflash2 draft_launch: invalid store";
        return false;
    }
    Store& st = stores_[(size_t) store];

    if (!mask_x_set_) {
        for (int i = 1; i < B; ++i) h_tok_[i] = mask_token_id_;
        cudaMemcpyAsync(d_tok_ + 1, h_tok_ + 1, (size_t) D1 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        emb->gather_dev(d_tok_ + 1, D1, d_mask_x_, stream);
        mask_x_set_ = true;
    }

    h_tok_[0] = anchor;
    for (int i = 0; i < B; ++i) {
        const int32_t p = (int32_t) (pos + i);
        h_pos_[i * 3 + 0] = p;
        h_pos_[i * 3 + 1] = p;
        h_pos_[i * 3 + 2] = p;
    }

    cudaMemcpyAsync(d_pos_, h_pos_, (size_t) (B * 3) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_tok_, h_tok_, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_x_ + H, d_mask_x_, (size_t) D1 * (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, stream);

    // Overlap commit_verify's K/V ring writes layer-by-layer unless the ring cells overlap (#1490),
    // or all layers were already queued by commit_after.
    bool forked = commit_pending_;
    if (forked && (commit_next_l_ >= n_layers_ || commit_store_ != store ||
                   !cells_apart(commit_pos0_, commit_n_, pos, B, ring_cap_))) {
        if (!join_commit(stream, err)) return false;
        forked = false;
    }

    // Run round 0 ungraphed so every kernel initializes once before CUDA graph capture (#1488).
    if (draft_graphs_.empty() && draft_rounds_ > 0) draft_graphs_.assign((size_t) n_layers_ + 1, nullptr);
    ++draft_rounds_;

    bool head_ok = true;
    for (int l = 0; l < n_layers_; ++l) {
        run_draft_part(l, emb, D1, store, stream, head_ok);
        const LayerWeights& L = layers_[(size_t) l];
        basalt::kernels::attn_qk_prepare(d_q_, d_k_, d_v_, L.q_norm, L.k_norm, eps_, rope_, d_pos_, B,
                                         n_head_, n_kv_, d_qo_, st.dk[(size_t) l], st.dv[(size_t) l], pos, stream,
                                         head_dim_, false, ring_cap_);
        if (forked) {
            if (!flush_commit_tail(l + 1, commit_stream_, true, err) ||
                cudaStreamWaitEvent(stream, commit_ev_[(size_t) l], 0) != cudaSuccess) {
                if (err.empty()) err = "dflash2: stream wait for commit layer event failed";
                return false;
            }
        }
        int64_t win = sliding_window_;
        bool block_win = false;
        if (st.kv_start > 0 && pos - st.kv_start < (int64_t) sliding_window_ - 1) {
            win = std::max<int64_t>(1, pos - st.kv_start + 1);
            block_win = true;
        }
        basalt::kernels::gqa_window_attn(d_qo_, st.dk[(size_t) l], st.dv[(size_t) l], n_head_, n_kv_, head_dim_,
                                         pos, B, pos + B, win, ring_cap_, d_attn_scratch_, ring_cap_,
                                         nullptr, stream, block_win, {}, is_causal_, (uint16_t*) d_act_);
    }
    if (forked) {
        commit_pending_ = false;
        commit_next_l_ = 0;
    }

    const int n_draft = std::min(D1, max_drafts);
    if (n_draft <= 0) return true;

    if (head_mode_ == Dflash2Head::Listed) {
        std::lock_guard<std::mutex> lk(ctx_mu_);
        if (ctx_rows_.busy() && cudaEventQuery(ctx_ev_) == cudaSuccess) ctx_rows_.released();
        ctx_rows_.note(anchor);
        const Dflash2CtxRows::Upload up = ctx_rows_.stage(ctx_stage_);
        if (up.spans > 0) {
            bool copy_ok = true;
            for (int s = 0; s < up.spans; ++s) {
                if (cudaMemcpyAsync(d_row_ids_ + n_base_ + up.first[s], ctx_stage_ + up.first[s],
                                    (size_t) up.n[s] * sizeof(int32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    copy_ok = false;
                    break;
                }
            }
            if (copy_ok && cudaEventRecord(ctx_ev_, stream) == cudaSuccess) ctx_rows_.sent(up);
            else ctx_rows_.released();
        }
    }

    run_draft_part(n_layers_, emb, n_draft, store, stream, head_ok);
    if (!head_ok) {
        err = head_mode_ == Dflash2Head::Listed
            ? "dflash2: native_q8_0_mmvq_rows unavailable for listed head"
            : "dflash2: head run_rows failed";
        return false;
    }

    int32_t* const out_ids_dev = d_out_ids_ + (size_t) store * (size_t) D1;
    float* const out_probs_dev = d_out_probs_ + (size_t) store * (size_t) D1;
    int32_t* const h_ids_out = h_out_ids_ + (size_t) store * (size_t) D1;
    float* const h_probs_out = h_out_probs_ + (size_t) store * (size_t) D1;
    basalt::kernels::CandidateDraw draw;
    if (temp > 0.0f) {
        draw.temperature = temp;
        draw.seed = seed;
        draw.pos0 = pos + 1;
        draw.q_ids = d_q_ids_ + (size_t) store * (size_t) D1 * (size_t) selector_top_k_;
        draw.q_p = d_q_p_ + (size_t) store * (size_t) D1 * (size_t) selector_top_k_;
    }
    basalt::kernels::candidate_path(d_lp_, basalt::kernels::kLogprobStride, selector_top_k_, d_sel_h_,
                                    d_pred_, d_succ_, selector_rank_, d_tok_, n_draft,
                                    out_ids_dev, out_probs_dev, draw, stream, d_pairs_);

    cudaMemcpyAsync(h_ids_out, out_ids_dev, (size_t) n_draft * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_probs_out, out_probs_dev, (size_t) n_draft * sizeof(float), cudaMemcpyDeviceToHost, stream);
    return true;
}

bool QfnDflash2::draft_wait(int max_drafts, int32_t* out_ids, float* out_probs, cudaStream_t stream, std::string& err,
                            int store_arg) {
    const int n_draft = std::min(block_size_ - 1, max_drafts);
    if (n_draft <= 0) return true;
    const cudaError_t e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) {
        err = std::string("dflash2 draft sync: ") + cudaGetErrorString(e);
        return false;
    }
    const int store = store_arg < 0 ? main_store() : store_arg;
    if (store < 0 || store >= (int) stores_.size()) {
        err = "dflash2 draft_wait: invalid store";
        return false;
    }
    const int D1 = std::max(1, block_size_ - 1);
    std::memcpy(out_ids, h_out_ids_ + (size_t) store * (size_t) D1, (size_t) n_draft * sizeof(int32_t));
    std::memcpy(out_probs, h_out_probs_ + (size_t) store * (size_t) D1, (size_t) n_draft * sizeof(float));
    return true;
}

bool QfnDflash2::draft(int32_t anchor, int64_t pos, int max_drafts, int32_t* out_ids, float* out_probs,
                       cudaStream_t stream, std::string& err, float temp, uint64_t seed, int store) {
    return draft_launch(anchor, pos, max_drafts, stream, err, temp, seed, store) &&
           draft_wait(max_drafts, out_ids, out_probs, stream, err, store);
}

bool QfnDflash2::draft_batch(const DraftReq* reqs, int n_reqs, cudaStream_t stream, std::string& err) {
    if (!loaded_) {
        err = "dflash2: not loaded";
        return false;
    }
    if (n_reqs <= 0) return true;
    const NativeEmbed* emb = native_embed();
    if (!emb) {
        err = "dflash2: native_embed is null";
        return false;
    }
    for (int i = 0; i < n_reqs; ++i) {
        if (reqs[i].store < 0 || reqs[i].store >= (int) stores_.size()) {
            err = "dflash2 draft_batch: store out of range";
            return false;
        }
    }
    if (!join_commit(stream, err)) return false;

    const int B = block_size_;  // 8
    const int D1 = std::max(1, B - 1);
    const int H = hidden_size_;
    const int AQ = n_head_ * head_dim_;
    const int KV = n_kv_ * head_dim_;
    const size_t q_stride = basalt::kernels::native_q8_1_bytes(H, B);

    if (!mask_x_set_) {
        for (int i = 1; i < B; ++i) h_tok_[i] = mask_token_id_;
        cudaMemcpyAsync(d_tok_ + 1, h_tok_ + 1, (size_t) D1 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        emb->gather_dev(d_tok_ + 1, D1, d_mask_x_, stream);
        mask_x_set_ = true;
    }

    for (int off = 0; off < n_reqs; off += max_batch_pass_) {
        const int S = std::min(max_batch_pass_, n_reqs - off);
        const int R = S * B;
        const int D_tot = S * D1;

        for (int s = 0; s < S; ++s) {
            const DraftReq& q = reqs[off + s];
            h_tok_[s * B] = q.anchor;
            for (int i = 1; i < B; ++i) h_tok_[s * B + i] = mask_token_id_;
            for (int i = 0; i < B; ++i) {
                const int32_t p = (int32_t) (q.pos + i);
                h_pos_[(s * B + i) * 3 + 0] = p;
                h_pos_[(s * B + i) * 3 + 1] = p;
                h_pos_[(s * B + i) * 3 + 2] = p;
            }
        }
        cudaMemcpyAsync(d_pos_, h_pos_, (size_t) (R * 3) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_tok_, h_tok_, (size_t) R * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        for (int s = 0; s < S; ++s) {
            emb->gather_dev(d_tok_ + s * B, 1, d_x_ + (size_t) s * B * H, stream);
            cudaMemcpyAsync(d_x_ + (size_t) (s * B + 1) * H, d_mask_x_, (size_t) D1 * (size_t) H * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream);
        }

        for (int l = 0; l < n_layers_; ++l) {
            draft_pre_attn(l, R, B, stream);
            const LayerWeights& L = layers_[(size_t) l];
            basalt::kernels::GqaWindowSeg segs[basalt::kernels::kWindowSegsMax];
            for (int s = 0; s < S; ++s) {
                const DraftReq& q = reqs[off + s];
                Store& st = stores_[(size_t) q.store];
                const size_t row = (size_t) s * B;
                basalt::kernels::attn_qk_prepare(d_q_ + row * AQ, d_k_ + row * KV, d_v_ + row * KV, L.q_norm, L.k_norm,
                                                 eps_, rope_, d_pos_ + row * 3, B, n_head_, n_kv_, d_qo_ + row * AQ,
                                                 st.dk[(size_t) l], st.dv[(size_t) l], q.pos, stream, head_dim_, false,
                                                 ring_cap_);
                int64_t win = sliding_window_;
                bool block_win = false;
                if (st.kv_start > 0 && q.pos - st.kv_start < (int64_t) sliding_window_ - 1) {
                    win = std::max<int64_t>(1, q.pos - st.kv_start + 1);
                    block_win = true;
                }
                basalt::kernels::GqaWindowSeg& seg = segs[s];
                seg.k_cache = st.dk[(size_t) l];
                seg.v_cache = st.dv[(size_t) l];
                seg.pos0 = q.pos;
                seg.T = B;
                seg.hi = q.pos + B;
                seg.window = win;
                seg.cap = ring_cap_;
                seg.block = block_win;
                seg.causal = is_causal_;
            }
            basalt::kernels::gqa_window_attn_segs(d_qo_, n_head_, n_kv_, head_dim_, segs, S, d_attn_scratch_, ring_cap_,
                                                  nullptr, stream, S > 1, (uint16_t*) d_act_);
            draft_post_attn(l, R, B, stream);
        }

        if (head_mode_ == Dflash2Head::Listed) {
            std::lock_guard<std::mutex> lk(ctx_mu_);
            if (ctx_rows_.busy() && cudaEventQuery(ctx_ev_) == cudaSuccess) ctx_rows_.released();
            for (int s = 0; s < S; ++s) ctx_rows_.note(reqs[off + s].anchor);
            const Dflash2CtxRows::Upload up = ctx_rows_.stage(ctx_stage_);
            if (up.spans > 0) {
                bool copy_ok = true;
                for (int sp = 0; sp < up.spans; ++sp) {
                    if (cudaMemcpyAsync(d_row_ids_ + n_base_ + up.first[sp], ctx_stage_ + up.first[sp],
                                        (size_t) up.n[sp] * sizeof(int32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                        copy_ok = false;
                        break;
                    }
                }
                if (copy_ok && cudaEventRecord(ctx_ev_, stream) == cudaSuccess) ctx_rows_.sent(up);
                else ctx_rows_.released();
            }
        }

        {
            namespace wg = basalt::kernels::wgemm;
            for (int s = 0; s < S; ++s) {
                wg::norm_pack(d_x_ + (size_t) (s * B + 1) * H, norm_, eps_, H, D1,
                              (uint16_t*) d_act_ + (size_t) s * D1 * H, d_xn_ + (size_t) s * D1 * H, stream);
            }
            bool head_ok = true;
            for (int s = 0; s < S && head_ok; ++s) {
                const float* xn_s = d_xn_ + (size_t) s * D1 * H;
                float* log_s = d_logits_ + (size_t) s * D1 * n_scored_;
                void* xq_s = static_cast<uint8_t*>(d_head_xq_) + (size_t) s * q_stride;
                if (head_mode_ == Dflash2Head::Listed) {
                    basalt::kernels::native_quantize_q8_1(xn_s, xq_s, H, D1, stream);
                    head_ok = basalt::kernels::native_q8_0_mmvq_rows(head_->weights(), d_row_ids_, xq_s, log_s, H,
                                                                     n_scored_, D1, stream);
                } else {
                    std::string ignored;
                    head_ok = head_->run_rows(xn_s, D1, xq_s, log_s, stream, ignored);
                }
            }
            if (!head_ok) {
                err = head_mode_ == Dflash2Head::Listed
                    ? "dflash2: native_q8_0_mmvq_rows unavailable for listed head"
                    : "dflash2: head run_rows failed";
                return false;
            }
            {
                wg::Call c;
                c.fmt = wg::Format::Bf16;
                c.K = H;
                c.n = 1;
                c.m[0] = {(const uint8_t*) sel_hidden_, selector_rank_, nullptr, d_sel_h_, selector_rank_};
                wg::gemm(c, d_act_, D_tot, wg_ws_, stream);
            }
            basalt::kernels::row_logprobs(d_logits_, D_tot, head_mode_ == Dflash2Head::Listed ? n_scored_ : n_vocab_,
                                          d_mask_ids_, selector_top_k_, d_lp_, d_lp_scratch_, stream,
                                          head_mode_ == Dflash2Head::Listed ? d_row_ids_ : nullptr);
        }

        for (int s = 0; s < S; ++s) {
            const DraftReq& q = reqs[off + s];
            const int n_draft = std::min(D1, q.max_drafts);
            if (n_draft <= 0) continue;
            const int st_idx = q.store;
            int32_t* const out_ids_dev = d_out_ids_ + (size_t) st_idx * (size_t) D1;
            float* const out_probs_dev = d_out_probs_ + (size_t) st_idx * (size_t) D1;
            int32_t* const h_ids_out = h_out_ids_ + (size_t) st_idx * (size_t) D1;
            float* const h_probs_out = h_out_probs_ + (size_t) st_idx * (size_t) D1;
            basalt::kernels::CandidateDraw draw;
            if (q.temp > 0.0f) {
                draw.temperature = q.temp;
                draw.seed = q.seed;
                draw.pos0 = q.pos + 1;
                draw.q_ids = d_q_ids_ + (size_t) st_idx * (size_t) D1 * (size_t) selector_top_k_;
                draw.q_p = d_q_p_ + (size_t) st_idx * (size_t) D1 * (size_t) selector_top_k_;
            }
            basalt::kernels::candidate_path(d_lp_ + (size_t) s * D1 * basalt::kernels::kLogprobStride,
                                            basalt::kernels::kLogprobStride, selector_top_k_,
                                            d_sel_h_ + (size_t) s * D1 * selector_rank_, d_pred_, d_succ_,
                                            selector_rank_, d_tok_ + s * B, n_draft, out_ids_dev, out_probs_dev, draw,
                                            stream, d_pairs_);
            cudaMemcpyAsync(h_ids_out, out_ids_dev, (size_t) n_draft * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(h_probs_out, out_probs_dev, (size_t) n_draft * sizeof(float), cudaMemcpyDeviceToHost, stream);
        }

        const cudaError_t se = cudaStreamSynchronize(stream);
        if (se != cudaSuccess) {
            err = std::string("dflash2 draft_batch sync: ") + cudaGetErrorString(se);
            return false;
        }
        for (int s = 0; s < S; ++s) {
            const DraftReq& q = reqs[off + s];
            const int n_draft = std::min(D1, q.max_drafts);
            if (n_draft <= 0) continue;
            const int st_idx = q.store;
            if (q.out_ids)
                std::memcpy(q.out_ids, h_out_ids_ + (size_t) st_idx * (size_t) D1, (size_t) n_draft * sizeof(int32_t));
            if (q.out_probs)
                std::memcpy(q.out_probs, h_out_probs_ + (size_t) st_idx * (size_t) D1, (size_t) n_draft * sizeof(float));
        }
    }
    return true;
}

}  // namespace basalt::core
