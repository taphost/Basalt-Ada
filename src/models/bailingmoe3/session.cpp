// src/models/bailingmoe3/session.cpp - bailingmoe3 (Ling-3.2-Air) inference session:
//   - 42 trunk layers: 35 KDA (causal conv1d + lower-bounded delta-rule recurrence) + 7 Gated MLA (absorbed KV)
//   - 2 leading dense SwiGLU layers + 40 MoE layers (512 experts, group-limited sigmoid top-8, clamped SwiGLU, 1 shared)
//   - Decode (<= 8 rows) via native_mmvq + ExpertTier (VRAM LRU + pinned RAM + CPU pool)
//   - Prefill via prefill::mmq (dense + batched MoE up to 1024 rows) and sm_89 Tensor-Core MLA
#include "models/bailingmoe3/session.hpp"
#include "models/bailingmoe3/prefill_moe.hpp"
#include "models/bailingmoe3/zha_mla_state.hpp"

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "basalt/models/bailingmoe3/kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <set>
#include <utility>
#include <vector>

namespace basalt::models::bailingmoe3 {
namespace {

constexpr int kMaxDecodeWindow = 8;
constexpr int kAttRows = 128;
constexpr int kPrefillChunk = 4096;
constexpr size_t kCublasWorkspace = 4ull << 20;

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("bailingmoe3: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

template <typename T>
bool dalloc(T*& p, size_t count, const char* what, std::string& err) {
    p = nullptr;
    if (count == 0) return true;
    return ck(cudaMalloc(&p, count * sizeof(T)), what, err);
}

template <typename T>
void dfree(T*& p) {
    if (p) { cudaFree(p); p = nullptr; }
}

struct KdaLayerState {
    float* conv_q = nullptr;
    float* conv_k = nullptr;
    float* conv_v = nullptr;
    float* state = nullptr;
    size_t conv_bytes = 0;
    size_t state_bytes = 0;
};

struct MlaLayerState {
    void* kv_cache = nullptr;
    size_t kv_bytes = 0;
};

struct MtpGpuCache {
    uint8_t* dev_pool = nullptr;
    int capacity = 0;
    size_t blob_bytes = 0;
    std::vector<int32_t> slot_of;
    std::vector<int32_t> owner;
    std::vector<uint64_t> last_use;
    std::vector<uint32_t> miss_cnt;
    uint64_t tick = 0;

    void init(int cap, int n_exp, size_t blob) {
        capacity = cap;
        blob_bytes = blob;
        slot_of.assign((size_t) n_exp, -1);
        owner.assign((size_t) cap, -1);
        last_use.assign((size_t) cap, 0);
        miss_cnt.assign((size_t) n_exp, 0);
        tick = 0;
    }

    int lookup_slot(int e) {
        if (capacity <= 0) return -1;
        const int sl = slot_of[(size_t) e];
        if (sl < 0) return -1;
        last_use[(size_t) sl] = ++tick;
        return sl;
    }

    int alloc_victim(int e, const int* avoid_slots = nullptr, int n_avoid = 0) {
        if (capacity <= 0) return -1;
        if (slot_of[(size_t) e] >= 0) return slot_of[(size_t) e];
        int victim = -1;
        uint64_t best_t = UINT64_MAX;
        for (int i = 0; i < capacity; ++i) {
            bool skip = false;
            for (int a = 0; a < n_avoid; ++a) {
                if (avoid_slots[a] == i) { skip = true; break; }
            }
            if (skip) continue;
            if (owner[(size_t) i] < 0) { victim = i; break; }
            if (last_use[(size_t) i] < best_t) { best_t = last_use[(size_t) i]; victim = i; }
        }
        if (victim < 0) return -1;
        if (owner[(size_t) victim] >= 0) slot_of[(size_t) owner[(size_t) victim]] = -1;
        owner[(size_t) victim] = e;
        slot_of[(size_t) e] = victim;
        last_use[(size_t) victim] = ++tick;
        return victim;
    }
};

struct ActBufs {
    float* x = nullptr;
    float* norm = nullptr;
    float* res = nullptr;
    float* shared = nullptr;
    float* q = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* q2 = nullptr;
    float* k2 = nullptr;
    float* v2 = nullptr;
    float* f = nullptr;
    float* g = nullptr;
    float* kda_out = nullptr;
    float* beta_raw = nullptr;
    float* beta = nullptr;

    float* mla_q_all = nullptr;
    float* mla_kv_all = nullptr;
    float* mla_q_nope = nullptr;
    float* mla_q_nope_abs = nullptr;
    float* mla_q_pe = nullptr;
    float* mla_q_full = nullptr;
    float* mla_ctx = nullptr;
    float* mla_v_head = nullptr;
    float* mla_gate = nullptr;

    float* ff_gate = nullptr;
    float* ff_up = nullptr;
    float* ff_act = nullptr;
    float* router_logits = nullptr;
    int32_t* ids = nullptr;
    float* weights = nullptr;
    uint16_t* x16 = nullptr;

    void* mmq_xq = nullptr;
    int32_t* heads_ids = nullptr;
    int32_t* heads_bounds = nullptr;
    void* mmq_dense_xq = nullptr;
    int32_t* mmq_dense_ids = nullptr;
    int32_t* mmq_dense_bounds = nullptr;

    static uint64_t bytes(const Geometry& g, int chunk_rows, int att_rows, size_t max_in, bool with_mmq) {
        const int H = g.n_embd;
        const int NH = g.n_heads;
        const int DI = NH * g.kda_head_dim;
        const int QK_HEAD = g.qk_head_dim;
        const int KV_FULL = g.kv_lora_rank + g.qk_rope_dim;
        const int FF_MAX = std::max({g.n_ff, g.n_ff_exp, g.n_ff_shexp});

        const size_t x_sz = (size_t) chunk_rows * (size_t) H;
        const size_t di_sz = (size_t) att_rows * (size_t) DI;
        const size_t ff_sz = (size_t) att_rows * (size_t) FF_MAX;
        const size_t max_x16 = std::max({
            (size_t) att_rows * max_in,
            (size_t) chunk_rows * (size_t) H,
            (size_t) NH * (size_t) att_rows * (size_t) std::max(g.qk_nope_dim, g.kv_lora_rank)});

        uint64_t b = 0;
        b += 3ull * x_sz * sizeof(float);
        b += (size_t) att_rows * (size_t) H * sizeof(float);
        b += 9ull * di_sz * sizeof(float);
        b += 2ull * (size_t) att_rows * (size_t) NH * sizeof(float);
        b += (size_t) att_rows * (size_t) NH * (size_t) QK_HEAD * sizeof(float);
        b += (size_t) att_rows * (size_t) KV_FULL * sizeof(float);
        b += (size_t) NH * (size_t) att_rows * (size_t) g.qk_nope_dim * sizeof(float);
        b += (size_t) NH * (size_t) att_rows * (size_t) g.kv_lora_rank * sizeof(float);
        b += (size_t) att_rows * (size_t) NH * (size_t) g.qk_rope_dim * sizeof(float);
        b += (size_t) att_rows * (size_t) NH * (size_t) KV_FULL * sizeof(float);
        b += (size_t) NH * (size_t) att_rows * (size_t) g.kv_lora_rank * sizeof(float);
        b += (size_t) NH * (size_t) att_rows * (size_t) g.v_head_dim * sizeof(float);
        b += (size_t) att_rows * (size_t) NH * sizeof(float);
        b += 3ull * ff_sz * sizeof(float);
        b += (size_t) chunk_rows * (size_t) g.n_expert * sizeof(float);
        b += (size_t) chunk_rows * (size_t) g.n_used * (sizeof(int32_t) + sizeof(float));
        b += max_x16 * sizeof(uint16_t);
        if (with_mmq && basalt::prefill::mmq::built()) {
            const int max_head_rows = NH * att_rows;
            const int max_dense_rows = std::max(chunk_rows, att_rows);
            b += basalt::prefill::mmq::q8_bytes(max_head_rows, g.kv_lora_rank);
            b += (size_t) max_head_rows * sizeof(int32_t) + (size_t) (NH + 1) * sizeof(int32_t);
            b += std::max(basalt::prefill::mmq::q8_bytes(att_rows, (int64_t) max_in),
                          basalt::prefill::mmq::q8_bytes(chunk_rows, (int64_t) H));
            b += (size_t) max_dense_rows * sizeof(int32_t) + 2ull * sizeof(int32_t);
        }
        return b;
    }

    bool init(const Geometry& geo, int chunk_rows, int att_rows, size_t max_in, bool with_mmq, cudaStream_t stream,
              std::string& err) {
        release();
        const int H = geo.n_embd;
        const int NH = geo.n_heads;
        const int DI = NH * geo.kda_head_dim;
        const int QK_HEAD = geo.qk_head_dim;
        const int KV_FULL = geo.kv_lora_rank + geo.qk_rope_dim;
        const int FF_MAX = std::max({geo.n_ff, geo.n_ff_exp, geo.n_ff_shexp});

        const size_t x_sz = (size_t) chunk_rows * (size_t) H;
        const size_t di_sz = (size_t) att_rows * (size_t) DI;
        const size_t ff_sz = (size_t) att_rows * (size_t) FF_MAX;
        const size_t max_x16 = std::max({
            (size_t) att_rows * max_in,
            (size_t) chunk_rows * (size_t) H,
            (size_t) NH * (size_t) att_rows * (size_t) std::max(geo.qk_nope_dim, geo.kv_lora_rank)});

        if (!dalloc(x, x_sz, "act x", err) ||
            !dalloc(norm, x_sz, "act norm", err) ||
            !dalloc(res, (size_t) att_rows * (size_t) H, "act res", err) ||
            !dalloc(shared, x_sz, "act shared", err) ||
            !dalloc(q, di_sz, "act q", err) ||
            !dalloc(k, di_sz, "act k", err) ||
            !dalloc(v, di_sz, "act v", err) ||
            !dalloc(q2, di_sz, "act q2", err) ||
            !dalloc(k2, di_sz, "act k2", err) ||
            !dalloc(v2, di_sz, "act v2", err) ||
            !dalloc(f, di_sz, "act f", err) ||
            !dalloc(g, di_sz, "act g", err) ||
            !dalloc(kda_out, di_sz, "act kda_out", err) ||
            !dalloc(beta_raw, (size_t) att_rows * (size_t) NH, "act beta_raw", err) ||
            !dalloc(beta, (size_t) att_rows * (size_t) NH, "act beta", err) ||
            !dalloc(mla_q_all, (size_t) att_rows * (size_t) NH * (size_t) QK_HEAD, "act mla_q_all", err) ||
            !dalloc(mla_kv_all, (size_t) att_rows * (size_t) KV_FULL, "act mla_kv_all", err) ||
            !dalloc(mla_q_nope, (size_t) NH * (size_t) att_rows * (size_t) geo.qk_nope_dim, "act mla_q_nope", err) ||
            !dalloc(mla_q_nope_abs, (size_t) NH * (size_t) att_rows * (size_t) geo.kv_lora_rank, "act mla_q_nope_abs", err) ||
            !dalloc(mla_q_pe, (size_t) att_rows * (size_t) NH * (size_t) geo.qk_rope_dim, "act mla_q_pe", err) ||
            !dalloc(mla_q_full, (size_t) att_rows * (size_t) NH * (size_t) KV_FULL, "act mla_q_full", err) ||
            !dalloc(mla_ctx, (size_t) NH * (size_t) att_rows * (size_t) geo.kv_lora_rank, "act mla_ctx", err) ||
            !dalloc(mla_v_head, (size_t) NH * (size_t) att_rows * (size_t) geo.v_head_dim, "act mla_v_head", err) ||
            !dalloc(mla_gate, (size_t) att_rows * (size_t) NH, "act mla_gate", err) ||
            !dalloc(ff_gate, ff_sz, "act ff_gate", err) ||
            !dalloc(ff_up, ff_sz, "act ff_up", err) ||
            !dalloc(ff_act, ff_sz, "act ff_act", err) ||
            !dalloc(router_logits, (size_t) chunk_rows * (size_t) geo.n_expert, "act router_logits", err) ||
            !dalloc(ids, (size_t) chunk_rows * (size_t) geo.n_used, "act ids", err) ||
            !dalloc(weights, (size_t) chunk_rows * (size_t) geo.n_used, "act weights", err) ||
            !dalloc(x16, max_x16, "act x16", err)) {
            release();
            return false;
        }
        if (with_mmq && basalt::prefill::mmq::built()) {
            namespace mmq = basalt::prefill::mmq;
            const int max_head_rows = NH * att_rows;
            const int max_dense_rows = std::max(chunk_rows, att_rows);
            if (!ck(cudaMalloc(&mmq_xq, mmq::q8_bytes(max_head_rows, geo.kv_lora_rank)), "act mmq_xq", err) ||
                !dalloc(heads_ids, max_head_rows, "act heads_ids", err) ||
                !dalloc(heads_bounds, NH + 1, "act heads_bounds", err) ||
                !ck(cudaMalloc(&mmq_dense_xq,
                               std::max(mmq::q8_bytes(att_rows, (int64_t) max_in),
                                        mmq::q8_bytes(chunk_rows, (int64_t) H))),
                    "act mmq_dense_xq", err) ||
                !dalloc(mmq_dense_ids, max_dense_rows, "act mmq_dense_ids", err) ||
                !dalloc(mmq_dense_bounds, 2, "act mmq_dense_bounds", err)) {
                release();
                return false;
            }
            mmq::iota(mmq_dense_ids, max_dense_rows, stream);
        }
        return true;
    }

    void release() {
        dfree(x);
        dfree(norm);
        dfree(res);
        dfree(shared);
        dfree(q);
        dfree(k);
        dfree(v);
        dfree(q2);
        dfree(k2);
        dfree(v2);
        dfree(f);
        dfree(g);
        dfree(kda_out);
        dfree(beta_raw);
        dfree(beta);
        dfree(mla_q_all);
        dfree(mla_kv_all);
        dfree(mla_q_nope);
        dfree(mla_q_nope_abs);
        dfree(mla_q_pe);
        dfree(mla_q_full);
        dfree(mla_ctx);
        dfree(mla_v_head);
        dfree(mla_gate);
        dfree(ff_gate);
        dfree(ff_up);
        dfree(ff_act);
        dfree(router_logits);
        dfree(ids);
        dfree(weights);
        dfree(x16);
        dfree(mmq_xq);
        dfree(heads_ids);
        dfree(heads_bounds);
        dfree(mmq_dense_xq);
        dfree(mmq_dense_ids);
        dfree(mmq_dense_bounds);
    }
};

class BailingMoe3Session final : public model::ModelSession {
public:
    explicit BailingMoe3Session(BailingMoe3Model& m) : m_(m), g_(m.geo()) {}
    ~BailingMoe3Session() override { release(); }

    bool init(std::string& err) {
        cudaSetDevice(m_.device());
        if (!ck(cudaStreamCreate(&stream_), "stream", err)) return false;
        if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
            err = "bailingmoe3: cublasCreate failed";
            return false;
        }
        cublasSetStream(cublas_, stream_);
        if (!ck(cudaMalloc(&cublas_ws_, kCublasWorkspace), "cublas_ws", err)) return false;
        cublasSetWorkspace(cublas_, cublas_ws_, kCublasWorkspace);

        const int H = g_.n_embd;
        const int DI = g_.n_heads * g_.kda_head_dim;
        const int NH = g_.n_heads;
        const int QK_HEAD = g_.qk_head_dim;
        const int KV_FULL = g_.kv_lora_rank + g_.qk_rope_dim;
        const int FF_MAX = std::max({g_.n_ff, g_.n_ff_exp, g_.n_ff_shexp});
        const int64_t ctx = m_.context();
        const bool fp8 = m_.cache_fp8();

        kda_.resize((size_t) g_.n_layers);
        kda_layer_idx_.assign((size_t) g_.n_layers, -1);
        n_kda_ = 0;
        mla_.resize((size_t) g_.n_layers);
        kv_bytes_ = 0;
        for (int l = 0; l < g_.n_layers; ++l) {
            if (g_.is_kda(l)) {
                kda_layer_idx_[(size_t) l] = n_kda_++;
                auto& s = kda_[(size_t) l];
                s.conv_bytes = (size_t) std::max(1, g_.kda_conv - 1) * (size_t) DI * sizeof(float);
                s.state_bytes = (size_t) NH * (size_t) g_.kda_head_dim * (size_t) g_.kda_head_dim * sizeof(float);
                if (!ck(cudaMalloc(&s.conv_q, s.conv_bytes), "kda conv_q", err) ||
                    !ck(cudaMalloc(&s.conv_k, s.conv_bytes), "kda conv_k", err) ||
                    !ck(cudaMalloc(&s.conv_v, s.conv_bytes), "kda conv_v", err) ||
                    !ck(cudaMalloc(&s.state, s.state_bytes), "kda state", err))
                    return false;
                cudaMemsetAsync(s.conv_q, 0, s.conv_bytes, stream_);
                cudaMemsetAsync(s.conv_k, 0, s.conv_bytes, stream_);
                cudaMemsetAsync(s.conv_v, 0, s.conv_bytes, stream_);
                cudaMemsetAsync(s.state, 0, s.state_bytes, stream_);
                kv_bytes_ += (int64_t) (3 * s.conv_bytes + s.state_bytes);
            } else if (!m_.zha_config().enabled) {
                auto& s = mla_[(size_t) l];
                s.kv_bytes = (size_t) ctx * (size_t) KV_FULL * (fp8 ? 1 : 2);
                if (!ck(cudaMalloc(&s.kv_cache, s.kv_bytes), "mla kv_cache", err)) return false;
                cudaMemsetAsync(s.kv_cache, 0, s.kv_bytes, stream_);
                kv_bytes_ += (int64_t) s.kv_bytes;
            }
        }
        if (m_.zha_config().enabled) {
            auto demote = [this](uint64_t need, uint64_t& freed) -> bool {
                freed = 0;
                if (auto* t = m_.shared_tier().tier.get(); t && t->partial_lend()) {
                    if (t->lend(need)) {
                        freed = need;
                        return true;
                    }
                }
                return false;
            };
            if (!zha_.init(m_.zha_config(), g_, ctx, demote, err, 256ull << 20)) return false;
            kv_bytes_ += (int64_t) zha_.device_bytes();
        }

        const size_t max_in = (size_t) std::max({H, DI, FF_MAX, NH * g_.v_head_dim});
        max_in_ = max_in;
        namespace mmq = basalt::prefill::mmq;

        // Pre-load MMQ kernels and size d_w16_ only for tensors that actually fall back to dequant+cuBLAS.
        size_t max_w16 = (size_t) NH * (size_t) g_.kv_lora_rank * (size_t) std::max(g_.qk_nope_dim, g_.v_head_dim);
        for (const auto& [tname, tr] : m_.pack().tensors) {
            if (tname == "token_embd.weight" || tname == "output.weight") continue;
            if (tr.type == 0 || tr.type == 1 || tr.shape.size() < 2) continue;
            if (tr.shape.size() == 3) {
                const int64_t n_in = (int64_t) tr.shape[0];
                const int64_t n_out = (int64_t) tr.shape[1];
                if (mmq::built() && (n_in % 256) == 0 && mmq::fits(tr.type, n_out) &&
                    mmq::read_past_bytes(tr.type, n_in) == 0) {
                    if (mmq_loaded_.insert({tr.type, (int) n_out}).second) mmq::load(tr.type, n_out);
                }
                continue;
            }
            const int64_t n_in = (int64_t) tr.shape[0];
            const int64_t n_out = (int64_t) tr.shape[1];
            const bool mmq_ok = mmq::built() && (n_in % 256) == 0 && mmq::fits(tr.type, n_out) &&
                                mmq::read_past_bytes(tr.type, n_in) == 0;
            if (mmq_ok) {
                if (mmq_loaded_.insert({tr.type, (int) n_out}).second) mmq::load(tr.type, n_out);
            } else {
                max_w16 = std::max(max_w16, (size_t) n_in * (size_t) n_out);
            }
        }

        if (!dec_bufs_.init(g_, kMaxDecodeWindow, kMaxDecodeWindow, max_in_, false, stream_, err) ||
            !dalloc(d_routed_, (size_t) kMaxDecodeWindow * (size_t) g_.n_used * (size_t) H, "d_routed", err) ||
            !dalloc(d_logits_, (size_t) kMaxDecodeWindow * (size_t) g_.n_vocab, "d_logits", err) ||
            !dalloc(d_w16_, max_w16, "d_w16", err) ||
            !dalloc(d_picks_, kMaxDecodeWindow, "d_picks", err) ||
            !dalloc(d_bias_, g_.n_vocab, "d_bias", err))
            return false;
        bind_bufs(dec_bufs_);

        const size_t q8_bytes = kernels::native_q8_1_bytes((int) max_in, kMaxDecodeWindow);
        if (!ck(cudaMalloc(&d_xq_, q8_bytes), "d_xq", err)) return false;

        const size_t mla_sc = mla_attend_scratch_bytes(kMaxDecodeWindow, NH, g_.kv_lora_rank);
        if (!ck(cudaMalloc(&d_mla_scratch_, mla_sc), "d_mla_scratch", err)) return false;
        mla_attend_init_scratch(d_mla_scratch_, kMaxDecodeWindow, NH, stream_);

        if (!prefill_moe_.init_host(m_, kPrefillChunk, err)) return false;
        prompt_bytes_ = ActBufs::bytes(g_, kPrefillChunk, kAttRows, max_in_, true) +
                        prefill_moe_.device_bytes() + zha_.prompt_wk_bytes();
        growth_bytes_ = zha_.max_sum_growth_bytes();

        if (m_.spec() >= 2) {
            const int W = m_.spec();
            const size_t rec_elems = (size_t) n_kda_ * (size_t) W * (size_t) DI;
            const size_t beta_elems = (size_t) n_kda_ * (size_t) W * (size_t) NH;
            if (!dalloc(rec_q_raw_, rec_elems, "rec_q_raw", err) ||
                !dalloc(rec_k_raw_, rec_elems, "rec_k_raw", err) ||
                !dalloc(rec_v_raw_, rec_elems, "rec_v_raw", err) ||
                !dalloc(rec_k2_, rec_elems, "rec_k2", err) ||
                !dalloc(rec_v2_, rec_elems, "rec_v2", err) ||
                !dalloc(rec_gate_, rec_elems, "rec_gate", err) ||
                !dalloc(rec_beta_, beta_elems, "rec_beta", err) ||
                !dalloc(d_mtp_hid_, (size_t) W * (size_t) H, "d_mtp_hid", err) ||
                !dalloc(d_mtp_tail_, (size_t) H, "d_mtp_tail", err))
                return false;
        }
        if (m_.has_mtp()) {
            const size_t mtp_kv_b = (size_t) ctx * (size_t) KV_FULL;
            if (!ck(cudaMalloc(&d_mtp_kv_, mtp_kv_b), "d_mtp_kv", err)) return false;
            cudaMemsetAsync(d_mtp_kv_, 0, mtp_kv_b, stream_);
            kv_bytes_ += (int64_t) mtp_kv_b;

            if (!dalloc(d_mtp_x_, (size_t) kMaxDecodeWindow * (size_t) H, "d_mtp_x", err) ||
                !dalloc(d_mtp_norm_, (size_t) kMaxDecodeWindow * (size_t) H, "d_mtp_norm", err) ||
                !dalloc(d_mtp_res_, (size_t) kMaxDecodeWindow * (size_t) H, "d_mtp_res", err) ||
                !dalloc(d_mtp_emb_, (size_t) kMaxDecodeWindow * (size_t) H, "d_mtp_emb", err) ||
                !dalloc(d_mtp_cat_, (size_t) kMaxDecodeWindow * 2 * (size_t) H, "d_mtp_cat", err) ||
                !dalloc(d_mtp_pick_id_, 1, "d_mtp_pick_id", err) ||
                !dalloc(d_mtp_pick_prob_, 1, "d_mtp_pick_prob", err))
                return false;

            const size_t mtp_xq2_b = kernels::native_q8_1_bytes(g_.n_ff_exp, 1);
            if (!ck(cudaMalloc(&d_mtp_xq2_, mtp_xq2_b), "d_mtp_xq2", err)) return false;

            const int cap = m_.draft_experts();
            const size_t blob = (size_t) m_.pack().mtp.experts.blob_bytes;
            mtp_cache_.init(cap, g_.n_expert, blob);
            if (!ck(cudaMalloc(&mtp_cache_.dev_pool, (size_t) (cap + g_.n_used) * blob), "mtp_cache", err))
                return false;
            if (cudaHostAlloc((void**) &h_mtp_bounce_, (size_t) g_.n_used * blob, cudaHostAllocWriteCombined) !=
                cudaSuccess) {
                err = "bailingmoe3: cannot allocate pinned MTP bounce buffer";
                return false;
            }
            h_mtp_ids_.resize((size_t) g_.n_used);
        }

        const int dec_entries = kMaxDecodeWindow * g_.n_used;
        const size_t exp_scratch = kernels::native_expert_scratch_bytes(dec_entries, g_.n_ff_exp);
        if (!ck(cudaMalloc(&d_exp_scratch_, exp_scratch), "d_exp_scratch", err) ||
            !dalloc(d_grp_ptr_, dec_entries, "d_grp_ptr", err) ||
            !dalloc(d_grp_start_, dec_entries + 1, "d_grp_start", err) ||
            !dalloc(d_n_groups_, 1, "d_n_groups", err) ||
            !dalloc(d_ent_dst_, dec_entries, "d_ent_dst", err) ||
            !dalloc(d_ent_tok_, dec_entries, "d_ent_tok", err))
            return false;

        const size_t lp_scratch = kernels::row_logprobs_scratch_floats(kMaxDecodeWindow, g_.n_vocab);
        if (!dalloc(d_lp_scratch_, lp_scratch, "d_lp_scratch", err) ||
            !dalloc(d_lp_out_, (size_t) kMaxDecodeWindow * kernels::kLogprobStride, "d_lp_out", err))
            return false;

        h_emb_.resize((size_t) kPrefillChunk * (size_t) H);
        h_ids_.resize((size_t) kMaxDecodeWindow * (size_t) g_.n_used);
        h_grp_ptr_.resize((size_t) dec_entries);
        h_grp_start_.resize((size_t) dec_entries + 1);
        h_ent_dst_.resize((size_t) dec_entries);
        h_ent_tok_.resize((size_t) dec_entries);

        return ck(cudaStreamSynchronize(stream_), "init sync", err);
    }

    int max_window() const override { return m_.spec(); }
    int64_t kv_bytes() const override { return kv_bytes_; }
    uint64_t prompt_bytes() const { return prompt_bytes_; }
    uint64_t growth_bytes() const { return growth_bytes_; }

    size_t running_bytes() const override {
        size_t tot = sizeof(int64_t);
        for (int l = 0; l < g_.n_layers; ++l) {
            if (!g_.is_kda(l)) continue;
            const auto& s = kda_[(size_t) l];
            tot += 3 * s.conv_bytes + s.state_bytes;
        }
        return tot;
    }

    model::Result running_state(int64_t pos, bool save, core::RunningState& rs) override {
        if (save) {
            std::string err;
            if (!settle(pos, err)) return {model::Status::Error, err};
        }
        rs.stream = stream_;
        rs.regions.clear();
        rs.head.resize(sizeof(int64_t));
        std::memcpy(rs.head.data(), &rope_delta_, sizeof(int64_t));
        for (int l = 0; l < g_.n_layers; ++l) {
            if (!g_.is_kda(l)) continue;
            const auto& s = kda_[(size_t) l];
            rs.regions.push_back({s.conv_q, s.conv_bytes});
            rs.regions.push_back({s.conv_k, s.conv_bytes});
            rs.regions.push_back({s.conv_v, s.conv_bytes});
            rs.regions.push_back({s.state, s.state_bytes});
        }
        return {};
    }

    model::Result running_restored(int64_t, const uint8_t* head) override {
        if (head) std::memcpy(&rope_delta_, head, sizeof(int64_t));
        pend_T_ = 0;
        pend_pos_ = 0;
        pend_toks_.clear();
        mtp_tail_pos_ = -1;
        mtp_kv_committed_ = -1;
        return {};
    }

    model::Result set_logit_bias(const float* bias) override {
        bias_on_ = (bias != nullptr);
        if (bias_on_) {
            std::string err;
            if (!ck(cudaMemcpyAsync(d_bias_, bias, (size_t) g_.n_vocab * sizeof(float), cudaMemcpyDeviceToDevice, stream_),
                    "set_logit_bias", err))
                return {model::Status::Error, err};
        }
        return {};
    }

    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override {
        if (row < 0 || row >= last_window_n_) return {model::Status::Error, "bailingmoe3: resample_row out of range"};
        std::string err;
        kernels::SamplerParams sp = sampling_;
        if (allow_mask) {
            const size_t bytes = (((size_t) g_.n_vocab + 31u) / 32u) * sizeof(uint32_t);
            if (!d_mask_ && !dalloc(d_mask_, (((size_t) g_.n_vocab + 31u) / 32u), "d_mask", err))
                return {model::Status::Error, err};
            if (!ck(cudaMemcpyAsync(d_mask_, allow_mask, bytes, cudaMemcpyHostToDevice, stream_),
                    "resample_mask h2d", err))
                return {model::Status::Error, err};
        }
        if (bias) {
            if (!d_resample_bias_ && !dalloc(d_resample_bias_, (size_t) g_.n_vocab, "d_resample_bias", err))
                return {model::Status::Error, err};
            if (!ck(cudaMemcpyAsync(d_resample_bias_, bias, (size_t) g_.n_vocab * sizeof(float),
                                    cudaMemcpyHostToDevice, stream_),
                    "resample_bias h2d", err))
                return {model::Status::Error, err};
        }
        sp.logit_bias = bias ? d_resample_bias_ : (bias_on_ ? d_bias_ : nullptr);
        sp.allow_mask = allow_mask ? d_mask_ : nullptr;
        sp.counter = sampling_.counter + (uint64_t) row;
        sp.n_drawn = 0;
        const int* hist_row = (history_len_ > 0 && d_hist_) ? (d_hist_ + (size_t) row * (size_t) history_len_) : nullptr;
        kernels::sample_tokens(d_logits_ + (size_t) row * (size_t) g_.n_vocab, 1, g_.n_vocab, hist_row, history_len_,
                               sp, d_picks_, stream_);
        if (!ck(cudaMemcpyAsync(&token, d_picks_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "resample copy", err) ||
            !ck(cudaStreamSynchronize(stream_), "resample sync", err))
            return {model::Status::Error, err};
        return {};
    }

    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
        if (row0 < 0 || n <= 0 || row0 + n > last_window_n_)
            return {model::Status::Error, "bailingmoe3: row_logprobs out of range"};
        std::string err;
        if (!ck(cudaMemcpyAsync(d_picks_, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, stream_),
                "logprobs picks", err))
            return {model::Status::Error, err};
        kernels::row_logprobs(d_logits_ + (size_t) row0 * (size_t) g_.n_vocab, n, g_.n_vocab, d_picks_, top, d_lp_out_,
                              d_lp_scratch_, stream_);
        if (!ck(cudaMemcpyAsync(out, d_lp_out_, (size_t) n * kernels::kLogprobStride * sizeof(float),
                                cudaMemcpyDeviceToHost, stream_),
                "logprobs out", err) ||
            !ck(cudaStreamSynchronize(stream_), "logprobs sync", err))
            return {model::Status::Error, err};
        return {};
    }

    model::Result copy_logits(int row, float* out) override {
        if (row < 0 || row >= last_window_n_) return {model::Status::Error, "bailingmoe3: copy_logits out of range"};
        std::string err;
        if (!ck(cudaMemcpyAsync(out, d_logits_ + (size_t) row * (size_t) g_.n_vocab,
                                (size_t) g_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, stream_),
                "copy_logits", err) ||
            !ck(cudaStreamSynchronize(stream_), "copy_logits sync", err))
            return {model::Status::Error, err};
        return {};
    }

    ExpertCounts expert_counts() const override {
        if (auto* t = m_.shared_tier().tier.get())
            return {t->hits(), t->lookups(), t->offloaded(), t->file_lookups()};
        return {};
    }

    std::vector<CardExperts> experts_by_card() const override {
        std::vector<CardExperts> out;
        if (auto* t = m_.shared_tier().tier.get()) {
            for (const auto& c : t->slots_by_card()) out.push_back({c.device, c.slots, c.bytes});
        }
        return out;
    }

    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        if (auto* t = m_.shared_tier().tier.get()) {
            t->expert_map(total, homes, routed);
            return true;
        }
        return false;
    }

    model::Result decode_window(const model::DecodeRequest& r) override {
        if (r.n_tokens <= 0 || r.n_tokens > m_.spec())
            return {model::Status::Error, "bailingmoe3: decode_window n_tokens out of range"};
        if (r.pos < 0 || r.pos + r.n_tokens > m_.context())
            return {model::Status::Refused, "bailingmoe3: context limit reached"};
        std::string err;
        if (r.pos == 0 && !reset_state(err)) return {model::Status::Error, err};
        if (!settle(r.pos, err)) return {model::Status::Error, err};
        release_prompt(/*regrow=*/true);

        const bool kda_verify = (r.n_tokens > 1);
        if (!forward_rows(r.tokens, r.pos, r.n_tokens, /*want_logits=*/true, err, kda_verify))
            return {model::Status::Error, err};

        if (m_.spec() >= 2) {
            if (kda_verify) {
                pend_pos_ = r.pos;
                pend_T_ = r.n_tokens;
                pend_toks_.assign(r.tokens, r.tokens + r.n_tokens);
            } else if (m_.has_mtp()) {
                if (mtp_tail_pos_ == r.pos - 1) {
                    if (!mtp_step(1, d_mtp_tail_, r.tokens, r.pos - 1, /*full=*/false, nullptr, nullptr, nullptr, err))
                        return {model::Status::Error, err};
                    mtp_kv_committed_ = r.pos - 1;
                }
                if (!ck(cudaMemcpyAsync(d_mtp_tail_, d_mtp_hid_, (size_t) g_.n_embd * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream_),
                        "mtp_tail", err))
                    return {model::Status::Error, err};
                mtp_tail_pos_ = r.pos;
            }
        }

        last_window_n_ = r.n_tokens;
        sampling_ = r.sampling ? *r.sampling : kernels::SamplerParams{};
        if (!r.sampling) sampling_.greedy = true;
        sampling_.logit_bias = bias_on_ ? d_bias_ : nullptr;

        history_len_ = (r.history && r.history_len > 0) ? r.history_len : 0;
        if (history_len_ > 0) {
            const size_t elems = (size_t) r.n_tokens * (size_t) history_len_;
            if (!ensure_hist(elems, err)) return {model::Status::Error, err};
            if (!ck(cudaMemcpyAsync(d_hist_, r.history, elems * sizeof(int32_t), cudaMemcpyHostToDevice, stream_),
                    "history copy", err))
                return {model::Status::Error, err};
        }
        kernels::sample_tokens(d_logits_, r.n_tokens, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_,
                               sampling_, d_picks_, stream_);
        std::vector<int32_t> picks((size_t) r.n_tokens);
        if (!ck(cudaMemcpyAsync(picks.data(), d_picks_, (size_t) r.n_tokens * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream_),
                "picks copy", err))
            return {model::Status::Error, err};
        if (r.logits) {
            if (!ck(cudaMemcpyAsync(r.logits, d_logits_ + (size_t) (r.n_tokens - 1) * (size_t) g_.n_vocab,
                                    (size_t) g_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, stream_),
                    "logits copy", err))
                return {model::Status::Error, err};
        }
        if (!ck(cudaStreamSynchronize(stream_), "decode sync", err)) return {model::Status::Error, err};
        if (r.next_token) *r.next_token = picks.back();
        if (r.row_tokens) std::memcpy(r.row_tokens, picks.data(), (size_t) r.n_tokens * sizeof(int32_t));
        return {};
    }

    model::Result decode_kept(model::ModelSession* const* sessions, const int* kept, int n) override {
        std::string err;
        for (int i = 0; i < n; ++i) {
            auto* s = dynamic_cast<BailingMoe3Session*>(sessions[i]);
            if (s && s->pend_T_ > 0) {
                if (!s->settle(s->pend_pos_ + kept[i], err)) return {model::Status::Error, err};
            }
        }
        return {};
    }

    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override {
        if (!m_.has_mtp()) return {};
        std::string err;
        if (!settle(pos, err)) return {model::Status::Error, err};
        draft_anchor_ = anchor;
        draft_pos_ = pos;
        draft_req_ = std::clamp(n, 0, std::max(0, m_.spec() - 1));
        return {};
    }

    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n_out, const DraftNeed& need) override {
        n_out = 0;
        if (!m_.has_mtp() || draft_req_ <= 0 || max_n <= 0 || mtp_tail_pos_ != draft_pos_ - 1) return {};
        const int want = std::min(draft_req_, max_n);
        int32_t cur_tok = draft_anchor_;
        const float* cur_hid = d_mtp_tail_;
        std::string err;
        for (int j = 0; j < want; ++j) {
            int32_t pick_id = 0;
            float pick_prob = 0.0f;
            float* next_hid = d_mtp_hid_ + (size_t) (j % 2) * (size_t) g_.n_embd;
            if (!mtp_step(1, cur_hid, &cur_tok, draft_pos_ - 1 + j, /*full=*/true, next_hid, &pick_id, &pick_prob, err))
                return {model::Status::Error, err};
            if (j == 0) mtp_kv_committed_ = draft_pos_ - 1;
            ids[j] = pick_id;
            conf[j] = pick_prob;
            n_out = j + 1;
            cur_tok = pick_id;
            cur_hid = next_hid;
            if (need && !need(conf, j, max_n)) break;
        }
        return {};
    }

    model::Result prefill_chunk(const model::PrefillRequest& r) override {
        if (r.n_tokens <= 0) return {};
        if (r.pos < 0 || r.pos + r.n_tokens > m_.context())
            return {model::Status::Refused, "bailingmoe3: prefill exceeds context"};
        std::string err;
        if (r.pos == 0 && !reset_state(err)) return {model::Status::Error, err};
        if (!settle(r.pos, err)) return {model::Status::Error, err};
        if (r.n_tokens > kMaxDecodeWindow && !acquire_prompt(err)) return {model::Status::Error, err};
        if (auto& st = m_.shared_tier(); st.tier) {
            st.tier->settle();
            st.tier->forget_use();
        }

        int done = 0;
        while (done < r.n_tokens) {
            if (r.stop && r.stop()) break;
            const int take = std::min(kPrefillChunk, r.n_tokens - done);
            if (!forward_rows(r.tokens + done, r.pos + done, take, /*want_logits=*/false, err))
                return {model::Status::Error, err};
            if (m_.has_mtp()) {
                const DevTensor* out_norm = m_.tensor("output_norm.weight");
                if (!out_norm) {
                    err = "bailingmoe3: missing output_norm.weight";
                    return {model::Status::Error, err};
                }
                rms_norm_f32(d_x_, (const float*) out_norm->ptr, d_norm_, take, g_.n_embd, g_.rms_eps, stream_);
                if (mtp_tail_pos_ == r.pos + done - 1) {
                    if (!mtp_step(1, d_mtp_tail_, r.tokens + done, r.pos + done - 1, /*full=*/false, nullptr, nullptr,
                                  nullptr, err))
                        return {model::Status::Error, err};
                    mtp_kv_committed_ = r.pos + done - 1;
                }
                if (take >= 2) {
                    if (!mtp_prefill_attn_only(d_norm_, r.tokens + done + 1, r.pos + done, take - 1, err))
                        return {model::Status::Error, err};
                    mtp_kv_committed_ = r.pos + done + take - 2;
                }
                if (!ck(cudaMemcpyAsync(d_mtp_tail_, d_norm_ + (size_t) (take - 1) * (size_t) g_.n_embd,
                                        (size_t) g_.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, stream_),
                        "mtp_tail prefill", err))
                    return {model::Status::Error, err};
                mtp_tail_pos_ = r.pos + done + take - 1;
            }
            done += take;
            if (r.progress) r.progress(done);
        }
        return {};
    }

    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                               model::ImageGrid& grid) override {
        return m_.encode_image(data, bytes, rows, n_rows, grid, stream_, vis_shrunk_, vis_lent_);
    }

    void images_done() override { m_.release_vision(vis_shrunk_, vis_lent_); }

    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid) override {
        if (n_rows <= 0) return {};
        if (pos < 0 || pos + n_rows > m_.context())
            return {model::Status::Refused, "bailingmoe3: image prefill exceeds context"};
        if (grid.nx <= 0 || grid.ny <= 0 || (int64_t) grid.nx * grid.ny != n_rows)
            return {model::Status::Error, "bailingmoe3: image block requires valid grid"};
        std::string err;
        if (pos == 0 && !reset_state(err)) return {model::Status::Error, err};
        if (!settle(pos, err)) return {model::Status::Error, err};
        if (n_rows > kMaxDecodeWindow && !acquire_prompt(err)) return {model::Status::Error, err};
        if (auto& st = m_.shared_tier(); st.tier) {
            st.tier->settle();
            st.tier->forget_use();
        }
        if ((size_t) kPrefillChunk * 3 > pos_3d_cap_) {
            dfree(d_pos_3d_);
            if (!dalloc(d_pos_3d_, (size_t) kPrefillChunk * 3, "d_pos_3d", err)) return {model::Status::Error, err};
            pos_3d_cap_ = (size_t) kPrefillChunk * 3;
        }
        const int64_t p0 = pos + rope_delta_;
        std::vector<int32_t> h_pos3d((size_t) kPrefillChunk * 3);
        const int H = g_.n_embd;
        for (int at = 0; at < n_rows; at += kPrefillChunk) {
            const int take = std::min(kPrefillChunk, n_rows - at);
            for (int i = 0; i < take; ++i) {
                const int j = at + i;
                h_pos3d[(size_t) i * 3 + 0] = (int32_t) p0;
                h_pos3d[(size_t) i * 3 + 1] = (int32_t) (p0 + j / grid.nx);
                h_pos3d[(size_t) i * 3 + 2] = (int32_t) (p0 + j % grid.nx);
            }
            if (!ck(cudaMemcpyAsync(d_pos_3d_, h_pos3d.data(), (size_t) take * 3 * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream_),
                    "pos_3d h2d", err))
                return {model::Status::Error, err};
            if (!forward_rows(nullptr, pos + at, take, /*want_logits=*/false, err, /*kda_verify=*/false,
                              rows + (size_t) at * H, d_pos_3d_))
                return {model::Status::Error, err};
            if (m_.has_mtp()) {
                const DevTensor* out_norm = m_.tensor("output_norm.weight");
                if (!out_norm) return {model::Status::Error, "bailingmoe3: missing output_norm.weight"};
                rms_norm_f32(d_x_, (const float*) out_norm->ptr, d_norm_, take, H, g_.rms_eps, stream_);
                if (mtp_tail_pos_ == pos + at - 1) {
                    if (!ck(cudaMemcpyAsync(d_mtp_emb_, rows + (size_t) at * H, (size_t) H * sizeof(float),
                                            cudaMemcpyHostToDevice, stream_),
                            "mtp img emb0", err))
                        return {model::Status::Error, err};
                    if (!mtp_step(1, d_mtp_tail_, nullptr, pos + at - 1, /*full=*/false, nullptr, nullptr, nullptr, err,
                                  d_mtp_emb_, nullptr))
                        return {model::Status::Error, err};
                    mtp_kv_committed_ = pos + at - 1;
                }
                if (take >= 2) {
                    if (!mtp_prefill_attn_only(d_norm_, nullptr, pos + at, take - 1, err,
                                               rows + (size_t) (at + 1) * H, d_pos_3d_))
                        return {model::Status::Error, err};
                    mtp_kv_committed_ = pos + at + take - 2;
                }
                if (!ck(cudaMemcpyAsync(d_mtp_tail_, d_norm_ + (size_t) (take - 1) * H, (size_t) H * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream_),
                        "mtp_tail img", err))
                    return {model::Status::Error, err};
                mtp_tail_pos_ = pos + at + take - 1;
            }
        }
        rope_delta_ += (int64_t) std::max(grid.nx, grid.ny) - (int64_t) n_rows;
        return {};
    }

private:
    bool reset_state(std::string& err) {
        for (int l = 0; l < g_.n_layers; ++l) {
            if (!g_.is_kda(l)) continue;
            auto& s = kda_[(size_t) l];
            if (!ck(cudaMemsetAsync(s.conv_q, 0, s.conv_bytes, stream_), "reset conv_q", err) ||
                !ck(cudaMemsetAsync(s.conv_k, 0, s.conv_bytes, stream_), "reset conv_k", err) ||
                !ck(cudaMemsetAsync(s.conv_v, 0, s.conv_bytes, stream_), "reset conv_v", err) ||
                !ck(cudaMemsetAsync(s.state, 0, s.state_bytes, stream_), "reset state", err))
                return false;
        }
        if (zha_.enabled()) zha_.reset_state(stream_);
        if (prompt_acquired_) release_prompt(/*regrow=*/true);
        pend_T_ = 0;
        pend_pos_ = 0;
        pend_toks_.clear();
        mtp_tail_pos_ = -1;
        mtp_kv_committed_ = -1;
        rope_delta_ = 0;
        return true;
    }

    bool settle(int64_t pos, std::string& err) {
        if (pend_T_ <= 0) return true;
        const int n_keep = std::clamp((int) (pos - pend_pos_), 0, pend_T_);
        if (n_keep > 0) {
            const int NH = g_.n_heads;
            const int DI = NH * g_.kda_head_dim;
            const int W = m_.spec();
            for (int l = 0; l < g_.n_layers; ++l) {
                const int ki = kda_layer_idx_[(size_t) l];
                if (ki < 0) continue;
                auto& s = kda_[(size_t) l];
                const size_t off = (size_t) ki * (size_t) W * (size_t) DI;
                const size_t boff = (size_t) ki * (size_t) W * (size_t) NH;
                kda_commit_window_f32(s.conv_q, s.conv_k, s.conv_v, rec_q_raw_ + off, rec_k_raw_ + off,
                                      rec_v_raw_ + off, rec_k2_ + off, rec_v2_ + off, rec_gate_ + off,
                                      rec_beta_ + boff, s.state, n_keep, NH, g_.kda_head_dim, g_.kda_conv,
                                      g_.rms_eps, stream_);
            }
            if (m_.has_mtp()) {
                if (mtp_kv_committed_ < pend_pos_ - 1 && mtp_tail_pos_ == pend_pos_ - 1) {
                    if (!mtp_step(1, d_mtp_tail_, pend_toks_.data(), pend_pos_ - 1, /*full=*/false, nullptr, nullptr,
                                  nullptr, err))
                        return false;
                    mtp_kv_committed_ = pend_pos_ - 1;
                }
                if (n_keep >= 2) {
                    if (!mtp_step(n_keep - 1, d_mtp_hid_, pend_toks_.data() + 1, pend_pos_, /*full=*/false, nullptr,
                                  nullptr, nullptr, err))
                        return false;
                    mtp_kv_committed_ = pend_pos_ + n_keep - 2;
                }
                if (!ck(cudaMemcpyAsync(d_mtp_tail_, d_mtp_hid_ + (size_t) (n_keep - 1) * (size_t) g_.n_embd,
                                        (size_t) g_.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, stream_),
                        "mtp_tail settle", err))
                    return false;
                mtp_tail_pos_ = pend_pos_ + n_keep - 1;
            }
        }
        pend_T_ = 0;
        return true;
    }

    bool mtp_prefill_attn_only(const float* hid_all, const int32_t* toks, int64_t pos0, int n, std::string& err,
                               const float* pre_emb_all = nullptr, const int32_t* pos_3d_all = nullptr) {
        const int H = g_.n_embd;
        const bool batched = (prompt_acquired_ && n <= kPrefillChunk);
        if (batched) {
            if (pre_emb_all) {
                if (!ck(cudaMemcpyAsync(d_x_, pre_emb_all, (size_t) n * H * sizeof(float), cudaMemcpyHostToDevice,
                                        stream_),
                        "mtp prefill pre_emb", err))
                    return false;
            } else {
                for (int r = 0; r < n; ++r) {
                    if (!m_.embedding_row(toks[r], h_emb_.data() + (size_t) r * H)) {
                        err = "bailingmoe3: MTP embedding lookup failed";
                        return false;
                    }
                }
                if (!ck(cudaMemcpyAsync(d_x_, h_emb_.data(), (size_t) n * H * sizeof(float), cudaMemcpyHostToDevice,
                                        stream_),
                        "mtp prefill emb", err))
                    return false;
            }
        }
        for (int i = 0; i < n; i += kMaxDecodeWindow) {
            const int take = std::min(kMaxDecodeWindow, n - i);
            const float* pre_emb = batched ? (d_x_ + (size_t) i * H) : nullptr;
            const int32_t* p3d = pos_3d_all ? (pos_3d_all + (size_t) i * 3) : nullptr;
            if (!mtp_step(take, hid_all + (size_t) i * H, toks ? (toks + i) : nullptr, pos0 + i, /*full=*/false,
                          nullptr, nullptr, nullptr, err, pre_emb, p3d))
                return false;
        }
        return true;
    }

    bool mtp_step(int n, const float* hid, const int32_t* toks, int64_t pos0, bool full_step, float* out_hid,
                  int32_t* out_id, float* out_prob, std::string& err, const float* pre_emb = nullptr,
                  const int32_t* pos_3d = nullptr) {
        const int H = g_.n_embd;
        const int NH = g_.n_heads;
        const int K = g_.n_used;
        const int QK_HEAD = g_.qk_head_dim;

        const DevTensor* enorm = m_.mtp_tensor("nextn.enorm.weight");
        const DevTensor* hnorm = m_.mtp_tensor("nextn.hnorm.weight");
        const DevTensor* eh_proj = m_.mtp_tensor("nextn.eh_proj.weight");
        const DevTensor* attn_norm = m_.mtp_tensor("attn_norm.weight");
        const DevTensor* wq = m_.mtp_tensor("attn_q.weight");
        const DevTensor* wkv = m_.mtp_tensor("attn_kv_a_mqa.weight");
        const DevTensor* kv_norm = m_.mtp_tensor("attn_kv_a_norm.weight");
        const DevTensor* wk_b = m_.mtp_tensor("attn_k_b.weight");
        const DevTensor* wv_b = m_.mtp_tensor("attn_v_b.weight");
        const DevTensor* w_gate = m_.mtp_tensor("attn_gate.weight");
        const DevTensor* wo = m_.mtp_tensor("attn_output.weight");
        if (!enorm || !hnorm || !eh_proj || !attn_norm || !wq || !wkv || !kv_norm || !wk_b || !wv_b || !w_gate || !wo) {
            err = "bailingmoe3: missing MTP attention tensor";
            return false;
        }

        const float* emb_src = pre_emb;
        if (!emb_src) {
            for (int r = 0; r < n; ++r) {
                if (!m_.embedding_row(toks[r], h_emb_.data() + (size_t) r * H)) {
                    err = "bailingmoe3: MTP embedding lookup failed";
                    return false;
                }
            }
            if (!ck(cudaMemcpyAsync(d_mtp_emb_, h_emb_.data(), (size_t) n * H * sizeof(float), cudaMemcpyHostToDevice,
                                    stream_),
                    "mtp emb", err))
                return false;
            emb_src = d_mtp_emb_;
        }
        mtp_concat_norm_f32(emb_src, hid, (const float*) enorm->ptr, (const float*) hnorm->ptr, d_mtp_cat_, n, H,
                            g_.rms_eps, stream_);
        if (!linear_mm(eh_proj, d_mtp_cat_, d_mtp_x_, n, 2 * H, H, err)) return false;

        rms_norm_f32(d_mtp_x_, (const float*) attn_norm->ptr, d_mtp_norm_, n, H, g_.rms_eps, stream_);
        if (n <= kMaxDecodeWindow) kernels::native_quantize_q8_1(d_mtp_norm_, d_xq_, H, n, stream_);
        if (!linear_mm_q8(wkv, d_mtp_norm_, dec_bufs_.mla_kv_all, n, H, g_.kv_lora_rank + g_.qk_rope_dim, err))
            return false;
        const int rpos0 = pos_3d ? -1 : (int) (pos0 + rope_delta_);
        if (!full_step) {
            mla_split_rope_cache_f32(nullptr, dec_bufs_.mla_kv_all, (const float*) kv_norm->ptr, (int) pos0, n, NH,
                                     g_.qk_nope_dim, g_.qk_rope_dim, g_.kv_lora_rank, g_.rope_theta, g_.rms_eps,
                                     nullptr, nullptr, d_mtp_kv_, (int) m_.context(), /*fp8=*/true, stream_,
                                     pos_3d, rpos0);
            return true;
        }
        if (!linear_mm_q8(wq, d_mtp_norm_, dec_bufs_.mla_q_all, n, H, NH * QK_HEAD, err)) return false;

        const float attn_scale = 1.0f / std::sqrt((float) QK_HEAD);
        mla_split_rope_cache_f32(dec_bufs_.mla_q_all, dec_bufs_.mla_kv_all, (const float*) kv_norm->ptr, (int) pos0,
                                 n, NH, g_.qk_nope_dim, g_.qk_rope_dim, g_.kv_lora_rank, g_.rope_theta, g_.rms_eps,
                                 dec_bufs_.mla_q_nope, dec_bufs_.mla_q_pe, d_mtp_kv_, (int) m_.context(),
                                 /*fp8=*/true, stream_, pos_3d, rpos0);
        auto heads_dec = [&](const DevTensor* w, const float* x, float* y, int n_in, int n_out) -> bool {
            const int64_t total_rows = (int64_t) NH * n_out;
            if (kernels::dequant_bf16_supported(w->type))
                kernels::dequant_f16(w->type, w->ptr, 0, total_rows, n_in, d_w16_, stream_);
            else if (kernels::iq_supported(w->type))
                kernels::iq_dequant_f16(w->type, w->ptr, total_rows * n_in, d_w16_, stream_);
            else {
                err = "bailingmoe3: unsupported MTP head weight type";
                return false;
            }
            f32_to_f16(x, dec_bufs_.x16, (int64_t) NH * n * n_in, stream_);
            const float one = 1.0f, zero = 0.0f;
            if (cublasGemmStridedBatchedEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, n_out, n, n_in, &one, d_w16_,
                                           CUDA_R_16F, n_in, (long long) n_out * n_in, dec_bufs_.x16, CUDA_R_16F,
                                           n_in, (long long) n * n_in, &zero, y, CUDA_R_32F, n_out,
                                           (long long) n * n_out, NH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) !=
                CUBLAS_STATUS_SUCCESS) {
                err = "bailingmoe3: MTP heads_mm failed";
                return false;
            }
            return true;
        };
        if (!heads_dec(wk_b, dec_bufs_.mla_q_nope, dec_bufs_.mla_q_nope_abs, g_.qk_nope_dim, g_.kv_lora_rank))
            return false;
        mla_assemble_q_f32(dec_bufs_.mla_q_nope_abs, dec_bufs_.mla_q_pe, dec_bufs_.mla_q_full, n, NH,
                           g_.kv_lora_rank, g_.qk_rope_dim, stream_);
        mla_attend_f32(dec_bufs_.mla_q_full, d_mtp_kv_, (int) pos0, n, NH, g_.kv_lora_rank, g_.qk_rope_dim,
                       m_.context(), /*fp8=*/true, attn_scale, dec_bufs_.mla_ctx, d_mla_scratch_, stream_);
        if (!heads_dec(wv_b, dec_bufs_.mla_ctx, dec_bufs_.mla_v_head, g_.kv_lora_rank, g_.v_head_dim)) return false;
        mla_transpose_out_f32(dec_bufs_.mla_v_head, dec_bufs_.q, n, NH, g_.v_head_dim, stream_);
        if (!linear_mm_q8(w_gate, d_mtp_norm_, dec_bufs_.mla_gate, n, H, NH, err)) return false;
        mla_gate_mul_f32(dec_bufs_.q, dec_bufs_.mla_gate, n, NH, g_.v_head_dim, stream_);
        if (!linear_mm(wo, dec_bufs_.q, d_mtp_res_, n, NH * g_.v_head_dim, H, err)) return false;
        add_residual_f32(d_mtp_x_, d_mtp_res_, d_mtp_x_, (int64_t) n * H, stream_);

        // Full MoE + LM head on row 0 (n == 1)
        const DevTensor* ffn_norm = m_.mtp_tensor("ffn_norm.weight");
        const DevTensor* gate_inp = m_.mtp_tensor("ffn_gate_inp.weight");
        const DevTensor* exp_bias = m_.mtp_tensor("exp_probs_b.bias");
        const DevTensor* sh_g = m_.mtp_tensor("ffn_gate_shexp.weight");
        const DevTensor* sh_u = m_.mtp_tensor("ffn_up_shexp.weight");
        const DevTensor* sh_d = m_.mtp_tensor("ffn_down_shexp.weight");
        const DevTensor* l_out_norm = m_.mtp_tensor("layer_output_norm.weight");
        const DevTensor* out_w = m_.tensor("output.weight");
        if (!ffn_norm || !gate_inp || !sh_g || !sh_u || !sh_d || !l_out_norm || !out_w) {
            err = "bailingmoe3: missing MTP MoE/output tensor";
            return false;
        }
        rms_norm_f32(d_mtp_x_, (const float*) ffn_norm->ptr, d_mtp_norm_, 1, H, g_.rms_eps, stream_);
        kernels::native_quantize_q8_1(d_mtp_norm_, d_xq_, H, 1, stream_);
        if (!linear_mm_q8(gate_inp, d_mtp_norm_, dec_bufs_.router_logits, 1, H, g_.n_expert, err)) return false;
        group_router_select_f32(dec_bufs_.router_logits, exp_bias ? (const float*) exp_bias->ptr : nullptr, {}, 1,
                                g_.n_expert, K, g_.n_group, g_.topk_group, g_.routed_scale, dec_bufs_.ids,
                                dec_bufs_.weights, 0.0f, stream_);
        if (!linear_mm_q8(sh_g, d_mtp_norm_, dec_bufs_.ff_gate, 1, H, g_.n_ff_shexp, err) ||
            !linear_mm_q8(sh_u, d_mtp_norm_, dec_bufs_.ff_up, 1, H, g_.n_ff_shexp, err))
            return false;
        swiglu_clamped_f32(dec_bufs_.ff_gate, dec_bufs_.ff_up, dec_bufs_.ff_act, 1, g_.n_ff_shexp, 0.0f, stream_);
        if (!linear_mm(sh_d, dec_bufs_.ff_act, dec_bufs_.shared, 1, g_.n_ff_shexp, H, err)) return false;
        kernels::native_quantize_q8_1(d_mtp_norm_, d_xq_, H, 1, stream_);

        if (!ck(cudaMemcpyAsync(h_mtp_ids_.data(), dec_bufs_.ids, (size_t) K * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                stream_),
                "mtp ids", err) ||
            !ck(cudaStreamSynchronize(stream_), "mtp route sync", err))
            return false;

        const uint8_t* exp_base = m_.mtp_experts_ram();
        const size_t blob_b = (size_t) m_.pack().mtp.experts.blob_bytes;
        const int F = g_.n_ff_exp;
        const int gu_type = m_.pack().mtp.experts.gu_type;
        const int d_type = m_.pack().mtp.experts.d_type;
        const size_t down_off = m_.mtp_gpu_lay().down_off;

        int hit_slots[8]{};
        int n_hits = 0;
        std::array<uint8_t*, 8> exp_ptrs{};
        std::array<int, 8> miss_ks{};
        int n_miss_total = 0;
        for (int k = 0; k < K; ++k) {
            const int sl = mtp_cache_.lookup_slot(h_mtp_ids_[(size_t) k]);
            if (sl >= 0) {
                hit_slots[n_hits++] = sl;
                exp_ptrs[(size_t) k] = mtp_cache_.dev_pool + (size_t) sl * blob_b;
            } else {
                miss_ks[(size_t) n_miss_total++] = k;
            }
        }

        auto run_expert = [&](int k, const uint8_t* dev_blob) {
            kernels::native_mmvq(gu_type, dev_blob, d_xq_, dec_bufs_.ff_gate, H, 2 * F, 1, stream_);
            swiglu_clamped_f32(dec_bufs_.ff_gate, dec_bufs_.ff_gate + F, dec_bufs_.ff_act, 1, F, 0.0f, stream_);
            kernels::native_quantize_q8_1(dec_bufs_.ff_act, d_mtp_xq2_, F, 1, stream_);
            kernels::native_mmvq(d_type, dev_blob + down_off, d_mtp_xq2_, d_routed_ + (size_t) k * H, F, H, 1, stream_);
        };

        for (int k = 0; k < K; ++k) {
            if (exp_ptrs[(size_t) k]) run_expert(k, exp_ptrs[(size_t) k]);
        }

        int n_miss_buf = 0;
        int n_promote = 0;
        for (int m = 0; m < n_miss_total; ++m) {
            const int k = miss_ks[(size_t) m];
            const int eid = h_mtp_ids_[(size_t) k];
            uint8_t* dev_blob = nullptr;
            if (mtp_cache_.capacity > 0 && ++mtp_cache_.miss_cnt[(size_t) eid] >= 2 && n_promote < 2) {
                const int sl = mtp_cache_.alloc_victim(eid, hit_slots, n_hits);
                if (sl >= 0) {
                    hit_slots[n_hits++] = sl;
                    ++n_promote;
                    dev_blob = mtp_cache_.dev_pool + (size_t) sl * blob_b;
                }
            }
            if (!dev_blob) dev_blob = mtp_cache_.dev_pool + (size_t) (mtp_cache_.capacity + n_miss_buf++) * blob_b;
            uint8_t* bounce = h_mtp_bounce_ + (size_t) m * blob_b;
            std::memcpy(bounce, exp_base + (size_t) eid * blob_b, blob_b);
            if (!ck(cudaMemcpyAsync(dev_blob, bounce, blob_b, cudaMemcpyHostToDevice, stream_), "mtp miss h2d", err))
                return false;
            run_expert(k, dev_blob);
        }
        moe_combine_f32(d_routed_, dec_bufs_.weights, dec_bufs_.shared, d_mtp_x_, d_mtp_x_, 1, K, H, stream_);
        rms_norm_f32(d_mtp_x_, (const float*) l_out_norm->ptr, d_mtp_norm_, 1, H, g_.rms_eps, stream_);
        if (out_hid && !ck(cudaMemcpyAsync(out_hid, d_mtp_norm_, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice,
                                           stream_),
                           "mtp out_hid", err))
            return false;
        if (!linear_mm(out_w, d_mtp_norm_, d_logits_, 1, H, g_.n_vocab, err)) return false;
        argmax_prob_f32(d_logits_, g_.n_vocab, d_mtp_pick_id_, d_mtp_pick_prob_, stream_);
        if (!ck(cudaMemcpyAsync(out_id, d_mtp_pick_id_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "mtp id",
                err) ||
            !ck(cudaMemcpyAsync(out_prob, d_mtp_pick_prob_, sizeof(float), cudaMemcpyDeviceToHost, stream_), "mtp prob",
                err) ||
            !ck(cudaStreamSynchronize(stream_), "mtp pick sync", err))
            return false;
        return true;
    }

    void bind_bufs(const ActBufs& b) {
        d_x_ = b.x;
        d_norm_ = b.norm;
        d_res_ = b.res;
        d_shared_ = b.shared;
        d_q_ = b.q;
        d_k_ = b.k;
        d_v_ = b.v;
        d_q2_ = b.q2;
        d_k2_ = b.k2;
        d_v2_ = b.v2;
        d_f_ = b.f;
        d_g_ = b.g;
        d_kda_out_ = b.kda_out;
        d_beta_raw_ = b.beta_raw;
        d_beta_ = b.beta;
        d_mla_q_all_ = b.mla_q_all;
        d_mla_kv_all_ = b.mla_kv_all;
        d_mla_q_nope_ = b.mla_q_nope;
        d_mla_q_nope_abs_ = b.mla_q_nope_abs;
        d_mla_q_pe_ = b.mla_q_pe;
        d_mla_q_full_ = b.mla_q_full;
        d_mla_ctx_ = b.mla_ctx;
        d_mla_v_head_ = b.mla_v_head;
        d_mla_gate_ = b.mla_gate;
        d_ff_gate_ = b.ff_gate;
        d_ff_up_ = b.ff_up;
        d_ff_act_ = b.ff_act;
        d_router_logits_ = b.router_logits;
        d_ids_ = b.ids;
        d_weights_ = b.weights;
        d_x16_ = b.x16;
        d_mmq_xq_ = b.mmq_xq;
        d_heads_ids_ = b.heads_ids;
        d_heads_bounds_ = b.heads_bounds;
        d_mmq_dense_xq_ = b.mmq_dense_xq;
        d_mmq_dense_ids_ = b.mmq_dense_ids;
        d_mmq_dense_bounds_ = b.mmq_dense_bounds;
    }

    bool acquire_prompt(std::string& err) {
        if (prompt_acquired_) return true;
        cudaStreamSynchronize(stream_);
        if (core::ExpertTier* t = m_.shared_tier().tier.get()) {
            t->shrink();
            if (t->partial_lend()) {
                size_t free_b = 0, total_b = 0;
                if (basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess &&
                    (uint64_t) free_b < prompt_bytes_ + (256ull << 20)) {
                    if (t->lend(prompt_bytes_ + (64ull << 20))) lent_ = true;
                }
            }
        }
        if (!prompt_bufs_.init(g_, kPrefillChunk, kAttRows, max_in_, true, stream_, err) ||
            !prefill_moe_.acquire_device(err)) {
            prefill_moe_.release_device();
            prompt_bufs_.release();
            bind_bufs(dec_bufs_);
            if (core::ExpertTier* t = m_.shared_tier().tier.get()) {
                if (lent_) {
                    std::string e;
                    t->reclaim(e, /*restore=*/true);
                    lent_ = false;
                }
                t->grow();
            }
            return false;
        }
        last_dense_bounds_rows_ = -1;
        prompt_acquired_ = true;
        return true;
    }

    void release_prompt(bool regrow) {
        if (prompt_acquired_) {
            cudaStreamSynchronize(stream_);
            prefill_moe_.release_device();
            prompt_bufs_.release();
            bind_bufs(dec_bufs_);
            last_dense_bounds_rows_ = -1;
            prompt_acquired_ = false;
        }
        if (zha_.enabled()) zha_.release_prompt_wk(stream_);
        if (regrow) {
            if (core::ExpertTier* t = m_.shared_tier().tier.get()) {
                if (lent_) {
                    std::string e;
                    if (!t->reclaim(e, /*restore=*/true))
                        basalt::log::warn("basalt bailingmoe3", "expert tier reclaim: %s", e.c_str());
                    lent_ = false;
                }
                t->grow();
            }
        }
    }

    bool ensure_hist(size_t elems, std::string& err) {
        if (elems <= hist_cap_) return true;
        dfree(d_hist_);
        if (!dalloc(d_hist_, elems, "d_hist", err)) return false;
        hist_cap_ = elems;
        return true;
    }

    void set_dense_mmq_bounds(int rows) {
        if (rows == last_dense_bounds_rows_) return;
        const int32_t b[2] = {0, rows};
        cudaMemcpyAsync(d_mmq_dense_bounds_, b, sizeof(b), cudaMemcpyHostToDevice, stream_);
        last_dense_bounds_rows_ = rows;
    }

    bool linear_mm_raw(int type, const void* w_ptr, const float* x, float* y, int rows, int n_in, int n_out,
                       std::string& err, bool reuse_xq = false) {
        const float one = 1.0f, zero = 0.0f;
        if (type == 0) {   // F32
            if (cublasSgemm(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, n_out, rows, n_in, &one,
                            (const float*) w_ptr, n_in, x, n_in, &zero, y, n_out) != CUBLAS_STATUS_SUCCESS) {
                err = "bailingmoe3: cublasSgemm failed";
                return false;
            }
            return true;
        }
        if (type == 1) {   // F16
            f32_to_f16(x, d_x16_, (int64_t) rows * n_in, stream_);
            if (cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, n_out, rows, n_in, &one,
                             w_ptr, CUDA_R_16F, n_in, d_x16_, CUDA_R_16F, n_in, &zero,
                             y, CUDA_R_32F, n_out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                err = "bailingmoe3: cublasGemmEx(F16) failed";
                return false;
            }
            return true;
        }
        if (rows <= kMaxDecodeWindow) {
            if (kernels::native_mmvq_supported(type)) {
                kernels::native_quantize_q8_1(x, d_xq_, n_in, rows, stream_);
                kernels::native_mmvq(type, w_ptr, d_xq_, y, n_in, n_out, rows, stream_);
                return true;
            }
            if (kernels::iq_supported(type)) {
                kernels::quantize_q8_1_rows(x, rows, n_in, d_xq_, stream_);
                kernels::iq_mmvq(type, w_ptr, d_xq_, y, n_in, n_out, rows, stream_);
                return true;
            }
        } else {
            namespace mmq = basalt::prefill::mmq;
            if ((n_in % 256) == 0 && mmq::built() && mmq::fits(type, n_out) &&
                mmq::read_past_bytes(type, n_in) == 0) {
                if (mmq_loaded_.insert({type, n_out}).second) mmq::load(type, n_out);
                const int layout = mmq_ds_layout(type);
                if (!reuse_xq || x != mmq_xq_ptr_ || n_in != mmq_xq_cols_ || rows != mmq_xq_rows_ ||
                    layout != mmq_xq_layout_) {
                    mmq::quantize(x, nullptr, d_mmq_dense_xq_, type, n_in, n_in, rows, stream_);
                    mmq_xq_ptr_ = x;
                    mmq_xq_cols_ = n_in;
                    mmq_xq_rows_ = rows;
                    mmq_xq_layout_ = layout;
                }
                set_dense_mmq_bounds(rows);
                mmq::Product p;
                p.w = w_ptr;
                p.type = type;
                p.w_rows = n_out;
                p.w_cols = n_in;
                p.expert_bytes = mmq::matrix_bytes(type, n_out, n_in);
                p.n = 1;
                p.xq = d_mmq_dense_xq_;
                p.bounds = d_mmq_dense_bounds_;
                p.ids = d_mmq_dense_ids_;
                p.total_rows = rows;
                p.max_rows = rows;
                p.dst = y;
                p.ld_dst = n_out;
                mmq_ctx_.run(p, stream_);
                return true;
            }
        }
        if (kernels::dequant_bf16_supported(type)) {
            kernels::dequant_f16(type, w_ptr, 0, n_out, n_in, d_w16_, stream_);
        } else if (kernels::iq_supported(type)) {
            kernels::iq_dequant_f16(type, w_ptr, (int64_t) n_out * n_in, d_w16_, stream_);
        } else {
            err = "bailingmoe3: unsupported weight type " + std::to_string(type);
            return false;
        }
        f32_to_f16(x, d_x16_, (int64_t) rows * n_in, stream_);
        if (cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, n_out, rows, n_in, &one,
                         d_w16_, CUDA_R_16F, n_in, d_x16_, CUDA_R_16F, n_in, &zero,
                         y, CUDA_R_32F, n_out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
            err = "bailingmoe3: cublasGemmEx(dequant) failed";
            return false;
        }
        return true;
    }

    bool linear_mm(const DevTensor* w, const float* x, float* y, int rows, int n_in, int n_out, std::string& err) {
        if (!w || !w->ptr) {
            err = "bailingmoe3: missing tensor";
            return false;
        }
        return linear_mm_raw(w->type, w->ptr, x, y, rows, n_in, n_out, err);
    }

    // Fast path when caller already quantized `x` into `d_xq_` (rows <= 8) or `d_mmq_dense_xq_` (rows > 8).
    bool linear_mm_q8(const DevTensor* w, const float* x, float* y, int rows, int n_in, int n_out, std::string& err) {
        if (!w || !w->ptr) {
            err = "bailingmoe3: missing tensor";
            return false;
        }
        if (rows <= kMaxDecodeWindow && kernels::native_mmvq_supported(w->type)) {
            kernels::native_mmvq(w->type, w->ptr, d_xq_, y, n_in, n_out, rows, stream_);
            return true;
        }
        return linear_mm_raw(w->type, w->ptr, x, y, rows, n_in, n_out, err, /*reuse_xq=*/true);
    }

    // Batched per-head projection: W[n_heads, n_out, n_in] * X[n_heads, rows, n_in] -> Y[n_heads, rows, n_out].
    bool heads_mm(const DevTensor* w, const float* x, float* y, int n_heads, int rows, int n_in, int n_out,
                  std::string& err) {
        if (!w || !w->ptr) {
            err = "bailingmoe3: missing head tensor";
            return false;
        }
        namespace mmq = basalt::prefill::mmq;
        if (rows > kMaxDecodeWindow && (n_in % 256) == 0 && mmq::built() && mmq::fits(w->type, n_out) &&
            mmq::read_past_bytes(w->type, n_in) == 0) {
            if (mmq_loaded_.insert({w->type, n_out}).second) mmq::load(w->type, n_out);
            mla_head_major_ids(d_heads_ids_, d_heads_bounds_, n_heads, rows, stream_);
            mmq::quantize(x, d_heads_ids_, d_mmq_xq_, w->type, n_in, n_in,
                          (int64_t) n_heads * rows, stream_);
            mmq::Product p;
            p.w = (const uint8_t*) w->ptr;
            p.type = w->type;
            p.w_rows = n_out;
            p.w_cols = n_in;
            p.expert_bytes = w->bytes / (size_t) n_heads;
            p.n = n_heads;
            p.xq = d_mmq_xq_;
            p.bounds = d_heads_bounds_;
            p.ids = d_heads_ids_;
            p.total_rows = (int64_t) n_heads * rows;
            p.max_rows = rows;
            p.dst = y;
            p.ld_dst = n_out;
            mmq_ctx_.run(p, stream_);
            return true;
        }
        const int64_t total_rows = (int64_t) n_heads * n_out;
        if (kernels::dequant_bf16_supported(w->type)) {
            kernels::dequant_f16(w->type, w->ptr, 0, total_rows, n_in, d_w16_, stream_);
        } else if (kernels::iq_supported(w->type)) {
            kernels::iq_dequant_f16(w->type, w->ptr, total_rows * n_in, d_w16_, stream_);
        } else {
            err = "bailingmoe3: unsupported head weight type " + std::to_string(w->type);
            return false;
        }
        f32_to_f16(x, d_x16_, (int64_t) n_heads * rows * n_in, stream_);
        const float one = 1.0f, zero = 0.0f;
        if (cublasGemmStridedBatchedEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, n_out, rows, n_in, &one,
                                       d_w16_, CUDA_R_16F, n_in, (long long) n_out * n_in,
                                       d_x16_, CUDA_R_16F, n_in, (long long) rows * n_in, &zero,
                                       y, CUDA_R_32F, n_out, (long long) rows * n_out,
                                       n_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
            err = "bailingmoe3: cublasGemmStridedBatchedEx failed";
            return false;
        }
        return true;
    }

    bool forward_rows(const int32_t* tokens, int64_t pos0, int rows, bool want_logits, std::string& err,
                      bool kda_verify = false, const float* pre_emb = nullptr, const int32_t* pos_3d = nullptr) {
        if (rows > kMaxDecodeWindow && !acquire_prompt(err)) return false;
        bind_bufs(rows > kMaxDecodeWindow ? prompt_bufs_ : dec_bufs_);
        const int H = g_.n_embd;
        const int NH = g_.n_heads;
        const int DI = NH * g_.kda_head_dim;

        if (pre_emb) {
            if (!ck(cudaMemcpyAsync(d_x_, pre_emb, (size_t) rows * H * sizeof(float), cudaMemcpyHostToDevice, stream_),
                    "pre_emb h2d", err))
                return false;
        } else {
            for (int r = 0; r < rows; ++r) {
                if (!m_.embedding_row(tokens[r], h_emb_.data() + (size_t) r * H)) {
                    err = "bailingmoe3: embedding lookup failed for token " + std::to_string(tokens[r]);
                    return false;
                }
            }
            if (!ck(cudaMemcpyAsync(d_x_, h_emb_.data(), (size_t) rows * H * sizeof(float), cudaMemcpyHostToDevice,
                                    stream_),
                    "embed h2d", err))
                return false;
        }
        if (rows <= kMaxDecodeWindow) {
            if (auto* tier = m_.shared_tier().tier.get()) {
                tier->begin_token(rows);
                if (tier->route_lossy()) tier->publish_held(stream_);
            }
        }

        for (int l = 0; l < g_.n_layers; ++l) {
            const DevTensor* attn_norm = m_.tensor(l, "attn_norm.weight");
            if (!attn_norm) { err = "bailingmoe3: missing attn_norm"; return false; }

            // Attention sub-step: tiled in <= kAttRows (128) sub-chunks so prefill chunks up to 1024 stay lean on VRAM.
            for (int a0 = 0; a0 < rows; a0 += kAttRows) {
                const int aw = std::min(kAttRows, rows - a0);
                float* x_sub = d_x_ + (size_t) a0 * H;
                float* norm_sub = d_norm_ + (size_t) a0 * H;
                float* res_sub = d_res_;

                rms_norm_f32(x_sub, (const float*) attn_norm->ptr, norm_sub, aw, H, g_.rms_eps, stream_);
                mmq_xq_ptr_ = nullptr;
                if (aw <= kMaxDecodeWindow) kernels::native_quantize_q8_1(norm_sub, d_xq_, H, aw, stream_);

                if (g_.is_kda(l)) {
                    auto& s = kda_[(size_t) l];
                    if (!linear_mm_q8(m_.tensor(l, "attn_q.weight"), norm_sub, d_q_, aw, H, DI, err) ||
                        !linear_mm_q8(m_.tensor(l, "attn_k.weight"), norm_sub, d_k_, aw, H, DI, err) ||
                        !linear_mm_q8(m_.tensor(l, "attn_v.weight"), norm_sub, d_v_, aw, H, DI, err) ||
                        !linear_mm_q8(m_.tensor(l, "ssm_f_a.weight"), norm_sub, d_f_, aw, H, DI, err) ||
                        !linear_mm(m_.tensor(l, "ssm_beta.weight"), norm_sub, d_beta_raw_, aw, H, NH, err) ||
                        !linear_mm_q8(m_.tensor(l, "ssm_g_a.weight"), norm_sub, d_g_, aw, H, DI, err))
                        return false;

                    const DevTensor* cq = m_.tensor(l, "ssm_conv1d_q.weight");
                    const DevTensor* ck_t = m_.tensor(l, "ssm_conv1d_k.weight");
                    const DevTensor* cv = m_.tensor(l, "ssm_conv1d_v.weight");
                    const DevTensor* dt_b = m_.tensor(l, "ssm_dt.bias");
                    const DevTensor* ssm_a = m_.tensor(l, "ssm_a");
                    const DevTensor* ssm_norm = m_.tensor(l, "ssm_norm.weight");
                    if (!cq || !ck_t || !cv || !dt_b || !ssm_a || !ssm_norm) {
                        err = "bailingmoe3: missing KDA weight";
                        return false;
                    }

                    if (aw == 1 && !kda_verify) {
                        kda_decode_fused_f32(s.conv_q, s.conv_k, s.conv_v, d_q_, d_k_, d_v_,
                                             (const float*) cq->ptr, (const float*) ck_t->ptr, (const float*) cv->ptr,
                                             d_f_, (const float*) dt_b->ptr, (const float*) ssm_a->ptr, d_beta_raw_,
                                             d_g_, (const float*) ssm_norm->ptr, s.state, d_q_,
                                             NH, g_.kda_head_dim, g_.kda_lower_bound, g_.rms_eps, stream_);
                    } else {
                        const int ki = kda_layer_idx_[(size_t) l];
                        const bool rec = kda_verify && ki >= 0;
                        if (rec) {
                            const size_t off = (size_t) ki * (size_t) m_.spec() * (size_t) DI;
                            cudaMemcpyAsync(rec_q_raw_ + off, d_q_, (size_t) aw * DI * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream_);
                            cudaMemcpyAsync(rec_k_raw_ + off, d_k_, (size_t) aw * DI * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream_);
                            cudaMemcpyAsync(rec_v_raw_ + off, d_v_, (size_t) aw * DI * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream_);
                        }
                        kda_conv1d_silu_w_f32(s.conv_q, d_q_, (const float*) cq->ptr, d_q2_, aw, DI, g_.kda_conv,
                                              stream_, /*commit=*/!rec);
                        kda_conv1d_silu_w_f32(s.conv_k, d_k_, (const float*) ck_t->ptr, d_k2_, aw, DI, g_.kda_conv,
                                              stream_, /*commit=*/!rec);
                        kda_conv1d_silu_w_f32(s.conv_v, d_v_, (const float*) cv->ptr, d_v2_, aw, DI, g_.kda_conv,
                                              stream_, /*commit=*/!rec);

                        kda_gate_f32(d_f_, (const float*) dt_b->ptr, (const float*) ssm_a->ptr, d_beta_raw_,
                                     d_f_, d_beta_, aw, NH, g_.kda_head_dim, g_.kda_lower_bound, stream_);
                        if (rec) {
                            const size_t off = (size_t) ki * (size_t) m_.spec() * (size_t) DI;
                            const size_t boff = (size_t) ki * (size_t) m_.spec() * (size_t) NH;
                            cudaMemcpyAsync(rec_k2_ + off, d_k2_, (size_t) aw * DI * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream_);
                            cudaMemcpyAsync(rec_v2_ + off, d_v2_, (size_t) aw * DI * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream_);
                            cudaMemcpyAsync(rec_gate_ + off, d_f_, (size_t) aw * DI * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream_);
                            cudaMemcpyAsync(rec_beta_ + boff, d_beta_, (size_t) aw * NH * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream_);
                        }
                        kda_recurrent_f32(d_q2_, d_k2_, d_v2_, d_f_, d_beta_, s.state, d_kda_out_,
                                          aw, NH, g_.kda_head_dim, g_.rms_eps, stream_, /*commit=*/!rec);
                        kda_norm_gate_f32(d_kda_out_, d_g_, (const float*) ssm_norm->ptr, d_q_,
                                          aw, NH, g_.kda_head_dim, g_.rms_eps, stream_);
                    }

                    if (!linear_mm(m_.tensor(l, "attn_output.weight"), d_q_, res_sub, aw, DI, H, err)) return false;
                } else {
                    auto& s = mla_[(size_t) l];
                    const int QK_HEAD = g_.qk_head_dim;
                    const int KV_FULL = g_.kv_lora_rank + g_.qk_rope_dim;
                    if (!linear_mm_q8(m_.tensor(l, "attn_kv_a_mqa.weight"), norm_sub, d_mla_kv_all_, aw, H, KV_FULL, err))
                        return false;
                    if (const DevTensor* wq = m_.tensor(l, "attn_q.weight")) {
                        if (!linear_mm_q8(wq, norm_sub, d_mla_q_all_, aw, H, NH * QK_HEAD, err)) return false;
                    } else {
                        const DevTensor* wqa = m_.tensor(l, "attn_q_a.weight");
                        const DevTensor* wqan = m_.tensor(l, "attn_q_a_norm.weight");
                        const DevTensor* wqb = m_.tensor(l, "attn_q_b.weight");
                        if (!wqa || !wqan || !wqb) { err = "bailingmoe3: missing attn_q"; return false; }
                        const int q_lora = (int) wqan->shape[0];
                        if (!linear_mm_q8(wqa, norm_sub, d_q_, aw, H, q_lora, err)) return false;
                        rms_norm_f32(d_q_, (const float*) wqan->ptr, d_k_, aw, q_lora, g_.rms_eps, stream_);
                        if (!linear_mm(wqb, d_k_, d_mla_q_all_, aw, q_lora, NH * QK_HEAD, err)) return false;
                    }

                    const DevTensor* kv_norm = m_.tensor(l, "attn_kv_a_norm.weight");
                    const DevTensor* wk_b = m_.tensor(l, "attn_k_b.weight");
                    const DevTensor* wv_b = m_.tensor(l, "attn_v_b.weight");
                    const DevTensor* w_gate = m_.tensor(l, "attn_gate.weight");
                    if (!kv_norm || !wk_b || !wv_b || !w_gate) {
                        err = "bailingmoe3: missing MLA weight";
                        return false;
                    }

                    const float attn_scale = 1.0f / std::sqrt((float) QK_HEAD);
                    const int32_t* sub_p3d = pos_3d ? (pos_3d + (size_t) a0 * 3) : nullptr;
                    const int64_t rpos0 = sub_p3d ? -1 : (pos0 + a0 + rope_delta_);
                    if (zha_.enabled()) {
                        if (!zha_.prepare_kv(l, d_mla_q_all_, d_mla_kv_all_, (const float*) kv_norm->ptr,
                                             pos0 + a0, aw, NH, g_.qk_nope_dim, g_.qk_rope_dim, g_.kv_lora_rank,
                                             g_.rope_theta, g_.rms_eps, attn_scale, d_mla_q_nope_, d_mla_q_pe_,
                                             stream_, err, sub_p3d, rpos0))
                            return false;
                    } else {
                        mla_split_rope_cache_f32(d_mla_q_all_, d_mla_kv_all_, (const float*) kv_norm->ptr,
                                                 (int) (pos0 + a0), aw, NH, g_.qk_nope_dim, g_.qk_rope_dim,
                                                 g_.kv_lora_rank, g_.rope_theta, g_.rms_eps, d_mla_q_nope_, d_mla_q_pe_,
                                                 s.kv_cache, (int) m_.context(), m_.cache_fp8(), stream_,
                                                 sub_p3d, (int) rpos0);
                    }

                    if (!heads_mm(wk_b, d_mla_q_nope_, d_mla_q_nope_abs_, NH, aw, g_.qk_nope_dim, g_.kv_lora_rank, err))
                        return false;

                    mla_assemble_q_f32(d_mla_q_nope_abs_, d_mla_q_pe_, d_mla_q_full_, aw, NH,
                                       g_.kv_lora_rank, g_.qk_rope_dim, stream_);
                    if (zha_.enabled()) {
                        if (!zha_.attend(l, d_mla_q_full_, pos0 + a0, aw, NH, attn_scale, d_mla_ctx_, stream_, err))
                            return false;
                    } else {
                        mla_attend_f32(d_mla_q_full_, s.kv_cache, (int) (pos0 + a0), aw, NH,
                                       g_.kv_lora_rank, g_.qk_rope_dim, m_.context(), m_.cache_fp8(), attn_scale,
                                       d_mla_ctx_, d_mla_scratch_, stream_);
                    }

                    if (!heads_mm(wv_b, d_mla_ctx_, d_mla_v_head_, NH, aw, g_.kv_lora_rank, g_.v_head_dim, err))
                        return false;

                    mla_transpose_out_f32(d_mla_v_head_, d_q_, aw, NH, g_.v_head_dim, stream_);
                    if (!linear_mm(w_gate, norm_sub, d_mla_gate_, aw, H, NH, err)) return false;
                    mla_gate_mul_f32(d_q_, d_mla_gate_, aw, NH, g_.v_head_dim, stream_);
                    if (!linear_mm(m_.tensor(l, "attn_output.weight"), d_q_, res_sub, aw, NH * g_.v_head_dim, H, err))
                        return false;
                }

                add_residual_f32(x_sub, res_sub, x_sub, (int64_t) aw * H, stream_);
            }

            const DevTensor* ffn_norm = m_.tensor(l, "ffn_norm.weight");
            if (!ffn_norm) { err = "bailingmoe3: missing ffn_norm"; return false; }

            if (g_.is_dense(l)) {
                for (int f0 = 0; f0 < rows; f0 += kAttRows) {
                    const int fw = std::min(kAttRows, rows - f0);
                    float* x_sub = d_x_ + (size_t) f0 * H;
                    float* norm_sub = d_norm_ + (size_t) f0 * H;
                    float* res_sub = d_res_;

                    rms_norm_f32(x_sub, (const float*) ffn_norm->ptr, norm_sub, fw, H, g_.rms_eps, stream_);
                    mmq_xq_ptr_ = nullptr;
                    if (fw <= kMaxDecodeWindow) kernels::native_quantize_q8_1(norm_sub, d_xq_, H, fw, stream_);

                    if (!linear_mm_q8(m_.tensor(l, "ffn_gate.weight"), norm_sub, d_ff_gate_, fw, H, g_.n_ff, err) ||
                        !linear_mm_q8(m_.tensor(l, "ffn_up.weight"), norm_sub, d_ff_up_, fw, H, g_.n_ff, err))
                        return false;
                    swiglu_clamped_f32(d_ff_gate_, d_ff_up_, d_ff_act_, fw, g_.n_ff, 0.0f, stream_);
                    if (!linear_mm(m_.tensor(l, "ffn_down.weight"), d_ff_act_, res_sub, fw, g_.n_ff, H, err))
                        return false;
                    add_residual_f32(x_sub, res_sub, x_sub, (int64_t) fw * H, stream_);
                }
            } else {
                rms_norm_f32(d_x_, (const float*) ffn_norm->ptr, d_norm_, rows, H, g_.rms_eps, stream_);
                mmq_xq_ptr_ = nullptr;
                if (rows <= kMaxDecodeWindow) kernels::native_quantize_q8_1(d_norm_, d_xq_, H, rows, stream_);
                if (!run_moe_layer(l, rows, err)) return false;
            }
        }

        const bool copy_mtp = (m_.has_mtp() && m_.spec() >= 2 && rows <= m_.spec() && d_mtp_hid_);
        if (want_logits || copy_mtp) {
            const DevTensor* out_norm = m_.tensor("output_norm.weight");
            if (!out_norm) { err = "bailingmoe3: missing output_norm.weight"; return false; }
            rms_norm_f32(d_x_, (const float*) out_norm->ptr, d_norm_, rows, H, g_.rms_eps, stream_);
        }
        if (copy_mtp) {
            if (!ck(cudaMemcpyAsync(d_mtp_hid_, d_norm_, (size_t) rows * (size_t) H * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream_),
                    "mtp_hid", err))
                return false;
        }
        if (want_logits) {
            const DevTensor* out_w = m_.tensor("output.weight");
            if (!out_w) { err = "bailingmoe3: missing output.weight"; return false; }
            mmq_xq_ptr_ = nullptr;
            if (!linear_mm(out_w, d_norm_, d_logits_, rows, H, g_.n_vocab, err)) return false;
        }
        return true;
    }

    bool run_moe_layer(int l, int rows, std::string& err) {
        const int H = g_.n_embd;
        const int K = g_.n_used;
        const int moe_l = l - g_.n_dense;

        const DevTensor* gate_inp = m_.tensor(l, "ffn_gate_inp.weight");
        const DevTensor* exp_bias = m_.tensor(l, "exp_probs_b.bias");
        if (!gate_inp) { err = "bailingmoe3: missing ffn_gate_inp"; return false; }
        if (!linear_mm(gate_inp, d_norm_, d_router_logits_, rows, H, g_.n_expert, err)) return false;

        auto& st = m_.shared_tier();
        auto* tier = st.tier.get();
        const bool lossy = (rows <= kMaxDecodeWindow) && tier && tier->route_lossy();
        kernels::ResidentTabs held{};
        float prior = 0.0f;
        if (lossy) {
            held = tier->held_tabs(moe_l);
            prior = tier->route_prior();
        }
        group_router_select_f32(d_router_logits_, exp_bias ? (const float*) exp_bias->ptr : nullptr, held,
                                rows, g_.n_expert, K, g_.n_group, g_.topk_group, g_.routed_scale,
                                d_ids_, d_weights_, prior, stream_);
        if (lossy && tier->route_tail_skip() > 0) {
            kernels::route_tail_skip(d_ids_, d_weights_, held, rows * K, K,
                                     tier->route_tail_skip(), g_.n_expert, tier->route_counts(), stream_);
        }

        // Shared expert (tiled in <= kAttRows to bound scratch VRAM)
        const float sh_clamp = (l < (int) g_.swiglu_clamp_shexp.size()) ? g_.swiglu_clamp_shexp[(size_t) l] : 0.0f;
        const DevTensor* w_sh_gate = m_.tensor(l, "ffn_gate_shexp.weight");
        const DevTensor* w_sh_up = m_.tensor(l, "ffn_up_shexp.weight");
        const DevTensor* w_sh_down = m_.tensor(l, "ffn_down_shexp.weight");
        for (int s0 = 0; s0 < rows; s0 += kAttRows) {
            const int sw = std::min(kAttRows, rows - s0);
            const float* norm_sub = d_norm_ + (size_t) s0 * H;
            float* sh_sub = d_shared_ + (size_t) s0 * H;
            if (rows > kMaxDecodeWindow) mmq_xq_ptr_ = nullptr;
            if (!linear_mm_q8(w_sh_gate, norm_sub, d_ff_gate_, sw, H, g_.n_ff_shexp, err) ||
                !linear_mm_q8(w_sh_up, norm_sub, d_ff_up_, sw, H, g_.n_ff_shexp, err))
                return false;
            swiglu_clamped_f32(d_ff_gate_, d_ff_up_, d_ff_act_, sw, g_.n_ff_shexp, sh_clamp, stream_);
            if (!linear_mm(w_sh_down, d_ff_act_, sh_sub, sw, g_.n_ff_shexp, H, err))
                return false;
        }

        if (rows > kMaxDecodeWindow && prefill_moe_.can_run(l)) {
            return prefill_moe_.run(l, rows, d_norm_, d_ids_, d_weights_, d_shared_, d_x_, stream_, mmq_ctx_, err);
        }

        // Routed experts via ExpertTier in micro-windows of <= 8 rows
        if (!ck(cudaMemcpyAsync(h_ids_.data(), d_ids_, (size_t) rows * K * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream_),
                "moe ids d2h", err) ||
            !ck(cudaMemcpyAsync(st.h_x, d_norm_, (size_t) rows * H * sizeof(float),
                                cudaMemcpyDeviceToHost, stream_),
                "moe x d2h", err) ||
            !ck(cudaStreamSynchronize(stream_), "moe sync", err))
            return false;

        const auto& exp_meta = m_.pack().experts[(size_t) l];
        const float exp_clamp = (l < (int) g_.swiglu_clamp_exp.size()) ? g_.swiglu_clamp_exp[(size_t) l] : 0.0f;
        const auto layout = kernels::native_expert_layout(exp_meta.gu_type, exp_meta.d_type, H, g_.n_ff_exp,
                                                          exp_clamp, exp_meta.up_type);

        for (int r0 = 0; r0 < rows; r0 += kMaxDecodeWindow) {
            const int w = std::min(kMaxDecodeWindow, rows - r0);
            if (!tier) {
                err = "bailingmoe3: ExpertTier not initialized";
                return false;
            }

            // Deduplicate active expert IDs across this micro-window
            int32_t uniq_ids[core::ExpertTier::kMaxK];
            core::ExpertTier::Use uses[core::ExpertTier::kMaxK];
            int n_uniq = 0;
            for (int t = 0; t < w; ++t) {
                for (int k = 0; k < K; ++k) {
                    const int32_t eid = h_ids_[(size_t) (r0 + t) * K + k];
                    if (eid < 0) continue;
                    int idx = -1;
                    for (int u = 0; u < n_uniq; ++u) {
                        if (uniq_ids[u] == eid) { idx = u; break; }
                    }
                    if (idx < 0) {
                        idx = n_uniq++;
                        uniq_ids[idx] = eid;
                        uses[idx].nt = 0;
                    }
                    auto& u = uses[idx];
                    u.tok[u.nt] = t;
                    u.row[u.nt] = t * K + k;
                    u.nt++;
                }
            }

            core::ExpertTier::Lookup lk;
            if (!tier->lookup(moe_l, uniq_ids, n_uniq, lk, err)) return false;
            tier->fetch(moe_l, lk, uses);
            bool any_cpu = false;
            bool any_read = false;
            for (int u = 0; u < n_uniq; ++u) {
                if (lk.dev[u] || lk.dropped[u]) continue;
                if (lk.reading[u]) any_read = true;
                else any_cpu = true;
            }
            if (any_cpu) tier->start_cpu_window(moe_l, st.h_x + (size_t) r0 * H, lk, uses, st.h_rows, /*reading=*/false);

            // Build GPU grouped dispatch tables for experts resident or fetched on GPU 0
            int n_gpu_grp = 0;
            int n_gpu_ent = 0;
            for (int u = 0; u < n_uniq; ++u) {
                if (!lk.dev[u] || lk.dropped[u]) continue;
                h_grp_ptr_[(size_t) n_gpu_grp] = (unsigned long long) lk.dev[u];
                h_grp_start_[(size_t) n_gpu_grp] = n_gpu_ent;
                for (int j = 0; j < uses[u].nt; ++j) {
                    h_ent_dst_[(size_t) n_gpu_ent] = uses[u].row[j];
                    h_ent_tok_[(size_t) n_gpu_ent] = uses[u].tok[j];
                    ++n_gpu_ent;
                }
                ++n_gpu_grp;
            }
            h_grp_start_[(size_t) n_gpu_grp] = n_gpu_ent;

            float* dst_routed = d_routed_ + (size_t) r0 * K * H;
            if (n_gpu_grp > 0) {
                tier->await_fetch(stream_);
                kernels::native_quantize_q8_1(d_norm_ + (size_t) r0 * H, d_xq_, H, w, stream_);
                if (!ck(cudaMemcpyAsync(d_grp_ptr_, h_grp_ptr_.data(), (size_t) n_gpu_grp * sizeof(unsigned long long),
                                        cudaMemcpyHostToDevice, stream_),
                        "grp_ptr", err) ||
                    !ck(cudaMemcpyAsync(d_grp_start_, h_grp_start_.data(), (size_t) (n_gpu_grp + 1) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream_),
                        "grp_start", err) ||
                    !ck(cudaMemcpyAsync(d_n_groups_, &n_gpu_grp, sizeof(int32_t), cudaMemcpyHostToDevice, stream_),
                        "n_groups", err) ||
                    !ck(cudaMemcpyAsync(d_ent_dst_, h_ent_dst_.data(), (size_t) n_gpu_ent * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream_),
                        "ent_dst", err) ||
                    !ck(cudaMemcpyAsync(d_ent_tok_, h_ent_tok_.data(), (size_t) n_gpu_ent * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream_),
                        "ent_tok", err))
                    return false;

                if (exp_clamp > 0.0f) {
                    kernels::native_expert_grouped_clamped(layout, exp_clamp, d_grp_ptr_, d_grp_start_, d_n_groups_,
                                                           d_ent_dst_, d_ent_tok_, n_gpu_grp, n_gpu_ent, d_xq_,
                                                           d_exp_scratch_, dst_routed, stream_, n_gpu_grp);
                } else {
                    kernels::native_expert_grouped(layout, d_grp_ptr_, d_grp_start_, d_n_groups_, d_ent_dst_,
                                                   d_ent_tok_, n_gpu_grp, n_gpu_ent, d_xq_, d_exp_scratch_,
                                                   dst_routed, stream_, n_gpu_grp);
                }
            }

            if (any_cpu) tier->finish_cpu();
            if (any_read) {
                if (!tier->await_reads(err)) return false;
                tier->start_cpu_window(moe_l, st.h_x + (size_t) r0 * H, lk, uses, st.h_rows, /*reading=*/true);
                tier->finish_cpu();
            }
            // Copy CPU-computed rows from st.h_rows into dst_routed
            for (int u = 0; u < n_uniq; ++u) {
                if (lk.dev[u] || lk.dropped[u] || !lk.host[u]) continue;
                for (int j = 0; j < uses[u].nt; ++j) {
                    const int row_idx = uses[u].row[j];
                    if (!ck(cudaMemcpyAsync(dst_routed + (size_t) row_idx * H,
                                            st.h_rows + (size_t) row_idx * H,
                                            (size_t) H * sizeof(float), cudaMemcpyHostToDevice, stream_),
                            "cpu row h2d", err))
                        return false;
                }
            }

            tier->promote(moe_l, lk);
            tier->mark_gap(stream_);
            tier->pump(moe_l, 1);
        }

        moe_combine_f32(d_routed_, d_weights_, d_shared_, d_x_, d_x_, rows, K, H, stream_);
        return true;
    }

    void release() {
        if (stream_) cudaStreamSynchronize(stream_);
        for (auto& s : kda_) {
            dfree(s.conv_q);
            dfree(s.conv_k);
            dfree(s.conv_v);
            dfree(s.state);
        }
        for (auto& s : mla_) dfree(s.kv_cache);
        release_prompt(/*regrow=*/false);
        dec_bufs_.release();
        prompt_bufs_.release();
        dfree(d_routed_);
        dfree(d_logits_);
        dfree(d_w16_);
        dfree(d_xq_);
        dfree(d_exp_scratch_);
        dfree(d_grp_ptr_);
        dfree(d_grp_start_);
        dfree(d_n_groups_);
        dfree(d_ent_dst_);
        dfree(d_ent_tok_);
        dfree(d_picks_);
        dfree(d_hist_);
        dfree(d_bias_);
        dfree(d_resample_bias_);
        dfree(d_mask_);
        dfree(d_lp_scratch_);
        dfree(d_lp_out_);
        dfree(d_mla_scratch_);
        dfree(rec_q_raw_);
        dfree(rec_k_raw_);
        dfree(rec_v_raw_);
        dfree(rec_k2_);
        dfree(rec_v2_);
        dfree(rec_gate_);
        dfree(rec_beta_);
        dfree(d_mtp_hid_);
        dfree(d_mtp_tail_);
        dfree(d_mtp_kv_);
        dfree(d_mtp_x_);
        dfree(d_mtp_norm_);
        dfree(d_mtp_res_);
        dfree(d_mtp_emb_);
        dfree(d_mtp_cat_);
        dfree(d_mtp_pick_id_);
        dfree(d_mtp_pick_prob_);
        dfree(d_mtp_xq2_);
        dfree(mtp_cache_.dev_pool);
        dfree(d_pos_3d_);
        pos_3d_cap_ = 0;
        if (h_mtp_bounce_) { cudaFreeHost(h_mtp_bounce_); h_mtp_bounce_ = nullptr; }
        prefill_moe_.release();
        dfree(cublas_ws_);
        if (cublas_) { cublasDestroy(cublas_); cublas_ = nullptr; }
        if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
    }

    BailingMoe3Model& m_;
    const Geometry& g_;
    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    void* cublas_ws_ = nullptr;
    int64_t kv_bytes_ = 0;
    size_t max_in_ = 0;
    uint64_t prompt_bytes_ = 0;
    uint64_t growth_bytes_ = 0;
    bool prompt_acquired_ = false;
    bool lent_ = false;

    std::vector<KdaLayerState> kda_;
    std::vector<int> kda_layer_idx_;
    int n_kda_ = 0;
    std::vector<MlaLayerState> mla_;

    // KDA non-mutating verify + MTP drafter state
    float* rec_q_raw_ = nullptr;
    float* rec_k_raw_ = nullptr;
    float* rec_v_raw_ = nullptr;
    float* rec_k2_ = nullptr;
    float* rec_v2_ = nullptr;
    float* rec_gate_ = nullptr;
    float* rec_beta_ = nullptr;
    float* d_mtp_hid_ = nullptr;
    float* d_mtp_tail_ = nullptr;
    void* d_mtp_kv_ = nullptr;
    float* d_mtp_x_ = nullptr;
    float* d_mtp_norm_ = nullptr;
    float* d_mtp_res_ = nullptr;
    float* d_mtp_emb_ = nullptr;
    float* d_mtp_cat_ = nullptr;
    int32_t* d_mtp_pick_id_ = nullptr;
    float* d_mtp_pick_prob_ = nullptr;
    void* d_mtp_xq2_ = nullptr;
    MtpGpuCache mtp_cache_;
    std::vector<int32_t> h_mtp_ids_;
    int64_t pend_pos_ = 0;
    int pend_T_ = 0;
    std::vector<int32_t> pend_toks_;
    int64_t mtp_tail_pos_ = -1;
    int64_t mtp_kv_committed_ = -1;
    uint8_t* h_mtp_bounce_ = nullptr;
    int64_t rope_delta_ = 0;
    bool vis_shrunk_ = false;
    bool vis_lent_ = false;
    int32_t* d_pos_3d_ = nullptr;
    size_t pos_3d_cap_ = 0;
    int32_t draft_anchor_ = 0;
    int64_t draft_pos_ = 0;
    int draft_req_ = 0;
    ActBufs dec_bufs_;
    ActBufs prompt_bufs_;

    float* d_x_ = nullptr;
    float* d_norm_ = nullptr;
    float* d_res_ = nullptr;
    float* d_q_ = nullptr;
    float* d_k_ = nullptr;
    float* d_v_ = nullptr;
    float* d_q2_ = nullptr;
    float* d_k2_ = nullptr;
    float* d_v2_ = nullptr;
    float* d_f_ = nullptr;
    float* d_g_ = nullptr;
    float* d_kda_out_ = nullptr;
    float* d_beta_raw_ = nullptr;
    float* d_beta_ = nullptr;

    float* d_mla_q_all_ = nullptr;
    float* d_mla_kv_all_ = nullptr;
    float* d_mla_q_nope_ = nullptr;
    float* d_mla_q_nope_abs_ = nullptr;
    float* d_mla_q_pe_ = nullptr;
    float* d_mla_q_full_ = nullptr;
    float* d_mla_ctx_ = nullptr;
    float* d_mla_v_head_ = nullptr;
    float* d_mla_gate_ = nullptr;

    float* d_ff_gate_ = nullptr;
    float* d_ff_up_ = nullptr;
    float* d_ff_act_ = nullptr;
    float* d_shared_ = nullptr;
    float* d_router_logits_ = nullptr;
    int32_t* d_ids_ = nullptr;
    float* d_weights_ = nullptr;
    float* d_routed_ = nullptr;
    float* d_logits_ = nullptr;

    uint16_t* d_w16_ = nullptr;
    uint16_t* d_x16_ = nullptr;
    void* d_xq_ = nullptr;
    void* d_exp_scratch_ = nullptr;
    unsigned long long* d_grp_ptr_ = nullptr;
    int32_t* d_grp_start_ = nullptr;
    int32_t* d_n_groups_ = nullptr;
    int32_t* d_ent_dst_ = nullptr;
    int32_t* d_ent_tok_ = nullptr;

    int32_t* d_picks_ = nullptr;
    int32_t* d_hist_ = nullptr;
    size_t hist_cap_ = 0;
    float* d_bias_ = nullptr;
    float* d_resample_bias_ = nullptr;
    uint32_t* d_mask_ = nullptr;
    bool bias_on_ = false;
    float* d_lp_scratch_ = nullptr;
    float* d_lp_out_ = nullptr;
    void* d_mla_scratch_ = nullptr;
    void* d_mmq_xq_ = nullptr;
    int32_t* d_heads_ids_ = nullptr;
    int32_t* d_heads_bounds_ = nullptr;
    void* d_mmq_dense_xq_ = nullptr;
    int32_t* d_mmq_dense_ids_ = nullptr;
    int32_t* d_mmq_dense_bounds_ = nullptr;
    int last_dense_bounds_rows_ = -1;
    const float* mmq_xq_ptr_ = nullptr;
    int mmq_xq_cols_ = 0;
    int mmq_xq_rows_ = 0;
    int mmq_xq_layout_ = -1;
    prefill::mmq::Context mmq_ctx_;
    std::set<std::pair<int, int>> mmq_loaded_;
    PrefillMoe prefill_moe_;
    ZhaMlaSession zha_;

    int last_window_n_ = 0;
    int history_len_ = 0;
    kernels::SamplerParams sampling_;

    std::vector<float> h_emb_;
    std::vector<int32_t> h_ids_;
    std::vector<unsigned long long> h_grp_ptr_;
    std::vector<int32_t> h_grp_start_;
    std::vector<int32_t> h_ent_dst_;
    std::vector<int32_t> h_ent_tok_;
};

}  // namespace

std::unique_ptr<model::ModelSession> make_session(BailingMoe3Model& model, SessionReserve& reserve, std::string& err) {
    auto s = std::make_unique<BailingMoe3Session>(model);
    if (!s->init(err)) return nullptr;
    reserve.prompt_bytes = s->prompt_bytes();
    reserve.growth_bytes = s->growth_bytes();
    return s;
}

}  // namespace basalt::models::bailingmoe3
