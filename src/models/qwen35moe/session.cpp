// src/models/qwen35moe/session.cpp - Qwen3.6 MoE (qwen35moe) decode, prefill, MTP drafting, Vision, and checkpoints.
#include "models/qwen35moe/session.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/q8_gemm.hpp"
#include "basalt/vision/encoder_cpu.hpp"
#include "basalt/vision/encoder_cuda.hpp"
#include "basalt/vision/mrope_positions.hpp"
#include "basalt/vision/preprocess.hpp"
#include "models/qwen35moe/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <sstream>

namespace basalt::models::qwen35moe {
namespace {

constexpr int kTypeBf16 = 30;

kernels::RopeSpec make_rope_spec(const Geometry& g) { return g.rope; }

void wgemm_q8(const Q8Mat& m, const void* act, int T, float* y, int64_t ld_y,
              const kernels::wgemm::Workspace& ws, cudaStream_t stream,
              kernels::wgemm::Epilogue epi = kernels::wgemm::Epilogue::Store, uint16_t* y16 = nullptr) {
    kernels::wgemm::Call c;
    c.fmt = kernels::wgemm::Format::Q8;
    c.K = m.cols;
    c.n = 1;
    c.epi = epi;
    c.m[0].w = reinterpret_cast<const uint8_t*>(m.codes);
    c.m[0].rows = m.rows;
    c.m[0].scales = reinterpret_cast<const uint8_t*>(m.scales);
    c.m[0].y = y;
    c.m[0].ld_y = ld_y;
    c.m[0].y16 = y16;
    kernels::wgemm::gemm(c, act, T, ws, stream);
}

void wgemm_q8_2(const Q8Mat& m0, float* y0, int64_t ld0, const Q8Mat& m1, float* y1, int64_t ld1,
                const void* act, int T, const kernels::wgemm::Workspace& ws, cudaStream_t stream,
                kernels::wgemm::Epilogue epi = kernels::wgemm::Epilogue::Store, void* act_out = nullptr) {
    kernels::wgemm::Call c;
    c.fmt = kernels::wgemm::Format::Q8;
    c.K = m0.cols;
    c.n = 2;
    c.epi = epi;
    c.act_out = act_out;
    c.m[0].w = reinterpret_cast<const uint8_t*>(m0.codes);
    c.m[0].rows = m0.rows;
    c.m[0].scales = reinterpret_cast<const uint8_t*>(m0.scales);
    c.m[0].y = y0;
    c.m[0].ld_y = ld0;
    c.m[1].w = reinterpret_cast<const uint8_t*>(m1.codes);
    c.m[1].rows = m1.rows;
    c.m[1].scales = reinterpret_cast<const uint8_t*>(m1.scales);
    c.m[1].y = y1;
    c.m[1].ld_y = ld1;
    kernels::wgemm::gemm(c, act, T, ws, stream);
}

void wgemm_q8_3(const Q8Mat& m0, float* y0, int64_t ld0, const Q8Mat& m1, float* y1, int64_t ld1,
                const Q8Mat& m2, float* y2, int64_t ld2, const void* act, int T,
                const kernels::wgemm::Workspace& ws, cudaStream_t stream) {
    kernels::wgemm::Call c;
    c.fmt = kernels::wgemm::Format::Q8;
    c.K = m0.cols;
    c.n = 3;
    c.epi = kernels::wgemm::Epilogue::Store;
    c.m[0] = {reinterpret_cast<const uint8_t*>(m0.codes), m0.rows, nullptr, y0, ld0,
              reinterpret_cast<const uint8_t*>(m0.scales), nullptr, nullptr};
    c.m[1] = {reinterpret_cast<const uint8_t*>(m1.codes), m1.rows, nullptr, y1, ld1,
              reinterpret_cast<const uint8_t*>(m1.scales), nullptr, nullptr};
    c.m[2] = {reinterpret_cast<const uint8_t*>(m2.codes), m2.rows, nullptr, y2, ld2,
              reinterpret_cast<const uint8_t*>(m2.scales), nullptr, nullptr};
    kernels::wgemm::gemm(c, act, T, ws, stream);
}

}  // namespace

Qwen35MoeSession::Qwen35MoeSession(Qwen35MoeModel& m, int id) : model_(m), id_(id) {}

Qwen35MoeSession::~Qwen35MoeSession() {
    const core::OnDevice dev_guard(model_.device());
    if (stream_) cudaStreamSynchronize(stream_);
    if (pf_copy_stream_) cudaStreamSynchronize(pf_copy_stream_);
    if (kv_stage_stream_) cudaStreamSynchronize(kv_stage_stream_);
    dec_graphs_.clear();
    release_prefill_ws();
    for (int i = 0; i < kStageSlots; ++i) {
        if (pf_copied_[i]) cudaEventDestroy(pf_copied_[i]);
        if (pf_used_[i]) cudaEventDestroy(pf_used_[i]);
    }
    if (pf_copy_stream_) cudaStreamDestroy(pf_copy_stream_);
    if (kv_stage_free_) cudaEventDestroy(kv_stage_free_);
    if (kv_stage_ready_) cudaEventDestroy(kv_stage_ready_);
    if (kv_stage_stream_) cudaStreamDestroy(kv_stage_stream_);
    if (pf_bounds_host_) cudaFreeHost(pf_bounds_host_);
    if (pf_grp_bounds_host_) cudaFreeHost(pf_grp_bounds_host_);
    for (void* p : k_far_fp16_h_) if (p) cudaFreeHost(p);
    for (void* p : v_far_fp16_h_) if (p) cudaFreeHost(p);
    for (void* p : k_far_i8_h_) if (p) cudaFreeHost(p);
    for (void* p : v_far_i8_h_) if (p) cudaFreeHost(p);
    for (void* p : ks_far_i8_h_) if (p) cudaFreeHost(p);
    for (void* p : vs_far_i8_h_) if (p) cudaFreeHost(p);
    for (void* p : v_far_q4_h_) if (p) cudaFreeHost(p);
    for (void* p : dev_owned_) cudaFree(p);
    dev_owned_.clear();
    if (stream_) cudaStreamDestroy(stream_);
}

void* Qwen35MoeSession::dev_alloc(size_t bytes, std::string& err, const char* tag) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        cudaGetLastError();
        err = std::string("qwen35moe: out of device memory allocating ") + tag;
        return nullptr;
    }
    dev_owned_.push_back(p);
    return p;
}

bool Qwen35MoeSession::init(std::string& err) {
    const core::OnDevice dev_guard(model_.device());
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "qwen35moe: cudaStreamCreateWithFlags failed";
        return false;
    }

    const Geometry& g = model_.geo();
    const int64_t ctx = model_.context();
    max_win_ = (model_.flags().spec > 1 && model_.mtp().present)
                   ? std::min(model_.flags().spec, kMaxSpec)
                   : 1;

    // 1. KV cache (trunk attention layers only; MTP uses a fixed VRAM sliding window below)
    n_kv_layers_ = model_.n_attn_layers();
    kv_resident_ = model_.kv_resident();
    kv_far_cells_ = model_.kv_far_cells();
    kv_backed_ = 0;
    const int64_t near_elems = kv_resident_ * g.n_kv * g.head_dim;
    const int64_t far_elems = kv_far_cells_ * g.n_kv * g.head_dim;
    const unsigned mapped = cudaHostAllocMapped | cudaHostAllocPortable;
    if (model_.kv_format() == KvFormat::Int8 || model_.kv_format() == KvFormat::K8V4) {
        const bool k8v4 = (model_.kv_format() == KvFormat::K8V4);
        el_k_.resize((size_t) n_kv_layers_);
        el_v_.resize((size_t) n_kv_layers_);
        el_ks_.resize((size_t) n_kv_layers_);
        if (!k8v4) el_vs_.resize((size_t) n_kv_layers_);
        k_i8_.resize((size_t) n_kv_layers_);
        if (!k8v4) v_i8_.resize((size_t) n_kv_layers_);
        else v_q4_.resize((size_t) n_kv_layers_);
        ks_i8_.resize((size_t) n_kv_layers_);
        if (!k8v4) vs_i8_.resize((size_t) n_kv_layers_);
        const size_t cbytes = kernels::kv_code_bytes((size_t) near_elems, false);
        const size_t sbytes = kernels::kv_scale_bytes((size_t) near_elems, false);
        const size_t vq4_bytes = (size_t) kv_resident_ * (size_t) g.n_kv * kQ4RowBytes;
        for (int i = 0; i < n_kv_layers_; ++i) {
            el_k_[i] = std::make_unique<core::ElasticArray>();
            el_v_[i] = std::make_unique<core::ElasticArray>();
            el_ks_[i] = std::make_unique<core::ElasticArray>();
            if (!k8v4) el_vs_[i] = std::make_unique<core::ElasticArray>();
            if (!el_k_[i]->open(cbytes, err, 1) || !el_v_[i]->open(k8v4 ? vq4_bytes : cbytes, err, 1) ||
                !el_ks_[i]->open(sbytes, err, 1) || (!k8v4 && !el_vs_[i]->open(sbytes, err, 1))) {
                return false;
            }
            k_i8_[i] = reinterpret_cast<int8_t*>(el_k_[i]->data());
            if (!k8v4) v_i8_[i] = reinterpret_cast<int8_t*>(el_v_[i]->data());
            else v_q4_[i] = reinterpret_cast<uint8_t*>(el_v_[i]->data());
            ks_i8_[i] = reinterpret_cast<uint16_t*>(el_ks_[i]->data());
            if (!k8v4) vs_i8_[i] = reinterpret_cast<uint16_t*>(el_vs_[i]->data());
            kv_bytes_total_ += cbytes + sbytes + (k8v4 ? vq4_bytes : (cbytes + sbytes));
        }
        if (kv_far_cells_ > 0) {
            k_far_i8_h_.assign((size_t) n_kv_layers_, nullptr);
            ks_far_i8_h_.assign((size_t) n_kv_layers_, nullptr);
            k_far_i8_d_.assign((size_t) n_kv_layers_, nullptr);
            ks_far_i8_d_.assign((size_t) n_kv_layers_, nullptr);
            if (!k8v4) {
                v_far_i8_h_.assign((size_t) n_kv_layers_, nullptr);
                vs_far_i8_h_.assign((size_t) n_kv_layers_, nullptr);
                v_far_i8_d_.assign((size_t) n_kv_layers_, nullptr);
                vs_far_i8_d_.assign((size_t) n_kv_layers_, nullptr);
            } else {
                v_far_q4_h_.assign((size_t) n_kv_layers_, nullptr);
                v_far_q4_d_.assign((size_t) n_kv_layers_, nullptr);
            }
            const size_t fcbytes = kernels::kv_code_bytes((size_t) far_elems, false);
            const size_t fsbytes = kernels::kv_scale_bytes((size_t) far_elems, false);
            const size_t fvq4_bytes = (size_t) kv_far_cells_ * (size_t) g.n_kv * kQ4RowBytes;
            for (int i = 0; i < n_kv_layers_; ++i) {
                if (cudaHostAlloc((void**) &k_far_i8_h_[i], fcbytes, mapped) != cudaSuccess ||
                    cudaHostAlloc((void**) &ks_far_i8_h_[i], fsbytes, mapped) != cudaSuccess ||
                    cudaHostGetDevicePointer((void**) &k_far_i8_d_[i], k_far_i8_h_[i], 0) != cudaSuccess ||
                    cudaHostGetDevicePointer((void**) &ks_far_i8_d_[i], ks_far_i8_h_[i], 0) != cudaSuccess ||
                    (!k8v4 && (cudaHostAlloc((void**) &v_far_i8_h_[i], fcbytes, mapped) != cudaSuccess ||
                               cudaHostAlloc((void**) &vs_far_i8_h_[i], fsbytes, mapped) != cudaSuccess ||
                               cudaHostGetDevicePointer((void**) &v_far_i8_d_[i], v_far_i8_h_[i], 0) != cudaSuccess ||
                               cudaHostGetDevicePointer((void**) &vs_far_i8_d_[i], vs_far_i8_h_[i], 0) != cudaSuccess)) ||
                    (k8v4 && (cudaHostAlloc((void**) &v_far_q4_h_[i], fvq4_bytes, mapped) != cudaSuccess ||
                              cudaHostGetDevicePointer((void**) &v_far_q4_d_[i], v_far_q4_h_[i], 0) != cudaSuccess))) {
                    cudaGetLastError();
                    err = "qwen35moe: cannot allocate pinned host RAM for far KV cache";
                    return false;
                }
            }
            if (model_.zha_enabled()) {
                const int n_trunk = model_.n_attn_layers();
                zha_max_far_pages_ = (int) std::max<int64_t>(1, (kv_far_cells_ + kZhaPage - 1) / kZhaPage);
                zha_layers_.resize((size_t) n_trunk);
                const size_t sum_bytes = (size_t) g.n_kv * (size_t) zha_max_far_pages_ * kZhaHeadDim * sizeof(uint16_t);
                const size_t pool_elems = (size_t) g.n_kv * (size_t) kZhaPoolPages * kZhaPage * kZhaHeadDim;
                const size_t p_cbytes = kernels::kv_code_bytes(pool_elems, false);
                const size_t p_sbytes = kernels::kv_scale_bytes(pool_elems, false);
                const size_t p_vq4_bytes = (size_t) g.n_kv * (size_t) kZhaPoolPages * kZhaPage * kQ4RowBytes;
                for (int i = 0; i < n_trunk; ++i) {
                    ZhaLayer& zl = zha_layers_[(size_t) i];
                    zl.k_min = reinterpret_cast<uint16_t*>(dev_alloc(sum_bytes, err, "zha k_min"));
                    zl.k_max = reinterpret_cast<uint16_t*>(dev_alloc(sum_bytes, err, "zha k_max"));
                    zl.pool.k = reinterpret_cast<int8_t*>(dev_alloc(p_cbytes, err, "zha pool k"));
                    zl.pool.ks = reinterpret_cast<uint16_t*>(dev_alloc(p_sbytes, err, "zha pool ks"));
                    if (!k8v4) {
                        zl.pool.v = reinterpret_cast<int8_t*>(dev_alloc(p_cbytes, err, "zha pool v"));
                        zl.pool.vs = reinterpret_cast<uint16_t*>(dev_alloc(p_sbytes, err, "zha pool vs"));
                    } else {
                        zl.pool_vq4 = reinterpret_cast<uint8_t*>(dev_alloc(p_vq4_bytes, err, "zha pool vq4"));
                    }
                    zl.owner = reinterpret_cast<int32_t*>(dev_alloc((size_t) g.n_kv * kZhaPoolPages * sizeof(int32_t), err, "zha owner"));
                    zl.stamp = reinterpret_cast<int32_t*>(dev_alloc((size_t) g.n_kv * kZhaPoolPages * sizeof(int32_t), err, "zha stamp"));
                    zl.pmap = reinterpret_cast<int32_t*>(dev_alloc((size_t) g.n_kv * (size_t) zha_max_far_pages_ * sizeof(int32_t), err, "zha pmap"));
                    zl.clock_dev = reinterpret_cast<int32_t*>(dev_alloc((size_t) g.n_kv * sizeof(int32_t), err, "zha clock"));
                    zl.built_dev = reinterpret_cast<int32_t*>(dev_alloc(sizeof(int32_t), err, "zha built"));
                    if (!zl.k_min || !zl.k_max || !zl.pool.k || !zl.pool.ks ||
                        (!k8v4 && (!zl.pool.v || !zl.pool.vs)) || (k8v4 && !zl.pool_vq4) ||
                        !zl.owner || !zl.stamp || !zl.pmap || !zl.clock_dev || !zl.built_dev) {
                        return false;
                    }
                    zha_cache_clear(zl, g.n_kv, zha_max_far_pages_, kZhaPoolPages, true, stream_);
                }
                zha_work_.scores = reinterpret_cast<float*>(dev_alloc((size_t) max_win_ * g.n_head * zha_max_far_pages_ * sizeof(float), err, "zha scores"));
                zha_work_.sel_pages = reinterpret_cast<int32_t*>(dev_alloc((size_t) max_win_ * g.n_head * kZhaDefaultTopK * sizeof(int32_t), err, "zha sel_pages"));
                zha_work_.sel_counts = reinterpret_cast<int32_t*>(dev_alloc((size_t) max_win_ * g.n_head * sizeof(int32_t), err, "zha sel_counts"));
                zha_work_.unique_pages = reinterpret_cast<int32_t*>(dev_alloc((size_t) g.n_kv * zha_max_far_pages_ * sizeof(int32_t), err, "zha unique_pages"));
                zha_work_.unique_count = reinterpret_cast<int32_t*>(dev_alloc((size_t) g.n_kv * sizeof(int32_t), err, "zha unique_count"));
                zha_work_.miss_pages = reinterpret_cast<int32_t*>(dev_alloc((size_t) g.n_kv * kZhaPoolPages * sizeof(int32_t), err, "zha miss_pages"));
                zha_work_.miss_slots = reinterpret_cast<int32_t*>(dev_alloc((size_t) g.n_kv * kZhaPoolPages * sizeof(int32_t), err, "zha miss_slots"));
                zha_work_.miss_count = reinterpret_cast<int32_t*>(dev_alloc((size_t) g.n_kv * sizeof(int32_t), err, "zha miss_count"));
                zha_work_.page_seen = reinterpret_cast<uint32_t*>(dev_alloc((size_t) g.n_kv * zha_max_far_pages_ * sizeof(uint32_t), err, "zha page_seen"));
                zha_work_.part = reinterpret_cast<float*>(dev_alloc((size_t) max_win_ * g.n_head * kZhaSplits * (kZhaHeadDim + 2) * sizeof(float), err, "zha part"));
                if (!zha_work_.scores || !zha_work_.sel_pages || !zha_work_.sel_counts || !zha_work_.unique_pages ||
                    !zha_work_.unique_count || !zha_work_.miss_pages || !zha_work_.miss_slots ||
                    !zha_work_.miss_count || !zha_work_.page_seen || !zha_work_.part) {
                    return false;
                }
            }
        }
        if (k8v4 && !zha_work_.part) {
            zha_work_.part = reinterpret_cast<float*>(
                dev_alloc((size_t) max_win_ * g.n_head * kZhaSplits * (kZhaHeadDim + 2) * sizeof(float), err,
                          "k8v4 part"));
            if (!zha_work_.part) return false;
        }
    } else {
        el_k_.resize((size_t) n_kv_layers_);
        el_v_.resize((size_t) n_kv_layers_);
        k_fp16_.resize((size_t) n_kv_layers_);
        v_fp16_.resize((size_t) n_kv_layers_);
        const size_t bytes = (size_t) near_elems * sizeof(uint16_t);
        for (int i = 0; i < n_kv_layers_; ++i) {
            el_k_[i] = std::make_unique<core::ElasticArray>();
            el_v_[i] = std::make_unique<core::ElasticArray>();
            if (!el_k_[i]->open(bytes, err, 1) || !el_v_[i]->open(bytes, err, 1)) return false;
            k_fp16_[i] = reinterpret_cast<uint16_t*>(el_k_[i]->data());
            v_fp16_[i] = reinterpret_cast<uint16_t*>(el_v_[i]->data());
            kv_bytes_total_ += 2 * bytes;
        }
        if (kv_far_cells_ > 0) {
            k_far_fp16_h_.assign((size_t) n_kv_layers_, nullptr);
            v_far_fp16_h_.assign((size_t) n_kv_layers_, nullptr);
            k_far_fp16_d_.assign((size_t) n_kv_layers_, nullptr);
            v_far_fp16_d_.assign((size_t) n_kv_layers_, nullptr);
            const size_t fbytes = (size_t) far_elems * sizeof(uint16_t);
            for (int i = 0; i < n_kv_layers_; ++i) {
                if (cudaHostAlloc((void**) &k_far_fp16_h_[i], fbytes, mapped) != cudaSuccess ||
                    cudaHostAlloc((void**) &v_far_fp16_h_[i], fbytes, mapped) != cudaSuccess ||
                    cudaHostGetDevicePointer((void**) &k_far_fp16_d_[i], k_far_fp16_h_[i], 0) != cudaSuccess ||
                    cudaHostGetDevicePointer((void**) &v_far_fp16_d_[i], v_far_fp16_h_[i], 0) != cudaSuccess) {
                    cudaGetLastError();
                    err = "qwen35moe: cannot allocate pinned host RAM for far fp16 KV cache";
                    return false;
                }
            }
        }
    }
    if (model_.mtp().present) {
        const size_t mtp_elems = (size_t) kMtpCap * g.n_kv * g.head_dim;
        if (model_.kv_format() == KvFormat::Int8 || model_.kv_format() == KvFormat::K8V4) {
            const size_t mc = kernels::kv_code_bytes(mtp_elems, false);
            const size_t ms = kernels::kv_scale_bytes(mtp_elems, false);
            mtp_k_i8_ = reinterpret_cast<int8_t*>(dev_alloc(mc, err, "mtp k_i8"));
            mtp_v_i8_ = reinterpret_cast<int8_t*>(dev_alloc(mc, err, "mtp v_i8"));
            mtp_ks_i8_ = reinterpret_cast<uint16_t*>(dev_alloc(ms, err, "mtp ks_i8"));
            mtp_vs_i8_ = reinterpret_cast<uint16_t*>(dev_alloc(ms, err, "mtp vs_i8"));
            if (!mtp_k_i8_ || !mtp_v_i8_ || !mtp_ks_i8_ || !mtp_vs_i8_) return false;
            kv_bytes_total_ += 2 * (mc + ms);
        } else {
            const size_t mb = mtp_elems * sizeof(uint16_t);
            mtp_k_fp16_ = reinterpret_cast<uint16_t*>(dev_alloc(mb, err, "mtp k_fp16"));
            mtp_v_fp16_ = reinterpret_cast<uint16_t*>(dev_alloc(mb, err, "mtp v_fp16"));
            if (!mtp_k_fp16_ || !mtp_v_fp16_) return false;
            kv_bytes_total_ += 2 * mb;
        }
        mtp_kv_lo_ = -1;
    }
    if (kv_far_cells_ > 0) {
        if (cudaStreamCreateWithFlags(&kv_stage_stream_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&kv_stage_free_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&kv_stage_ready_, cudaEventDisableTiming) != cudaSuccess) {
            err = "qwen35moe: cannot create KV staging stream/events";
            return false;
        }
    }
    if (cudaStreamCreateWithFlags(&pf_copy_stream_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "qwen35moe: cannot create prefill copy stream";
        return false;
    }
    for (int i = 0; i < kStageSlots; ++i) {
        if (cudaEventCreateWithFlags(&pf_copied_[i], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&pf_used_[i], cudaEventDisableTiming) != cudaSuccess) {
            err = "qwen35moe: cannot create prefill staging events";
            return false;
        }
    }
    const size_t max_grp_bounds = (size_t) (g.n_expert + 1) +
                                  (size_t) ((g.n_expert + kMmqGroup - 1) / kMmqGroup) * (size_t) (kMmqGroup + 1);
    if (cudaHostAlloc((void**) &pf_bounds_host_, (size_t) (g.n_expert + 1) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &pf_grp_bounds_host_, max_grp_bounds * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        err = "qwen35moe: cannot allocate pinned prefill bounds";
        return false;
    }

    // 2. GDN state + conv history
    const int64_t C = g.gdn_conv_channels();
    const int64_t V = g.gdn_value_dim();
    const int64_t Q = (int64_t) g.n_head * g.head_dim;
    const int64_t KV = (int64_t) g.n_kv * g.head_dim;
    gdn_state_stride_ = (size_t) g.gdn_state * g.gdn_v_heads * g.gdn_state + (size_t) C * 3;
    gdn_state_bytes_ = (size_t) model_.n_gdn_layers() * gdn_state_stride_ * sizeof(float);
    if (!(gdn_state_ = (float*) dev_alloc(gdn_state_bytes_, err, "gdn_state"))) return false;
    cudaMemsetAsync(gdn_state_, 0, gdn_state_bytes_, stream_);

    // GDN commit staging
    commit_h_stride_ = (size_t) max_win_ * (size_t) C;
    commit_gb_stride_ = (size_t) max_win_ * (size_t) g.gdn_v_heads;
    if (!(commit_h_ = (float*) dev_alloc((size_t) model_.n_gdn_layers() * commit_h_stride_ * sizeof(float), err, "commit_h")) ||
        !(commit_qkv_ = (float*) dev_alloc((size_t) model_.n_gdn_layers() * commit_h_stride_ * sizeof(float), err, "commit_qkv")) ||
        !(commit_gate_ = (float*) dev_alloc((size_t) model_.n_gdn_layers() * commit_gb_stride_ * sizeof(float), err, "commit_gate")) ||
        !(commit_beta_ = (float*) dev_alloc((size_t) model_.n_gdn_layers() * commit_gb_stride_ * sizeof(float), err, "commit_beta")) ||
        !(commit_keep_dev_ = (int32_t*) dev_alloc(sizeof(int32_t), err, "commit_keep"))) {
        return false;
    }

    // 3. wgemm workspace sized for max_win_ across all Q8Mat shapes
    size_t max_pf = 0, max_tk = 0;
    auto check_ws = [&](int64_t K, int64_t rows0, int64_t rows1 = 0, int64_t rows2 = 0) {
        kernels::wgemm::Call c;
        c.fmt = kernels::wgemm::Format::Q8;
        c.K = K;
        c.n = 1 + (rows1 > 0 ? 1 : 0) + (rows2 > 0 ? 1 : 0);
        c.m[0].rows = rows0;
        c.m[1].rows = rows1;
        c.m[2].rows = rows2;
        size_t pf = 0, tk = 0;
        kernels::wgemm::workspace_need(c, pf, tk);
        max_pf = std::max(max_pf, pf);
        max_tk = std::max(max_tk, tk);
    };
    check_ws(g.n_embd, C, V);
    check_ws(V, g.n_embd);
    check_ws(g.n_embd, 2 * Q, KV, KV);
    check_ws(Q, g.n_embd);
    check_ws(g.n_embd, g.n_ff_shexp, g.n_ff_shexp);
    check_ws(g.n_ff_shexp, g.n_embd);
    check_ws(g.n_embd, g.n_vocab);
    if (model_.mtp().present) check_ws(2 * g.n_embd, g.n_embd);
    wgemm_ws_.partial_floats = max_pf;
    wgemm_ws_.tickets_n = max_tk;
    if (!(wgemm_ws_.partial = (float*) dev_alloc(max_pf * sizeof(float), err, "wgemm_partial")) ||
        !(wgemm_ws_.tickets = (int32_t*) dev_alloc(max_tk * sizeof(int32_t), err, "wgemm_tickets"))) {
        return false;
    }
    cudaMemsetAsync(wgemm_ws_.tickets, 0, max_tk * sizeof(int32_t), stream_);

    const size_t max_act_bytes = std::max<size_t>(
        kernels::wgemm::act_bytes(std::max<int64_t>({g.n_embd * 2, V, Q, g.n_ff_shexp})),
        (size_t) max_win_ * (size_t) std::max<int64_t>({g.n_embd * 2, V, Q, g.n_ff_shexp}) * sizeof(uint16_t));
    if (!(act_pack_ = dev_alloc(max_act_bytes, err, "act_pack"))) return false;

    // 4. Decode scratch
    gqa_scratch_floats_ = kernels::gqa_decode_scratch_floats(ctx, max_win_, g.n_head, g.head_dim);
    const size_t yq_bytes = std::max(
        kernels::native_q8_1_bytes((int) V, max_win_),
        kernels::native_q8_1_bytes((int) g.n_embd, max_win_));
    const int max_pairs = max_win_ * g.n_used;
    size_t moe_scr_bytes = kernels::native_expert_scratch_bytes(max_pairs, g.n_ff_exp);

    if (!(tok_dev_ = (int32_t*) dev_alloc((size_t) max_win_ * sizeof(int32_t), err, "tok_dev")) ||
        !(pos_dev_ = (int32_t*) dev_alloc((size_t) max_win_ * 3 * sizeof(int32_t), err, "pos_dev")) ||
        !(dec_cell0_dev_ = (int32_t*) dev_alloc(sizeof(int32_t), err, "dec_cell0_dev")) ||
        !(x_ = (float*) dev_alloc((size_t) max_win_ * g.n_embd * sizeof(float), err, "x")) ||
        !(x_norm_ = (float*) dev_alloc((size_t) max_win_ * g.n_embd * sizeof(float), err, "x_norm")) ||
        !(q_full_ = (float*) dev_alloc((size_t) max_win_ * 2 * Q * sizeof(float), err, "q_full")) ||
        !(q_rot_ = (float*) dev_alloc((size_t) max_win_ * Q * sizeof(float), err, "q_rot")) ||
        !(k_proj_ = (float*) dev_alloc((size_t) max_win_ * KV * sizeof(float), err, "k_proj")) ||
        !(v_proj_ = (float*) dev_alloc((size_t) max_win_ * KV * sizeof(float), err, "v_proj")) ||
        !(attn_out_ = (float*) dev_alloc((size_t) max_win_ * Q * sizeof(float), err, "attn_out")) ||
        !(attn_gated_ = (float*) dev_alloc((size_t) max_win_ * Q * sizeof(float), err, "attn_gated")) ||
        !(gqa_scratch_ = (float*) dev_alloc(gqa_scratch_floats_ * sizeof(float), err, "gqa_scratch")) ||
        !(gdn_o_ = (float*) dev_alloc((size_t) max_win_ * V * sizeof(float), err, "gdn_o")) ||
        !(gdn_y_ = (float*) dev_alloc((size_t) max_win_ * V * sizeof(float), err, "gdn_y")) ||
        !(yq_scratch_ = dev_alloc(yq_bytes, err, "yq_scratch")) ||
        !(router_logits_ = (float*) dev_alloc((size_t) max_win_ * g.n_expert * sizeof(float), err, "router_logits")) ||
        !(router_ids_ = (int32_t*) dev_alloc((size_t) max_pairs * sizeof(int32_t), err, "router_ids")) ||
        !(router_weights_ = (float*) dev_alloc((size_t) max_pairs * sizeof(float), err, "router_weights")) ||
        !(shexp_gate_ = (float*) dev_alloc((size_t) max_win_ * sizeof(float), err, "shexp_gate")) ||
        !(shexp_g_ = (float*) dev_alloc((size_t) max_win_ * g.n_ff_shexp * sizeof(float), err, "shexp_g")) ||
        !(shexp_u_ = (float*) dev_alloc((size_t) max_win_ * g.n_ff_shexp * sizeof(float), err, "shexp_u")) ||
        !(shexp_h_ = (float*) dev_alloc((size_t) max_win_ * g.n_ff_shexp * sizeof(float), err, "shexp_h")) ||
        !(shexp_out_ = (float*) dev_alloc((size_t) max_win_ * g.n_embd * sizeof(float), err, "shexp_out")) ||
        !(moe_out_ = (float*) dev_alloc((size_t) max_pairs * g.n_embd * sizeof(float), err, "moe_out")) ||
        !(moe_scratch_ = dev_alloc(moe_scr_bytes, err, "moe_scratch")) ||
        !(moe_ptr_ = (unsigned long long*) dev_alloc((size_t) max_pairs * sizeof(unsigned long long), err, "moe_ptr")) ||
        !(moe_start_ = (int32_t*) dev_alloc((size_t) (max_pairs + 2) * sizeof(int32_t), err, "moe_start")) ||
        !(moe_ngroups_ = (int32_t*) dev_alloc(sizeof(int32_t), err, "moe_ngroups")) ||
        !(moe_dst_ = (int32_t*) dev_alloc((size_t) max_pairs * sizeof(int32_t), err, "moe_dst")) ||
        !(moe_tok_ = (int32_t*) dev_alloc((size_t) max_pairs * sizeof(int32_t), err, "moe_tok")) ||
        !(logits_ = (float*) dev_alloc((size_t) max_win_ * g.n_vocab * sizeof(float), err, "logits")) ||
        !(pick_dev_ = (int32_t*) dev_alloc((size_t) max_win_ * sizeof(int32_t), err, "pick_dev"))) {
        return false;
    }

    // 5. MTP scratch
    if (model_.mtp().present) {
        if (!(h_last_ = (float*) dev_alloc((size_t) g.n_embd * sizeof(float), err, "h_last")) ||
            !(h_win_ = (float*) dev_alloc((size_t) max_win_ * g.n_embd * sizeof(float), err, "h_win")) ||
            !(mtp_eh_in_ = (float*) dev_alloc((size_t) max_win_ * 2 * g.n_embd * sizeof(float), err, "mtp_eh_in")) ||
            !(mtp_hid_ = (float*) dev_alloc((size_t) g.n_embd * sizeof(float), err, "mtp_hid")) ||
            !(mtp_tok_dev_ = (int32_t*) dev_alloc(sizeof(int32_t), err, "mtp_tok_dev")) ||
            !(mtp_logits_ = (float*) dev_alloc((size_t) g.n_vocab * sizeof(float), err, "mtp_logits")) ||
            !(mtp_pick_dev_ = (int32_t*) dev_alloc(sizeof(int32_t), err, "mtp_pick_dev")) ||
            !(mtp_tab_dev_ = (unsigned long long*) dev_alloc((size_t) g.n_expert * sizeof(unsigned long long), err,
                                                             "mtp_tab_dev")) ||
            !(mtp_prev_tok_ = (int32_t*) dev_alloc((size_t) max_win_ * sizeof(int32_t), err, "mtp_prev_tok"))) {
            return false;
        }
        std::vector<unsigned long long> mtp_tab((size_t) g.n_expert);
        for (int e = 0; e < g.n_expert; ++e) {
            mtp_tab[(size_t) e] = (unsigned long long) (model_.mtp().experts_dev + (size_t) e * model_.mtp().layer.expert_stride);
        }
        cudaMemcpyAsync(mtp_tab_dev_, mtp_tab.data(), (size_t) g.n_expert * sizeof(unsigned long long),
                        cudaMemcpyHostToDevice, stream_);
        cudaMemsetAsync(h_last_, 0, (size_t) g.n_embd * sizeof(float), stream_);
    }

    return cudaStreamSynchronize(stream_) == cudaSuccess;
}

model::Result Qwen35MoeSession::prepare() {
    if (model_.experts()) {
        std::string err;
        // ExpertTier already warms up during Model::attach()
    }
    return {};
}

void Qwen35MoeSession::reset_if_pos0(int64_t pos) {
    if (pos != 0) return;
    const core::OnDevice dev_guard(model_.device());
    rope_delta_ = 0;
    h_last_valid_ = false;
    h_last_pos_ = -1;
    mtp_kv_lo_ = -1;
    if (gdn_state_ && gdn_state_bytes_ > 0) {
        cudaMemsetAsync(gdn_state_, 0, gdn_state_bytes_, stream_);
    }
    if (kv_backed_ > 0) {
        if (stream_) cudaStreamSynchronize(stream_);
        for (auto& a : el_k_) if (a) a->trim(0);
        for (auto& a : el_v_) if (a) a->trim(0);
        for (auto& a : el_ks_) if (a) a->trim(0);
        for (auto& a : el_vs_) if (a) a->trim(0);
        kv_backed_ = 0;
    }
    if (zha_active()) {
        const Geometry& g = model_.geo();
        for (auto& zl : zha_layers_) {
            zha_cache_clear(zl, g.n_kv, zha_max_far_pages_, kZhaPoolPages, true, stream_);
        }
        zha_committed_pos_ = 0;
    }
}

bool Qwen35MoeSession::ensure_kv(int64_t cells, std::string& err) {
    const int64_t want = std::min(cells, kv_resident_);
    if (want <= kv_backed_) return true;
    const Geometry& g = model_.geo();
    const int64_t elems = want * g.n_kv * g.head_dim;
    if (model_.kv_format() == KvFormat::Int8 || model_.kv_format() == KvFormat::K8V4) {
        const bool k8v4 = (model_.kv_format() == KvFormat::K8V4);
        const uint64_t cb = kernels::kv_code_bytes((size_t) elems, false);
        const uint64_t sb = kernels::kv_scale_bytes((size_t) elems, false);
        const uint64_t vb = k8v4 ? ((uint64_t) want * (uint64_t) g.n_kv * kQ4RowBytes) : cb;
        for (int i = 0; i < n_kv_layers_; ++i) {
            if (!el_k_[(size_t) i]->ensure(cb, 0, err) ||
                !el_v_[(size_t) i]->ensure(vb, 0, err) ||
                !el_ks_[(size_t) i]->ensure(sb, 0, err) ||
                (!k8v4 && !el_vs_[(size_t) i]->ensure(sb, 0, err))) {
                return false;
            }
        }
    } else {
        const uint64_t b = (uint64_t) elems * sizeof(uint16_t);
        for (int i = 0; i < n_kv_layers_; ++i) {
            if (!el_k_[(size_t) i]->ensure(b, 0, err) || !el_v_[(size_t) i]->ensure(b, 0, err)) return false;
        }
    }
    kv_backed_ = want;
    return true;
}

kernels::KvInt8 Qwen35MoeSession::kv_int8_layer(int attn_idx) const {
    kernels::KvInt8 q8;
    if (model_.kv_format() == KvFormat::Int8 || model_.kv_format() == KvFormat::K8V4) {
        q8.k = k_i8_[(size_t) attn_idx];
        q8.ks = ks_i8_[(size_t) attn_idx];
        if (model_.kv_format() == KvFormat::Int8) {
            q8.v = v_i8_[(size_t) attn_idx];
            q8.vs = vs_i8_[(size_t) attn_idx];
        }
    }
    return q8;
}

kernels::KvFar Qwen35MoeSession::kv_far_layer(int attn_idx) const {
    kernels::KvFar far;
    if (kv_far_cells_ <= 0) return far;
    far.at = kv_resident_;
    if (model_.kv_format() == KvFormat::Int8 || model_.kv_format() == KvFormat::K8V4) {
        far.q8.k = k_far_i8_d_[(size_t) attn_idx];
        far.q8.ks = ks_far_i8_d_[(size_t) attn_idx];
        if (model_.kv_format() == KvFormat::Int8) {
            far.q8.v = v_far_i8_d_[(size_t) attn_idx];
            far.q8.vs = vs_far_i8_d_[(size_t) attn_idx];
        }
    } else {
        far.k = k_far_fp16_d_[(size_t) attn_idx];
        far.v = v_far_fp16_d_[(size_t) attn_idx];
    }
    return far;
}

kernels::KvFar Qwen35MoeSession::kv_far_host(int attn_idx) const {
    kernels::KvFar far;
    if (kv_far_cells_ <= 0) return far;
    far.at = kv_resident_;
    if (model_.kv_format() == KvFormat::Int8 || model_.kv_format() == KvFormat::K8V4) {
        far.q8.k = k_far_i8_h_[(size_t) attn_idx];
        far.q8.ks = ks_far_i8_h_[(size_t) attn_idx];
        if (model_.kv_format() == KvFormat::Int8) {
            far.q8.v = v_far_i8_h_[(size_t) attn_idx];
            far.q8.vs = vs_far_i8_h_[(size_t) attn_idx];
        }
    } else {
        far.k = k_far_fp16_h_[(size_t) attn_idx];
        far.v = v_far_fp16_h_[(size_t) attn_idx];
    }
    return far;
}

void Qwen35MoeSession::stage_kv_rows(const kernels::KvFar& far_host, int64_t r0, int64_t r1, cudaStream_t s) {
    if (r1 <= r0) return;
    const Geometry& g = model_.geo();
    const size_t row = (size_t) g.n_kv * g.head_dim;
    const size_t o = (size_t) r0 * row;
    const size_t n = (size_t) (r1 - r0) * row;
    if (far_host.q8.k) {
        cudaMemcpyAsync(pf_kv_far_stage_.q8.k + o, far_host.q8.k + o, n, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(pf_kv_far_stage_.q8.ks + o / 64, far_host.q8.ks + o / 64, n / 64 * 2, cudaMemcpyHostToDevice, s);
        if (far_host.q8.v) {
            cudaMemcpyAsync(pf_kv_far_stage_.q8.v + o, far_host.q8.v + o, n, cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(pf_kv_far_stage_.q8.vs + o / 64, far_host.q8.vs + o / 64, n / 64 * 2, cudaMemcpyHostToDevice, s);
        }
    } else {
        cudaMemcpyAsync(pf_kv_far_stage_.k + o, far_host.k + o, n * 2, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(pf_kv_far_stage_.v + o, far_host.v + o, n * 2, cudaMemcpyHostToDevice, s);
    }
}

void Qwen35MoeSession::stage_kv_prefetch(int attn_idx, int64_t pos) {
    if (kv_far_cells_ <= 0 || pos <= kv_resident_ || attn_idx < 0 || attn_idx >= model_.n_attn_layers()) return;
    cudaEventRecord(kv_stage_free_, stream_);
    cudaStreamWaitEvent(kv_stage_stream_, kv_stage_free_, 0);
    stage_kv_rows(kv_far_host(attn_idx), 0, pos - kv_resident_, kv_stage_stream_);
    cudaEventRecord(kv_stage_ready_, kv_stage_stream_);
}

kernels::KvFar Qwen35MoeSession::stage_kv_far(int attn_idx, int64_t pos, int T) {
    const kernels::KvFar far = kv_far_layer(attn_idx);
    if (kv_far_cells_ <= 0 || pos + T <= kv_resident_) return far;
    if (pos > kv_resident_) cudaStreamWaitEvent(stream_, kv_stage_ready_, 0);
    stage_kv_rows(kv_far_host(attn_idx), std::max<int64_t>(0, pos - kv_resident_), pos + T - kv_resident_, stream_);
    return pf_kv_far_stage_;
}

int Qwen35MoeSession::max_window() const { return max_win_; }
int Qwen35MoeSession::max_verify_window() const { return max_win_; }

model::Result Qwen35MoeSession::forward_decode_trunk(const int32_t* tokens_host, int n_tok, int64_t pos0,
                                                     bool save_commit) {
    const core::OnDevice dev_guard(model_.device());
    const Geometry& g = model_.geo();
    const kernels::RopeSpec rope = make_rope_spec(g);

    std::vector<int32_t> pos3((size_t) n_tok * 3);
    for (int t = 0; t < n_tok; ++t) {
        const int32_t p = (int32_t) (pos0 + t + rope_delta_);
        pos3[(size_t) t * 3 + 0] = p;
        pos3[(size_t) t * 3 + 1] = p;
        pos3[(size_t) t * 3 + 2] = p;
    }
    cudaMemcpyAsync(tok_dev_, tokens_host, (size_t) n_tok * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(pos_dev_, pos3.data(), (size_t) n_tok * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    const int32_t cell0_i32 = (int32_t) pos0;
    cudaMemcpyAsync(dec_cell0_dev_, &cell0_i32, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    if (!save_commit) {
        cudaMemcpyAsync(commit_keep_dev_, &n_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    }

    const int64_t C = g.gdn_conv_channels();
    const int64_t V = g.gdn_value_dim();
    const int64_t Q = (int64_t) g.n_head * g.head_dim;

    std::string err;
    if (!ensure_kv(pos0 + n_tok, err)) return {model::Status::Error, err};
    if (zha_active() && pos0 < zha_committed_pos_) {
        const int from_page = (int) (std::max<int64_t>(0, pos0 - kv_resident_) / kZhaPage);
        for (auto& zl : zha_layers_) {
            zha_invalidate_pages(zl, from_page, g.n_kv, zha_max_far_pages_, kZhaPoolPages, stream_);
        }
        zha_committed_pos_ = pos0;
    }
    if (!model_.experts()->begin_window(stream_, err)) return {model::Status::Error, err};
    if (model_.tier()->route_lossy()) model_.tier()->publish_held(stream_);

    const int64_t need_cells = pos0 + n_tok;
    static constexpr int64_t kBuckets[] = {4096, 16384, 32768, 65536, 131072};
    int64_t max_cells_bucket = model_.context();
    uint32_t bucket_idx = 5;
    for (uint32_t bi = 0; bi < 5; ++bi) {
        if (need_cells <= kBuckets[bi] && kBuckets[bi] <= model_.context()) {
            max_cells_bucket = kBuckets[bi];
            bucket_idx = bi;
            break;
        }
    }
    const bool use_zha = zha_active() && pos0 > kv_resident_ + kZhaPage;
    const uint32_t graph_key =
        (bucket_idx << 5) | ((uint32_t) n_tok << 1) | (save_commit ? 1u : 0u) | (use_zha ? (1u << 10) : 0u);

    auto launch_body = [&]() {
        kernels::iq_embed_rows(kTypeBf16, model_.embedding(), (size_t) g.n_embd * 2, tok_dev_, n_tok, g.n_embd, x_,
                               stream_);

        for (int il = 0; il < g.n_layers; ++il) {
            const LayerWeights& lw = model_.layer(il);
            kernels::wgemm::norm_pack(x_, lw.attn_norm, g.eps, g.n_embd, n_tok, act_pack_, x_norm_, stream_);

            if (lw.recurrent) {
                const int g_idx = model_.gdn_slot(il);
                float* st = gdn_state_ + (size_t) g_idx * gdn_state_stride_;
                float* h_buf = commit_h_ + (size_t) g_idx * commit_h_stride_;
                float* qkv_buf = commit_qkv_ + (size_t) g_idx * commit_h_stride_;
                float* gate_buf = commit_gate_ + (size_t) g_idx * commit_gb_stride_;
                float* beta_buf = commit_beta_ + (size_t) g_idx * commit_gb_stride_;

                wgemm_q8_2(lw.qkv, qkv_buf, C, lw.gate_z, gdn_y_, V, act_pack_, n_tok, wgemm_ws_, stream_);

                kernels::DecRecArgs a;
                a.state = st;
                a.qkv = qkv_buf;
                a.conv_w = lw.ssm_conv1d;
                a.x = x_norm_;
                a.w_alpha = lw.ssm_alpha;
                a.w_beta = lw.ssm_beta;
                a.dt = lw.ssm_dt;
                a.ssm_a = lw.ssm_a;
                a.z = gdn_y_;
                a.gamma = lw.ssm_norm;
                a.h = h_buf;
                a.gate = gate_buf;
                a.beta = beta_buf;
                a.o = gdn_o_;
                a.y = nullptr;
                a.y16 = reinterpret_cast<uint16_t*>(act_pack_);
                a.yq = yq_scratch_;
                a.C = (int) C;
                a.n_embd = (int) g.n_embd;
                a.h_k = g.gdn_k_heads;
                a.h_v = g.gdn_v_heads;
                a.eps = g.eps;
                a.gate_act = kernels::GdnGate::Silu;

                // Ada (sm_89) requires dec_gdn_rec_split + dec_gdn_rec_norm (no thread-block clusters).
                kernels::dec_gdn_rec_split(a, n_tok, stream_);
                kernels::dec_gdn_rec_norm(a, n_tok, stream_);

                if (!save_commit) {
                    kernels::GdnCommitLayers cl;
                    cl.state = st;
                    cl.h = h_buf;
                    cl.qkv = qkv_buf;
                    cl.gate = gate_buf;
                    cl.beta = beta_buf;
                    cl.state_stride = gdn_state_stride_;
                    cl.h_stride = commit_h_stride_;
                    cl.gb_stride = commit_gb_stride_;
                    cl.C = (int) C;
                    cl.h_k = g.gdn_k_heads;
                    cl.h_v = g.gdn_v_heads;
                    cl.n_layers = 1;
                    cl.n_keep = commit_keep_dev_;
                    kernels::gdn_commit_layers(cl, stream_, 32, max_win_);
                }

                wgemm_q8(lw.ssm_out, act_pack_, n_tok, x_, g.n_embd, wgemm_ws_, stream_, kernels::wgemm::Epilogue::Add);
            } else {
                const int a_idx = model_.attn_slot(il);
                const kernels::KvInt8 q8 = kv_int8_layer(a_idx);
                const kernels::KvFar far_kv = kv_far_layer(a_idx);
                const uint16_t* k_cache = q8.k ? nullptr : k_fp16_[(size_t) a_idx];
                const uint16_t* v_cache = q8.k ? nullptr : v_fp16_[(size_t) a_idx];

                wgemm_q8_3(lw.q, q_full_, 2 * Q, lw.k, k_proj_, (int64_t) g.n_kv * g.head_dim, lw.v, v_proj_,
                           (int64_t) g.n_kv * g.head_dim, act_pack_, n_tok, wgemm_ws_, stream_);
                kernels::attn_qk_prepare(q_full_, k_proj_, v_proj_, lw.q_norm, lw.k_norm, g.eps, rope, pos_dev_, n_tok,
                                         g.n_head, g.n_kv, q_rot_, const_cast<uint16_t*>(k_cache),
                                         const_cast<uint16_t*>(v_cache), 0, stream_, g.head_dim, true, 0,
                                         dec_cell0_dev_, q8, far_kv);
                if (model_.kv_format() == KvFormat::K8V4) {
                    const uint8_t* near_vq4 = v_q4_[(size_t) a_idx];
                    const uint8_t* far_vq4 = kv_far_cells_ > 0 ? v_far_q4_d_[(size_t) a_idx] : nullptr;
                    k8v4_pack_v(v_proj_, n_tok, g.n_kv, 0, dec_cell0_dev_, kv_resident_,
                                const_cast<uint8_t*>(near_vq4), const_cast<uint8_t*>(far_vq4), stream_);
                    if (use_zha) {
                        ZhaLayer& zl = zha_layers_[(size_t) a_idx];
                        zha_score_minmax(q_rot_, zl.k_min, zl.k_max, n_tok, g.n_head, g.n_kv, zha_max_far_pages_, 0,
                                         dec_cell0_dev_, kv_resident_, kZhaRecent, zl.built_dev, zha_work_.scores,
                                         stream_);
                        zha_select_topk_per_head(zha_work_.scores, n_tok, g.n_head, g.n_kv, zha_max_far_pages_, 0,
                                                 dec_cell0_dev_, kv_resident_, kZhaRecent, zl.built_dev,
                                                 kZhaDefaultTopK, kZhaDefaultTopK, zha_work_.sel_pages,
                                                 zha_work_.sel_counts, zha_work_.page_seen, zha_work_.unique_pages,
                                                 zha_work_.unique_count, stream_);
                        zha_cache_assign_lru(zha_work_.unique_pages, zha_work_.unique_count, g.n_kv, zha_max_far_pages_,
                                             kZhaPoolPages, zl.owner, zl.stamp, zl.pmap, zl.clock_dev,
                                             zha_work_.miss_pages, zha_work_.miss_slots, zha_work_.miss_count, stream_);
                        zha_gather_k8v4(far_kv.q8, far_vq4, g.n_kv, kZhaPoolPages, zha_work_.miss_pages,
                                        zha_work_.miss_slots, zha_work_.miss_count, zl.pool, zl.pool_vq4, stream_);
                        gqa_decode_attn_sparse_k8v4(q_rot_, q8, near_vq4, far_kv.q8, far_vq4, zl, zha_work_, g.n_head,
                                                    g.n_kv, 0, dec_cell0_dev_, n_tok, kv_resident_, kZhaRecent,
                                                    kZhaPoolPages, zha_max_far_pages_, kZhaDefaultTopK, false, q_full_,
                                                    reinterpret_cast<uint16_t*>(act_pack_), nullptr, stream_);
                    } else {
                        const ZhaLayer empty_zl{};
                        gqa_decode_attn_sparse_k8v4(q_rot_, q8, near_vq4, far_kv.q8, far_vq4, empty_zl, zha_work_,
                                                    g.n_head, g.n_kv, 0, dec_cell0_dev_, n_tok, kv_resident_,
                                                    kZhaRecent, kZhaPoolPages, zha_max_far_pages_, kZhaDefaultTopK, true,
                                                    q_full_, reinterpret_cast<uint16_t*>(act_pack_), nullptr, stream_);
                    }
                } else if (use_zha) {
                    ZhaLayer& zl = zha_layers_[(size_t) a_idx];
                    zha_score_minmax(q_rot_, zl.k_min, zl.k_max, n_tok, g.n_head, g.n_kv, zha_max_far_pages_, 0,
                                     dec_cell0_dev_, kv_resident_, kZhaRecent, zl.built_dev, zha_work_.scores, stream_);
                    zha_select_topk_per_head(zha_work_.scores, n_tok, g.n_head, g.n_kv, zha_max_far_pages_, 0,
                                             dec_cell0_dev_, kv_resident_, kZhaRecent, zl.built_dev, kZhaDefaultTopK,
                                             kZhaDefaultTopK, zha_work_.sel_pages, zha_work_.sel_counts,
                                             zha_work_.page_seen, zha_work_.unique_pages, zha_work_.unique_count,
                                             stream_);
                    zha_cache_assign_lru(zha_work_.unique_pages, zha_work_.unique_count, g.n_kv, zha_max_far_pages_,
                                         kZhaPoolPages, zl.owner, zl.stamp, zl.pmap, zl.clock_dev, zha_work_.miss_pages,
                                         zha_work_.miss_slots, zha_work_.miss_count, stream_);
                    zha_gather_i8(far_kv.q8, g.n_kv, kZhaPoolPages, zha_work_.miss_pages, zha_work_.miss_slots,
                                  zha_work_.miss_count, zl.pool, stream_);
                    gqa_decode_attn_sparse_i8(q_rot_, q8, far_kv.q8, zl, zha_work_, g.n_head, g.n_kv, 0, dec_cell0_dev_,
                                              n_tok, kv_resident_, kZhaRecent, kZhaPoolPages, zha_max_far_pages_,
                                              kZhaDefaultTopK, q_full_, reinterpret_cast<uint16_t*>(act_pack_), nullptr,
                                              stream_);
                } else {
                    kernels::gqa_decode_attn(q_rot_, k_cache, v_cache, g.n_head, g.n_kv, 0, n_tok, gqa_scratch_,
                                             max_cells_bucket, nullptr, stream_, dec_cell0_dev_, q8, q_full_,
                                             reinterpret_cast<uint16_t*>(act_pack_), far_kv);
                }
                wgemm_q8(lw.o, act_pack_, n_tok, x_, g.n_embd, wgemm_ws_, stream_, kernels::wgemm::Epilogue::Add);
            }

            // Post-attention norm + MoE + shared expert
            kernels::wgemm::norm_pack(x_, lw.post_attn_norm, g.eps, g.n_embd, n_tok, act_pack_, x_norm_, stream_);

            // Router (Softmax, weight_scale = 1.0)
            kernels::RouterArgs ra;
            ra.n_expert = g.n_expert;
            ra.n_embd = g.n_embd;
            ra.k = g.n_used;
            ra.weight_scale = 1.0f;
            ra.gate = kernels::RouterGate::Softmax;
            if (model_.tier()->route_lossy()) {
                ra.prior = model_.tier()->route_prior();
                ra.held = model_.tier()->held_tabs(il);
            }
            kernels::router(x_norm_, lw.gate_inp, nullptr, n_tok, ra, router_logits_, router_ids_, router_weights_,
                            stream_);

            // CPU misses ring (concurrent with GPU hits + shared expert)
            model_.experts()->ring(il, n_tok, x_norm_, router_ids_, stream_);

            // Shared expert: gate_inp_shexp . x_norm, plus SwiGLU(gate, up) -> down
            kernels::f32_rows_dot(x_norm_, lw.shexp_gate_inp, shexp_gate_, n_tok, 1, g.n_embd, stream_);
            wgemm_q8_2(lw.shexp_gate, shexp_g_, g.n_ff_shexp, lw.shexp_up, shexp_u_, g.n_ff_shexp, act_pack_, n_tok,
                       wgemm_ws_, stream_);
            kernels::swiglu_scaled(shexp_g_, shexp_u_, nullptr, nullptr, shexp_h_, n_tok, g.n_ff_shexp, g.n_ff_shexp,
                                   stream_);
            kernels::wgemm::pack(shexp_h_, g.n_ff_shexp, g.n_ff_shexp, n_tok, act_pack_, stream_);
            wgemm_q8(lw.shexp_down, act_pack_, n_tok, shexp_out_, g.n_embd, wgemm_ws_, stream_);

            // GPU-resident routed experts
            const int pairs = n_tok * g.n_used;
            kernels::quantize_q8_1_rows(x_norm_, n_tok, g.n_embd, yq_scratch_, stream_);
            kernels::moe_plan(router_ids_, n_tok, g.n_used, g.n_expert, model_.experts()->tab(il), moe_ptr_, moe_start_,
                              moe_ngroups_, moe_dst_, moe_tok_, stream_);
            const auto nl = kernels::native_expert_layout(lw.gu_type, lw.d_type, g.n_embd, g.n_ff_exp);
            kernels::native_expert_grouped(nl, moe_ptr_, moe_start_, moe_ngroups_, moe_dst_, moe_tok_, pairs, pairs,
                                           yq_scratch_, moe_scratch_, moe_out_, stream_);

            // Merge CPU misses + reduce-add into residual x_
            model_.experts()->merge(il, n_tok, router_ids_, moe_out_, stream_);
            launch_moe_reduce_add(moe_out_, router_weights_, n_tok, g.n_used, (int) g.n_embd, shexp_out_, shexp_gate_,
                                  x_, stream_);
        }

        if (model_.mtp().present && h_win_) {
            cudaMemcpyAsync(h_win_, x_, (size_t) n_tok * g.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
        }

        kernels::wgemm::norm_pack(x_, model_.output_norm(), g.eps, g.n_embd, n_tok, act_pack_, x_norm_, stream_);
        wgemm_q8(model_.head(), act_pack_, n_tok, logits_, g.n_vocab, wgemm_ws_, stream_);
    };

    auto it = dec_graphs_.find(graph_key);
    if (it != dec_graphs_.end()) {
        if (!it->second.launch(stream_, err)) return {model::Status::Error, "qwen35moe: " + err};
    } else if (dec_direct_.insert(graph_key).second) {
        launch_body();
    } else {
        core::CapturedGraph gr;
        if (!gr.begin(stream_, err)) return {model::Status::Error, "qwen35moe: " + err};
        launch_body();
        if (!gr.end(stream_, err) || !gr.launch(stream_, err)) {
            return {model::Status::Error, "qwen35moe: " + err};
        }
        dec_graphs_.emplace(graph_key, std::move(gr));
    }

    moe_lookups_ += (int64_t) g.n_layers * n_tok * g.n_used;
    model_.experts()->end_window(n_tok, stream_);
    model_.experts()->issue_copies();

    if (!save_commit && zha_active()) {
        const int64_t far_end = pos0 + n_tok - kv_resident_;
        if (far_end >= kZhaPage) {
            const int done_pages = (int) (far_end / kZhaPage);
            for (int a = 0; a < model_.n_attn_layers(); ++a) {
                ZhaLayer& zl = zha_layers_[(size_t) a];
                if (done_pages > zl.built_host) {
                    const kernels::KvFar fk = kv_far_layer(a);
                    zha_build_minmax_i8(fk.q8, (int64_t) zl.built_host * kZhaPage, zl.built_host,
                                        done_pages - zl.built_host, g.n_kv, zha_max_far_pages_, zl.k_min, zl.k_max,
                                        zl.built_dev, stream_);
                    zl.built_host = done_pages;
                }
            }
        }
        zha_committed_pos_ = pos0 + n_tok;
    }

    if (const cudaError_t ce = cudaStreamSynchronize(stream_); ce != cudaSuccess) {
        basalt::log::error("basalt qwen35moe", "CUDA error in decode: %s", cudaGetErrorString(ce));
        return {model::Status::Error, std::string("qwen35moe: CUDA error in decode: ") + cudaGetErrorString(ce)};
    }
    if (model_.experts()->failed(err)) return {model::Status::Error, err};
    return {};
}

model::Result Qwen35MoeSession::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens <= 0 || r.n_tokens > max_win_) {
        return {model::Status::Error, "qwen35moe: invalid decode window size"};
    }
    if (r.pos + r.n_tokens > model_.context()) {
        return {model::Status::Refused, "qwen35moe: context length exceeded"};
    }
    reset_if_pos0(r.pos);

    // Save previous tokens for MTP if needed
    last_win_rows_ = r.n_tokens;
    last_win_pos0_ = r.pos;
    last_win_tokens_.assign(r.tokens, r.tokens + r.n_tokens);

    const bool defer_gdn_commit = (max_win_ > 1);
    if (auto res = forward_decode_trunk(r.tokens, r.n_tokens, r.pos, defer_gdn_commit); !res.ok()) {
        return res;
    }

    const Geometry& g = model_.geo();
    const core::OnDevice dev_guard(model_.device());

    // Sample row tokens / next_token / logits
    kernels::SamplerParams sp = r.sampling ? *r.sampling : kernels::SamplerParams{};
    if (!r.sampling || sp.temperature <= 0.0f) sp.greedy = true;
    sp.logit_bias = logit_bias_on_ ? logit_bias_dev_ : nullptr;

    const int32_t* hist_ptr = nullptr;
    int hist_len = 0;
    if (r.history && r.history_len > 0 && sp.penalty_last_n > 0) {
        const int need = r.n_tokens * r.history_len;
        if (need > history_cap_) {
            std::string err;
            if (!(history_dev_ = (int32_t*) dev_alloc((size_t) need * sizeof(int32_t), err, "history_dev"))) {
                return {model::Status::Error, err};
            }
            history_cap_ = need;
        }
        cudaMemcpyAsync(history_dev_, r.history, (size_t) need * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        hist_ptr = history_dev_;
        hist_len = r.history_len;
    }
    last_sampling_ = sp;
    last_history_len_ = hist_len;

    if (r.row_tokens) {
        kernels::sample_tokens(logits_, r.n_tokens, (int) g.n_vocab, hist_ptr, hist_len, sp, pick_dev_, stream_);
        cudaMemcpyAsync(r.row_tokens, pick_dev_, (size_t) r.n_tokens * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        if (r.next_token) {
            cudaMemcpyAsync(r.next_token, pick_dev_ + r.n_tokens - 1, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        }
    } else if (r.next_token) {
        kernels::SamplerParams sp1 = sp;
        if (hist_ptr) {
            hist_ptr += (size_t) (r.n_tokens - 1) * hist_len;
        }
        kernels::sample_tokens(logits_ + (size_t) (r.n_tokens - 1) * g.n_vocab, 1, (int) g.n_vocab, hist_ptr, hist_len,
                               sp1, pick_dev_, stream_);
        cudaMemcpyAsync(r.next_token, pick_dev_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    }

    if (r.logits) {
        cudaMemcpyAsync(r.logits, logits_ + (size_t) (r.n_tokens - 1) * g.n_vocab,
                        (size_t) g.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    }

    if (const cudaError_t ce = cudaStreamSynchronize(stream_); ce != cudaSuccess) {
        basalt::log::error("basalt qwen35moe", "CUDA error in decode sampling: %s", cudaGetErrorString(ce));
        return {model::Status::Error, std::string("qwen35moe: CUDA error in decode sampling: ") + cudaGetErrorString(ce)};
    }
    return {};
}

model::Result Qwen35MoeSession::forward_mtp_tokens(const int32_t* tokens_dev, const float* prev_hid_dev, int n_tok,
                                                   int64_t pos0, float* hid_out, float* logits_out) {
    const Geometry& g = model_.geo();
    const MtpWeights& mtp = model_.mtp();
    const LayerWeights& lw = mtp.layer;
    const kernels::RopeSpec rope = make_rope_spec(g);
    const int64_t Q = (int64_t) g.n_head * g.head_dim;
    const int64_t KV = (int64_t) g.n_kv * g.head_dim;

    // Embedding in x_, then concat [rms_norm(emb, enorm), rms_norm(prev_hid, hnorm)] -> mtp_eh_in_
    kernels::iq_embed_rows(kTypeBf16, model_.embedding(), (size_t) g.n_embd * 2, tokens_dev, n_tok, g.n_embd, x_, stream_);
    kernels::rms_norm_rows(x_, mtp.enorm, mtp_eh_in_, n_tok, g.n_embd, g.eps, stream_, 2 * g.n_embd);
    kernels::rms_norm_rows(prev_hid_dev, mtp.hnorm, mtp_eh_in_ + g.n_embd, n_tok, g.n_embd, g.eps, stream_, 2 * g.n_embd);

    kernels::wgemm::pack(mtp_eh_in_, 2 * g.n_embd, 2 * g.n_embd, n_tok, act_pack_, stream_);
    wgemm_q8(mtp.eh_proj, act_pack_, n_tok, x_, g.n_embd, wgemm_ws_, stream_);

    // Layer 40 full attention (MTP KV slot = model_.n_attn_layers())
    std::vector<int32_t> pos3((size_t) n_tok * 3);
    for (int t = 0; t < n_tok; ++t) {
        const int32_t p = (int32_t) (pos0 + t + rope_delta_);
        pos3[(size_t) t * 3 + 0] = p;
        pos3[(size_t) t * 3 + 1] = p;
        pos3[(size_t) t * 3 + 2] = p;
    }
    cudaMemcpyAsync(pos_dev_, pos3.data(), (size_t) n_tok * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    // Layer 40 attention uses a fixed VRAM-only sliding window [0, kMtpCap).
    const int64_t row_elems = (int64_t) g.n_kv * g.head_dim;
    const bool mtp_i8 = (model_.kv_format() == KvFormat::Int8 || model_.kv_format() == KvFormat::K8V4);
    if (mtp_kv_lo_ < 0 || pos0 < mtp_kv_lo_ || pos0 - mtp_kv_lo_ >= kMtpCap) {
        mtp_kv_lo_ = pos0;
    } else if (pos0 - mtp_kv_lo_ + n_tok > kMtpCap) {
        const int64_t drop = kMtpCap - kMtpKeep;
        if (mtp_i8) {
            const size_t c_keep = kernels::kv_code_bytes((size_t) kMtpKeep * row_elems, false);
            const size_t s_keep = kernels::kv_scale_bytes((size_t) kMtpKeep * row_elems, false);
            const size_t c_off = kernels::kv_code_bytes((size_t) drop * row_elems, false);
            const size_t s_off = kernels::kv_scale_bytes((size_t) drop * row_elems, false);
            cudaMemcpyAsync(mtp_k_i8_, mtp_k_i8_ + c_off, c_keep, cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpyAsync(mtp_v_i8_, mtp_v_i8_ + c_off, c_keep, cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpyAsync(mtp_ks_i8_, mtp_ks_i8_ + s_off / 2, s_keep, cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpyAsync(mtp_vs_i8_, mtp_vs_i8_ + s_off / 2, s_keep, cudaMemcpyDeviceToDevice, stream_);
        } else {
            const size_t keep_b = (size_t) kMtpKeep * row_elems * sizeof(uint16_t);
            const size_t off_e = (size_t) drop * row_elems;
            cudaMemcpyAsync(mtp_k_fp16_, mtp_k_fp16_ + off_e, keep_b, cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpyAsync(mtp_v_fp16_, mtp_v_fp16_ + off_e, keep_b, cudaMemcpyDeviceToDevice, stream_);
        }
        mtp_kv_lo_ += drop;
    }
    const int64_t rel_pos = pos0 - mtp_kv_lo_;

    kernels::wgemm::norm_pack(x_, lw.attn_norm, g.eps, g.n_embd, n_tok, act_pack_, x_norm_, stream_);
    kernels::KvInt8 q8{};
    if (mtp_i8) {
        q8.k = mtp_k_i8_;
        q8.v = mtp_v_i8_;
        q8.ks = mtp_ks_i8_;
        q8.vs = mtp_vs_i8_;
    }
    const kernels::KvFar far_kv{};
    const uint16_t* k_cache = q8.k ? nullptr : mtp_k_fp16_;
    const uint16_t* v_cache = q8.v ? nullptr : mtp_v_fp16_;

    wgemm_q8_3(lw.q, q_full_, 2 * Q, lw.k, k_proj_, KV, lw.v, v_proj_, KV, act_pack_, n_tok, wgemm_ws_, stream_);
    kernels::attn_qk_prepare(q_full_, k_proj_, v_proj_, lw.q_norm, lw.k_norm, g.eps, rope, pos_dev_, n_tok, g.n_head,
                             g.n_kv, q_rot_, const_cast<uint16_t*>(k_cache), const_cast<uint16_t*>(v_cache), rel_pos,
                             stream_, g.head_dim, true, 0, nullptr, q8, far_kv);
    kernels::gqa_decode_attn(q_rot_, k_cache, v_cache, g.n_head, g.n_kv, rel_pos, n_tok, gqa_scratch_, kMtpCap,
                             nullptr, stream_, nullptr, q8, q_full_, reinterpret_cast<uint16_t*>(act_pack_), far_kv);
    wgemm_q8(lw.o, act_pack_, n_tok, x_, g.n_embd, wgemm_ws_, stream_, kernels::wgemm::Epilogue::Add);

    // Layer 40 MoE (all 256 experts on GPU!) + shared expert
    kernels::wgemm::norm_pack(x_, lw.post_attn_norm, g.eps, g.n_embd, n_tok, act_pack_, x_norm_, stream_);
    kernels::RouterArgs ra;
    ra.n_expert = g.n_expert;
    ra.n_embd = g.n_embd;
    ra.k = g.n_used;
    ra.weight_scale = 1.0f;
    ra.gate = kernels::RouterGate::Softmax;
    kernels::router(x_norm_, lw.gate_inp, nullptr, n_tok, ra, router_logits_, router_ids_, router_weights_, stream_);

    kernels::f32_rows_dot(x_norm_, lw.shexp_gate_inp, shexp_gate_, n_tok, 1, g.n_embd, stream_);
    wgemm_q8_2(lw.shexp_gate, shexp_g_, g.n_ff_shexp, lw.shexp_up, shexp_u_, g.n_ff_shexp, act_pack_, n_tok,
               wgemm_ws_, stream_);
    kernels::swiglu_scaled(shexp_g_, shexp_u_, nullptr, nullptr, shexp_h_, n_tok, g.n_ff_shexp, g.n_ff_shexp, stream_);
    kernels::wgemm::pack(shexp_h_, g.n_ff_shexp, g.n_ff_shexp, n_tok, act_pack_, stream_);
    wgemm_q8(lw.shexp_down, act_pack_, n_tok, shexp_out_, g.n_embd, wgemm_ws_, stream_);

    const int pairs = n_tok * g.n_used;
    kernels::quantize_q8_1_rows(x_norm_, n_tok, g.n_embd, yq_scratch_, stream_);
    kernels::moe_plan(router_ids_, n_tok, g.n_used, g.n_expert, mtp_tab_dev_, moe_ptr_, moe_start_, moe_ngroups_, moe_dst_,
                      moe_tok_, stream_);
    const auto nl = kernels::native_expert_layout(lw.gu_type, lw.d_type, g.n_embd, g.n_ff_exp);
    kernels::native_expert_grouped(nl, moe_ptr_, moe_start_, moe_ngroups_, moe_dst_, moe_tok_, pairs, pairs,
                                   yq_scratch_, moe_scratch_, moe_out_, stream_);

    launch_moe_reduce_add(moe_out_, router_weights_, n_tok, g.n_used, (int) g.n_embd, shexp_out_, shexp_gate_, x_,
                          stream_);

    if (hid_out) {
        cudaMemcpyAsync(hid_out, x_, (size_t) n_tok * g.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
    }
    if (logits_out) {
        kernels::wgemm::norm_pack(x_, mtp.shared_head_norm, g.eps, g.n_embd, n_tok, act_pack_, x_norm_, stream_);
        wgemm_q8(model_.head(), act_pack_, n_tok, logits_out, g.n_vocab, wgemm_ws_, stream_);
    }
    return {};
}

model::Result Qwen35MoeSession::decode_kept(ModelSession* const* sessions, const int* kept, int n) {
    const core::OnDevice dev_guard(model_.device());
    const Geometry& g = model_.geo();
    for (int i = 0; i < n; ++i) {
        auto* s = static_cast<Qwen35MoeSession*>(sessions[i]);
        const int k = kept[i];
        if (k <= 0) continue;
        if (s->max_win_ > 1 && model_.n_gdn_layers() > 0) {
            cudaMemcpyAsync(s->commit_keep_dev_, &k, sizeof(int32_t), cudaMemcpyHostToDevice, s->stream_);
            kernels::GdnCommitLayers cl;
            cl.state = s->gdn_state_;
            cl.h = s->commit_h_;
            cl.qkv = s->commit_qkv_;
            cl.gate = s->commit_gate_;
            cl.beta = s->commit_beta_;
            cl.state_stride = s->gdn_state_stride_;
            cl.h_stride = s->commit_h_stride_;
            cl.gb_stride = s->commit_gb_stride_;
            cl.C = (int) g.gdn_conv_channels();
            cl.h_k = g.gdn_k_heads;
            cl.h_v = g.gdn_v_heads;
            cl.n_layers = model_.n_gdn_layers();
            cl.n_keep = s->commit_keep_dev_;
            kernels::gdn_commit_layers(cl, s->stream_, 32, s->max_win_);
        }
        if (model_.mtp().present && s->max_win_ > 1 && s->h_win_) {
            // Update MTP KV for accepted rows if we have a valid previous trunk hidden state
            if (s->h_last_valid_ && s->last_win_pos0_ == s->h_last_pos_ + 1) {
                // Row 0 pairs with h_last_; rows 1..k-1 pair with h_win_[0..k-2]
                cudaMemcpyAsync(s->mtp_prev_tok_, s->last_win_tokens_.data(), (size_t) k * sizeof(int32_t),
                                cudaMemcpyHostToDevice, s->stream_);
                // Build contiguous prev_hid in s->mtp_eh_in_? Better: copy h_last_ to h_win_ temporarily?
                // Even simpler: copy h_win_[k-1] to h_last_ AFTER running MTP!
                // Wait: mtp_hid_ is unused during decode_kept; we can run row 0 with h_last_, and rows 1..k-1 with h_win_!
                if (auto res = s->forward_mtp_tokens(s->mtp_prev_tok_, s->h_last_, 1, s->last_win_pos0_, nullptr, nullptr);
                    !res.ok()) {
                    return res;
                }
                if (k > 1) {
                    if (auto res = s->forward_mtp_tokens(s->mtp_prev_tok_ + 1, s->h_win_, k - 1,
                                                         s->last_win_pos0_ + 1, nullptr, nullptr);
                        !res.ok()) {
                        return res;
                    }
                }
            }
            cudaMemcpyAsync(s->h_last_, s->h_win_ + (size_t) (k - 1) * g.n_embd,
                            (size_t) g.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, s->stream_);
            s->h_last_valid_ = true;
            s->h_last_pos_ = s->last_win_pos0_ + k - 1;
        }
        if (s->zha_active()) {
            const int64_t committed_end = s->last_win_pos0_ + k;
            const int64_t far_end = committed_end - s->kv_resident_;
            if (far_end >= kZhaPage) {
                const int done_pages = (int) (far_end / kZhaPage);
                for (int a = 0; a < model_.n_attn_layers(); ++a) {
                    ZhaLayer& zl = s->zha_layers_[(size_t) a];
                    if (done_pages > zl.built_host) {
                        const kernels::KvFar fk = s->kv_far_layer(a);
                        zha_build_minmax_i8(fk.q8, (int64_t) zl.built_host * kZhaPage, zl.built_host,
                                            done_pages - zl.built_host, g.n_kv, s->zha_max_far_pages_, zl.k_min,
                                            zl.k_max, zl.built_dev, s->stream_);
                        zl.built_host = done_pages;
                    }
                }
            }
            s->zha_committed_pos_ = committed_end;
        }
        if (const cudaError_t ce = cudaStreamSynchronize(s->stream_); ce != cudaSuccess) {
            basalt::log::error("basalt qwen35moe", "CUDA error in decode_kept: %s", cudaGetErrorString(ce));
            return {model::Status::Error, std::string("qwen35moe: CUDA error in decode_kept: ") + cudaGetErrorString(ce)};
        }
    }
    return {};
}

model::Result Qwen35MoeSession::draft_begin(int32_t anchor, int64_t pos, int n) {
    draft_ids_.clear();
    draft_conf_.clear();
    if (!model_.mtp().present || !h_last_valid_ || n <= 0) return {};
    if (pos + n > model_.context()) return {};

    const core::OnDevice dev_guard(model_.device());
    const Geometry& g = model_.geo();
    const int n_draft = std::min(n, max_win_ - 1);
    if (n_draft <= 0) return {};

    int32_t cur_tok = anchor;
    const float* cur_hid = h_last_;
    kernels::SamplerParams greedy;
    greedy.greedy = true;

    for (int d = 0; d < n_draft; ++d) {
        cudaMemcpyAsync(mtp_tok_dev_, &cur_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        if (auto res = forward_mtp_tokens(mtp_tok_dev_, cur_hid, 1, pos + d, mtp_hid_, mtp_logits_); !res.ok()) {
            return res;
        }
        kernels::sample_tokens(mtp_logits_, 1, (int) g.n_vocab, nullptr, 0, greedy, mtp_pick_dev_, stream_);
        int32_t next_id = 0;
        cudaMemcpyAsync(&next_id, mtp_pick_dev_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        if (const cudaError_t ce = cudaStreamSynchronize(stream_); ce != cudaSuccess) {
            basalt::log::error("basalt qwen35moe", "CUDA error in draft_begin: %s", cudaGetErrorString(ce));
            return {model::Status::Error, std::string("qwen35moe: CUDA error in draft_begin: ") + cudaGetErrorString(ce)};
        }
        draft_ids_.push_back(next_id);
        draft_conf_.push_back(0.8f);
        cur_tok = next_id;
        cur_hid = mtp_hid_;
    }
    return {};
}

model::Result Qwen35MoeSession::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) {
    (void) need;
    n = std::min<int>((int) draft_ids_.size(), max_n);
    for (int i = 0; i < n; ++i) {
        ids[i] = draft_ids_[(size_t) i];
        if (conf) conf[i] = draft_conf_[(size_t) i];
    }
    return {};
}

bool Qwen35MoeSession::ensure_prefill_ws(int64_t chunk_len, std::string& err) {
    if (pf_cap_ >= chunk_len) return true;
    release_prefill_ws();
    const core::OnDevice dev_guard(model_.device());
    const Geometry& g = model_.geo();
    const int64_t C = g.gdn_conv_channels();
    const int64_t V = g.gdn_value_dim();
    const int64_t Q = (int64_t) g.n_head * g.head_dim;
    const int64_t KV = (int64_t) g.n_kv * g.head_dim;

    uint64_t max_stride = 0, max_pad = 0, max_gu_slot = 0, max_dn_slot = 0;
    for (int il = 0; il < g.n_layers; ++il) {
        max_stride = std::max<uint64_t>(max_stride, model_.layer(il).expert_stride);
        max_pad = std::max<uint64_t>(max_pad, prefill::mmq::read_past_bytes(model_.layer(il).gu_type, g.n_embd));
        max_pad = std::max<uint64_t>(max_pad, prefill::mmq::read_past_bytes(model_.layer(il).d_type, g.n_ff_exp));
        max_gu_slot = std::max<uint64_t>(max_gu_slot, prefill::mmq::gu_slot_bytes(model_.layer(il).gu_type,
                                                                                 model_.layer(il).gu_type, g.n_ff_exp, g.n_embd));
        max_dn_slot = std::max<uint64_t>(max_dn_slot, prefill::mmq::matrix_bytes(model_.layer(il).d_type, g.n_embd, g.n_ff_exp));
    }
    const size_t stage_bytes = (size_t) kStageSlots * max_stride + max_pad;
    const size_t grp_gu_bytes = (size_t) kMmqGroup * max_gu_slot + max_pad;
    const size_t grp_d_bytes = (size_t) kMmqGroup * max_dn_slot + max_pad;
    const size_t grp_bounds_bytes = ((size_t) (g.n_expert + 1) +
                                     (size_t) ((g.n_expert + kMmqGroup - 1) / kMmqGroup) * (size_t) (kMmqGroup + 1)) *
                                    sizeof(int32_t);
    size_t kv_far_stage_bytes = 0;
    if (kv_far_cells_ > 0) {
        const size_t elems = (size_t) kv_far_cells_ * (size_t) g.n_kv * (size_t) g.head_dim;
        kv_far_stage_bytes = (model_.kv_format() == KvFormat::Int8 || model_.kv_format() == KvFormat::K8V4)
                                 ? 2 * (kernels::kv_code_bytes(elems, false) + kernels::kv_scale_bytes(elems, false))
                                 : 2 * elems * sizeof(uint16_t);
        if (model_.kv_format() == KvFormat::K8V4) {
            const size_t nelems = (size_t) kv_resident_ * (size_t) g.n_kv * (size_t) g.head_dim;
            kv_far_stage_bytes += kernels::kv_code_bytes(nelems, false) + kernels::kv_scale_bytes(nelems, false) +
                                  (size_t) kv_far_cells_ * (size_t) g.n_kv * kQ4RowBytes;
        }
    } else if (model_.kv_format() == KvFormat::K8V4) {
        const size_t nelems = (size_t) kv_resident_ * (size_t) g.n_kv * (size_t) g.head_dim;
        kv_far_stage_bytes += kernels::kv_code_bytes(nelems, false) + kernels::kv_scale_bytes(nelems, false);
    }

    auto try_alloc_chunk = [&](int64_t len) -> bool {
        const int64_t max_pairs = len * g.n_used;
        const size_t q8_act_bytes = prefill::q8::act_bytes(len, std::max<int64_t>({g.n_embd, V, Q, g.n_ff_shexp}));
        const size_t xq_bytes = prefill::mmq::q8_bytes(max_pairs, g.n_embd);
        const size_t hq_bytes = prefill::mmq::q8_bytes(max_pairs, g.n_ff_exp);
        const size_t sort_scr = kernels::moe_sort_scratch((int) max_pairs, g.n_expert);
        const size_t gdn_w = kernels::gdn_work_bytes(len, g.gdn_v_heads);
        const size_t gqa_split_f =
            (model_.kv_format() == KvFormat::Int8 || model_.kv_format() == KvFormat::K8V4)
                ? kernels::gqa_prompt_split_floats(len, g.n_head, kernels::kGqaPromptMaxSplits)
                : 0;

        const size_t est =
            (size_t) len * (sizeof(int32_t) * 4 + (size_t) (g.n_embd * 3 + 2 * Q + 2 * KV + 3 * Q + 2 * C + 3 * V +
                                                             4 * g.gdn_v_heads + g.n_expert + 1 + 3 * g.n_ff_shexp) *
                                                     sizeof(float)) +
            (size_t) max_pairs * (sizeof(int32_t) * 5 + (size_t) (1 + 3 * g.n_ff_exp + g.n_embd) * sizeof(float)) +
            q8_act_bytes + xq_bytes + hq_bytes + sort_scr + gdn_w + gqa_split_f * sizeof(float) +
            stage_bytes + grp_gu_bytes + grp_d_bytes + grp_bounds_bytes + kv_far_stage_bytes;

        const uint64_t floor = model_.tier() ? model_.tier()->free_floor() : 0;
        const uint64_t keep_free = floor > 0 ? std::min<uint64_t>(floor, 256ull << 20) : (128ull << 20);
        const uint64_t want = (uint64_t) est + keep_free;
        const uint64_t lend_req = (floor >= keep_free) ? (uint64_t) est : (want - floor);
        size_t free_b = 0, total_b = 0;
        bool have_mem = (core::gpu_mem_info(&free_b, &total_b) == cudaSuccess);

        if (model_.tier() && !pf_tier_lent_ && (!have_mem || (uint64_t) free_b < want)) {
            model_.tier()->settle();
            const int64_t before = model_.tier()->slots();
            model_.tier()->shrink();
            size_t free_after = 0, total_after = 0;
            const bool have_after = (core::gpu_mem_info(&free_after, &total_after) == cudaSuccess);
            if (!have_after || (uint64_t) free_after < want) {
                if (!model_.tier()->partial_lend() || !model_.tier()->lend(lend_req)) {
                    model_.tier()->lend_all();
                } else {
                    size_t free_chk = 0, total_chk = 0;
                    if (core::gpu_mem_info(&free_chk, &total_chk) == cudaSuccess && (uint64_t) free_chk < want) {
                        model_.tier()->lend_all();
                    }
                }
            }
            pf_tier_lent_ = true;
            basalt::log::info("basalt qwen35moe",
                              "prefill: borrowed VRAM from expert tier (%lld -> %lld slots, need %.0f MiB for chunk=%lld)",
                              (long long) before, (long long) model_.tier()->slots(),
                              (double) est / (double) (1ull << 20), (long long) len);
            have_mem = (core::gpu_mem_info(&free_b, &total_b) == cudaSuccess);
        }

        if (have_mem && (uint64_t) free_b < want) {
            err = "qwen35moe: insufficient VRAM budget for prefill chunk=" + std::to_string(len) + " (" +
                  std::to_string((unsigned long long) (est >> 20)) + " MiB needed + " +
                  std::to_string((unsigned long long) (keep_free >> 20)) + " MiB reserve, " +
                  std::to_string((unsigned long long) (free_b >> 20)) + " MiB free)";
            return false;
        }

        auto palloc = [&](size_t bytes, const char* tag) -> void* {
            if (bytes == 0) return nullptr;
            void* p = nullptr;
            if (cudaMalloc(&p, bytes) != cudaSuccess) {
                cudaGetLastError();
                err = std::string("qwen35moe: out of device memory for prefill ") + tag;
                return nullptr;
            }
            pf_owned_.push_back(p);
            return p;
        };

        if (!(pf_tok_dev_ = (int32_t*) palloc((size_t) len * sizeof(int32_t), "tok")) ||
            !(pf_pos_dev_ = (int32_t*) palloc((size_t) len * 3 * sizeof(int32_t), "pos")) ||
            !(pf_x_ = (float*) palloc((size_t) len * g.n_embd * sizeof(float), "x")) ||
            !(pf_x_norm_ = (float*) palloc((size_t) len * g.n_embd * sizeof(float), "x_norm")) ||
            !(pf_q8_act_ = palloc(q8_act_bytes, "q8_act")) ||
            !(pf_q_full_ = (float*) palloc((size_t) len * 2 * Q * sizeof(float), "q_full")) ||
            !(pf_k_ = (float*) palloc((size_t) len * KV * sizeof(float), "k")) ||
            !(pf_v_ = (float*) palloc((size_t) len * KV * sizeof(float), "v")) ||
            !(pf_q_rot_ = (float*) palloc((size_t) len * Q * sizeof(float), "q_rot")) ||
            !(pf_attn_out_ = (float*) palloc((size_t) len * Q * sizeof(float), "attn_out")) ||
            !(pf_attn_gated_ = (float*) palloc((size_t) len * Q * sizeof(float), "attn_gated")) ||
            (gqa_split_f > 0 && !(pf_gqa_split_ = (float*) palloc(gqa_split_f * sizeof(float), "gqa_split"))) ||
            !(pf_gdn_qkv_ = (float*) palloc((size_t) len * C * sizeof(float), "gdn_qkv")) ||
            !(pf_gdn_h_ = (float*) palloc((size_t) len * C * sizeof(float), "gdn_h")) ||
            !(pf_gdn_z_ = (float*) palloc((size_t) len * V * sizeof(float), "gdn_z")) ||
            !(pf_gdn_ab_ = (float*) palloc((size_t) len * 2 * g.gdn_v_heads * sizeof(float), "gdn_ab")) ||
            !(pf_gdn_gate_ = (float*) palloc((size_t) len * g.gdn_v_heads * sizeof(float), "gdn_gate")) ||
            !(pf_gdn_beta_ = (float*) palloc((size_t) len * g.gdn_v_heads * sizeof(float), "gdn_beta")) ||
            !(pf_gdn_work_ = palloc(gdn_w, "gdn_work")) ||
            !(pf_gdn_y_ = (float*) palloc((size_t) len * V * sizeof(float), "gdn_y")) ||
            !(pf_gdn_yn_ = (float*) palloc((size_t) len * V * sizeof(float), "gdn_yn")) ||
            !(pf_router_logits_ = (float*) palloc((size_t) len * g.n_expert * sizeof(float), "router_logits")) ||
            !(pf_router_ids_ = (int32_t*) palloc((size_t) max_pairs * sizeof(int32_t), "router_ids")) ||
            !(pf_router_weights_ = (float*) palloc((size_t) max_pairs * sizeof(float), "router_weights")) ||
            !(pf_sort_scratch_ = palloc(sort_scr, "sort_scratch")) ||
            !(pf_bounds_ = (int32_t*) palloc((size_t) (g.n_expert + 1) * sizeof(int32_t), "bounds")) ||
            !(pf_sort_tok_ = (int32_t*) palloc((size_t) max_pairs * sizeof(int32_t), "sort_tok")) ||
            !(pf_sort_dst_ = (int32_t*) palloc((size_t) max_pairs * sizeof(int32_t), "sort_dst")) ||
            !(pf_sort_exp_ = (int32_t*) palloc((size_t) max_pairs * sizeof(int32_t), "sort_exp")) ||
            !(pf_grp_bounds_dev_ = (int32_t*) palloc(grp_bounds_bytes, "grp_bounds")) ||
            !(pf_id_map_dev_ = (int32_t*) palloc((size_t) max_pairs * sizeof(int32_t), "id_map")) ||
            !(pf_xq_ = palloc(xq_bytes, "xq")) ||
            !(pf_moe_gu_ = (float*) palloc((size_t) max_pairs * 2 * g.n_ff_exp * sizeof(float), "moe_gu")) ||
            !(pf_moe_h_ = (float*) palloc((size_t) max_pairs * g.n_ff_exp * sizeof(float), "moe_h")) ||
            !(pf_moe_hq_ = palloc(hq_bytes, "moe_hq")) ||
            !(pf_moe_out_ = (float*) palloc((size_t) max_pairs * g.n_embd * sizeof(float), "moe_out")) ||
            !(pf_shexp_gate_ = (float*) palloc((size_t) len * sizeof(float), "shexp_gate")) ||
            !(pf_shexp_g_ = (float*) palloc((size_t) len * g.n_ff_shexp * sizeof(float), "shexp_g")) ||
            !(pf_shexp_u_ = (float*) palloc((size_t) len * g.n_ff_shexp * sizeof(float), "shexp_u")) ||
            !(pf_shexp_h_ = (float*) palloc((size_t) len * g.n_ff_shexp * sizeof(float), "shexp_h")) ||
            !(pf_shexp_out_ = (float*) palloc((size_t) len * g.n_embd * sizeof(float), "shexp_out")) ||
            !(pf_stage_dev_ = (uint8_t*) palloc(stage_bytes, "stage")) ||
            !(pf_grp_gu_ = (uint8_t*) palloc(grp_gu_bytes, "grp_gu")) ||
            !(pf_grp_d_ = (uint8_t*) palloc(grp_d_bytes, "grp_d"))) {
            release_prefill_ws();
            return false;
        }
        pf_gqa_split_floats_ = gqa_split_f;
        pf_kv_far_stage_ = {};
        pf_near_v_i8_ = nullptr;
        pf_near_vs_i8_ = nullptr;
        pf_far_vq4_stage_ = nullptr;
        if (model_.kv_format() == KvFormat::K8V4) {
            const size_t nelems = (size_t) kv_resident_ * (size_t) g.n_kv * (size_t) g.head_dim;
            if (!(pf_near_v_i8_ = (int8_t*) palloc(kernels::kv_code_bytes(nelems, false), "k8v4_near_v")) ||
                !(pf_near_vs_i8_ = (uint16_t*) palloc(kernels::kv_scale_bytes(nelems, false), "k8v4_near_vs"))) {
                release_prefill_ws();
                return false;
            }
        }
        if (kv_far_cells_ > 0) {
            pf_kv_far_stage_.at = kv_resident_;
            const size_t elems = (size_t) kv_far_cells_ * (size_t) g.n_kv * (size_t) g.head_dim;
            if (model_.kv_format() == KvFormat::Int8 || model_.kv_format() == KvFormat::K8V4) {
                const size_t cb = kernels::kv_code_bytes(elems, false);
                const size_t sb = kernels::kv_scale_bytes(elems, false);
                if (!(pf_kv_far_stage_.q8.k = (int8_t*) palloc(cb, "kv_far_k8")) ||
                    !(pf_kv_far_stage_.q8.v = (int8_t*) palloc(cb, "kv_far_v8")) ||
                    !(pf_kv_far_stage_.q8.ks = (uint16_t*) palloc(sb, "kv_far_ks")) ||
                    !(pf_kv_far_stage_.q8.vs = (uint16_t*) palloc(sb, "kv_far_vs"))) {
                    release_prefill_ws();
                    return false;
                }
                if (model_.kv_format() == KvFormat::K8V4 &&
                    !(pf_far_vq4_stage_ = (uint8_t*) palloc((size_t) kv_far_cells_ * g.n_kv * kQ4RowBytes, "k8v4_far_vq4"))) {
                    release_prefill_ws();
                    return false;
                }
            } else {
                const size_t fb = elems * sizeof(uint16_t);
                if (!(pf_kv_far_stage_.k = (uint16_t*) palloc(fb, "kv_far_k16")) ||
                    !(pf_kv_far_stage_.v = (uint16_t*) palloc(fb, "kv_far_v16"))) {
                    release_prefill_ws();
                    return false;
                }
            }
        }
        pf_cap_ = len;
        return true;
    };

    int64_t try_len = chunk_len;
    while (!try_alloc_chunk(try_len)) {
        if (try_len <= 256) {
            end_prompt();
            return false;
        }
        try_len = std::max<int64_t>(256, try_len / 2);
    }

    cudaMemsetAsync(pf_stage_dev_, 0, stage_bytes, stream_);
    pf_id_map_host_.resize((size_t) (pf_cap_ * g.n_used));
    std::iota(pf_id_map_host_.begin(), pf_id_map_host_.end(), 0);
    cudaMemcpyAsync(pf_id_map_dev_, pf_id_map_host_.data(), (size_t) (pf_cap_ * g.n_used) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream_);
    if (!mmq_ctx_) {
        mmq_ctx_ = std::make_unique<prefill::mmq::Context>();
        for (int il = 0; il < g.n_layers; ++il) {
            prefill::mmq::load(model_.layer(il).gu_type, 2 * g.n_ff_exp);
            prefill::mmq::load(model_.layer(il).d_type, g.n_embd);
        }
    }
    return cudaStreamSynchronize(stream_) == cudaSuccess;
}

void Qwen35MoeSession::release_prefill_ws() {
    if (pf_owned_.empty()) return;
    const core::OnDevice dev_guard(model_.device());
    if (stream_) cudaStreamSynchronize(stream_);
    if (pf_copy_stream_) cudaStreamSynchronize(pf_copy_stream_);
    if (kv_stage_stream_) cudaStreamSynchronize(kv_stage_stream_);
    for (void* p : pf_owned_) cudaFree(p);
    pf_owned_.clear();
    pf_kv_far_stage_ = {};
    pf_near_v_i8_ = nullptr;
    pf_near_vs_i8_ = nullptr;
    pf_far_vq4_stage_ = nullptr;
    pf_gqa_split_ = nullptr;
    pf_gqa_split_floats_ = 0;
    pf_cap_ = 0;
}

void Qwen35MoeSession::end_prompt() {
    release_prefill_ws();
    if (pf_tier_lent_ && model_.tier()) {
        pf_tier_lent_ = false;
        const core::OnDevice dev_guard(model_.device());
        const int64_t before = model_.tier()->slots();
        std::string rerr;
        if (!model_.tier()->reclaim(rerr, /*restore=*/true)) {
            basalt::log::warn("basalt qwen35moe", "prefill reclaim: %s", rerr.c_str());
        }
        model_.tier()->grow();
        basalt::log::info("basalt qwen35moe", "prefill: yielded VRAM back to expert tier (%lld -> %lld slots)",
                          (long long) before, (long long) model_.tier()->slots());
    }
}

model::Result Qwen35MoeSession::forward_prefill_rows(const int32_t* tokens_host, const float* emb_rows_host,
                                                     int n_tok, int64_t pos0, const int32_t* mrope_pos_host) {
    const core::OnDevice dev_guard(model_.device());
    const Geometry& g = model_.geo();
    const kernels::RopeSpec rope = make_rope_spec(g);

    std::string err;
    if (!ensure_kv(pos0 + n_tok, err)) return {model::Status::Error, err};
    if (!ensure_prefill_ws(n_tok, err)) return {model::Status::Error, err};
    if (model_.experts() && !model_.experts()->prompt_begin(stream_, err)) return {model::Status::Error, err};

    if (mrope_pos_host) {
        cudaMemcpyAsync(pf_pos_dev_, mrope_pos_host, (size_t) n_tok * 3 * sizeof(int32_t), cudaMemcpyHostToDevice,
                        stream_);
    } else {
        std::vector<int32_t> pos3((size_t) n_tok * 3);
        for (int t = 0; t < n_tok; ++t) {
            const int32_t p = (int32_t) (pos0 + t + rope_delta_);
            pos3[(size_t) t * 3 + 0] = p;
            pos3[(size_t) t * 3 + 1] = p;
            pos3[(size_t) t * 3 + 2] = p;
        }
        cudaMemcpyAsync(pf_pos_dev_, pos3.data(), (size_t) n_tok * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    }

    if (emb_rows_host) {
        cudaMemcpyAsync(pf_x_, emb_rows_host, (size_t) n_tok * g.n_embd * sizeof(float), cudaMemcpyHostToDevice,
                        stream_);
    } else {
        cudaMemcpyAsync(pf_tok_dev_, tokens_host, (size_t) n_tok * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        kernels::iq_embed_rows(kTypeBf16, model_.embedding(), (size_t) g.n_embd * 2, pf_tok_dev_, n_tok, g.n_embd,
                               pf_x_, stream_);
    }

    const int64_t C = g.gdn_conv_channels();
    const int64_t V = g.gdn_value_dim();
    const int64_t Q = (int64_t) g.n_head * g.head_dim;
    const int64_t KV = (int64_t) g.n_kv * g.head_dim;

    uint64_t max_stride = 0, max_pad = 0;
    for (int il = 0; il < g.n_layers; ++il) {
        max_stride = std::max<uint64_t>(max_stride, model_.layer(il).expert_stride);
        max_pad = std::max<uint64_t>(max_pad, prefill::mmq::read_past_bytes(model_.layer(il).gu_type, g.n_embd));
        max_pad = std::max<uint64_t>(max_pad, prefill::mmq::read_past_bytes(model_.layer(il).d_type, g.n_ff_exp));
    }
    int stage_next = 0;
    bool stage_live[kStageSlots] = {};
    int used_of[kStageSlots] = {};
    std::vector<int32_t> order;
    std::vector<int> stage_of;

    if (kv_far_cells_ > 0 && model_.n_attn_layers() > 0) stage_kv_prefetch(0, pos0);

    for (int il = 0; il < g.n_layers; ++il) {
        const LayerWeights& lw = model_.layer(il);
        kernels::rms_norm_rows(pf_x_, lw.attn_norm, n_tok, (int) g.n_embd, g.eps, pf_x_norm_, stream_);
        prefill::q8::quantize(pf_x_norm_, n_tok, g.n_embd, g.n_embd, pf_q8_act_, stream_);

        if (lw.recurrent) {
            const int g_idx = model_.gdn_slot(il);
            float* st = gdn_state_ + (size_t) g_idx * gdn_state_stride_;
            float* hist = st + (size_t) g.gdn_state * g.gdn_v_heads * g.gdn_state;

            const prefill::q8::Segment seg[2] = {
                {lw.qkv.codes, C, lw.qkv.scales_t, pf_gdn_qkv_, C},
                {lw.gate_z.codes, V, lw.gate_z.scales_t, pf_gdn_z_, V},
            };
            prefill::q8::gemm_segmented(seg, 2, g.n_embd, pf_q8_act_, n_tok, prefill::q8::Epilogue::Store, stream_);
            kernels::bf16_rows_dot(pf_x_norm_, lw.ssm_ab, pf_gdn_ab_, n_tok, 2 * g.gdn_v_heads, g.n_embd, stream_);
            kernels::gdn_gates(pf_gdn_ab_, lw.ssm_dt, lw.ssm_a, pf_gdn_gate_, pf_gdn_beta_, n_tok, stream_,
                               g.gdn_v_heads);
            kernels::gdn_conv(hist, pf_gdn_qkv_, lw.ssm_conv1d, pf_gdn_h_, n_tok, stream_, g.gdn_v_heads);
            kernels::gdn_recurrence(st, pf_gdn_h_, pf_gdn_gate_, pf_gdn_beta_, pf_gdn_z_, lw.ssm_norm, g.eps,
                                    pf_gdn_work_, pf_gdn_y_, nullptr, n_tok, stream_, kernels::GdnGate::Silu, pf_gdn_yn_,
                                    nullptr, nullptr, g.gdn_v_heads);
            prefill::q8::quantize(pf_gdn_yn_, n_tok, V, V, pf_q8_act_, stream_);
            prefill::q8::gemm(lw.ssm_out.codes, lw.ssm_out.scales_t, g.n_embd, V, pf_q8_act_, n_tok, pf_x_, g.n_embd,
                              prefill::q8::Epilogue::Add, stream_);
        } else {
            const int a_idx = model_.attn_slot(il);
            const kernels::KvInt8 q8 = kv_int8_layer(a_idx);
            const kernels::KvFar far_kv = kv_far_layer(a_idx);
            const uint16_t* k_cache = q8.k ? nullptr : k_fp16_[(size_t) a_idx];
            const uint16_t* v_cache = q8.k ? nullptr : v_fp16_[(size_t) a_idx];

            const prefill::q8::Segment seg[3] = {
                {lw.q.codes, 2 * Q, lw.q.scales_t, pf_q_full_, 2 * Q},
                {lw.k.codes, KV, lw.k.scales_t, pf_k_, KV},
                {lw.v.codes, KV, lw.v.scales_t, pf_v_, KV},
            };
            prefill::q8::gemm_segmented(seg, 3, g.n_embd, pf_q8_act_, n_tok, prefill::q8::Epilogue::Store, stream_);
            kernels::attn_qk_prepare(pf_q_full_, pf_k_, pf_v_, lw.q_norm, lw.k_norm, g.eps, rope, pf_pos_dev_, n_tok,
                                     g.n_head, g.n_kv, pf_q_rot_, const_cast<uint16_t*>(k_cache),
                                     const_cast<uint16_t*>(v_cache), pos0, stream_, g.head_dim, true, 0, nullptr, q8,
                                     far_kv);
            const kernels::KvFar read_far = stage_kv_far(a_idx, pos0, n_tok);
            if (zha_active()) {
                const int64_t far_end = pos0 + n_tok - kv_resident_;
                if (far_end >= kZhaPage) {
                    const int done_pages = (int) (far_end / kZhaPage);
                    ZhaLayer& zl = zha_layers_[(size_t) a_idx];
                    if (done_pages > zl.built_host) {
                        zha_build_minmax_i8(far_kv.q8, (int64_t) zl.built_host * kZhaPage, zl.built_host,
                                            done_pages - zl.built_host, g.n_kv, zha_max_far_pages_, zl.k_min, zl.k_max,
                                            zl.built_dev, stream_);
                        zl.built_host = done_pages;
                    }
                }
            }
            kernels::KvInt8 attn_q8 = q8;
            if (model_.kv_format() == KvFormat::K8V4) {
                k8v4_pack_v(pf_v_, n_tok, g.n_kv, pos0, nullptr, kv_resident_, v_q4_[(size_t) a_idx],
                            kv_far_cells_ > 0 ? v_far_q4_d_[(size_t) a_idx] : nullptr, stream_);
                const int64_t near_cells = std::min(pos0 + n_tok, kv_resident_);
                k8v4_dequant_v_to_i8(v_q4_[(size_t) a_idx], near_cells * g.n_kv, pf_near_v_i8_, pf_near_vs_i8_,
                                     stream_);
                attn_q8.v = pf_near_v_i8_;
                attn_q8.vs = pf_near_vs_i8_;
                if (kv_far_cells_ > 0 && pos0 + n_tok > kv_resident_) {
                    const int64_t far_cells = pos0 + n_tok - kv_resident_;
                    cudaMemcpyAsync(pf_far_vq4_stage_, v_far_q4_h_[(size_t) a_idx],
                                    (size_t) far_cells * g.n_kv * kQ4RowBytes, cudaMemcpyHostToDevice, stream_);
                    k8v4_dequant_v_to_i8(pf_far_vq4_stage_, far_cells * g.n_kv, pf_kv_far_stage_.q8.v,
                                         pf_kv_far_stage_.q8.vs, stream_);
                }
            }
            kernels::gqa_prompt_attn(pf_q_rot_, k_cache, v_cache, g.n_head, g.n_kv, pos0, n_tok, pf_attn_out_, stream_,
                                     attn_q8, pf_gqa_split_, pf_gqa_split_floats_, read_far);
            if (kv_far_cells_ > 0) stage_kv_prefetch(a_idx + 1, pos0);
            if (model_.kv_format() == KvFormat::K8V4) {
                k8v4_inv_fwht256_inplace(pf_attn_out_, (int64_t) n_tok * g.n_head, stream_);
            }
            kernels::attn_gate(pf_attn_out_, pf_q_full_, pf_attn_gated_, n_tok, g.n_head, stream_);
            prefill::q8::quantize(pf_attn_gated_, n_tok, Q, Q, pf_q8_act_, stream_);
            prefill::q8::gemm(lw.o.codes, lw.o.scales_t, g.n_embd, Q, pf_q8_act_, n_tok, pf_x_, g.n_embd,
                              prefill::q8::Epilogue::Add, stream_);
        }

        // Post-attention norm + MoE + shared expert
        kernels::rms_norm_rows(pf_x_, lw.post_attn_norm, n_tok, (int) g.n_embd, g.eps, pf_x_norm_, stream_);
        kernels::RouterArgs ra;
        ra.n_expert = g.n_expert;
        ra.n_embd = g.n_embd;
        ra.k = g.n_used;
        ra.weight_scale = 1.0f;
        ra.gate = kernels::RouterGate::Softmax;
        kernels::f32_rows_dot(pf_x_norm_, lw.gate_inp, pf_router_logits_, n_tok, g.n_expert, g.n_embd, stream_);
        kernels::router_select(pf_router_logits_, nullptr, n_tok, ra, pf_router_ids_, pf_router_weights_, stream_);

        // Shared expert
        kernels::f32_rows_dot(pf_x_norm_, lw.shexp_gate_inp, pf_shexp_gate_, n_tok, 1, g.n_embd, stream_);
        prefill::q8::quantize(pf_x_norm_, n_tok, g.n_embd, g.n_embd, pf_q8_act_, stream_);
        const prefill::q8::Segment sseg[2] = {
            {lw.shexp_gate.codes, g.n_ff_shexp, lw.shexp_gate.scales_t, pf_shexp_g_, g.n_ff_shexp},
            {lw.shexp_up.codes, g.n_ff_shexp, lw.shexp_up.scales_t, pf_shexp_u_, g.n_ff_shexp},
        };
        prefill::q8::gemm_segmented(sseg, 2, g.n_embd, pf_q8_act_, n_tok, prefill::q8::Epilogue::Store, stream_);
        kernels::swiglu_scaled(pf_shexp_g_, pf_shexp_u_, nullptr, nullptr, pf_shexp_h_, n_tok, g.n_ff_shexp,
                               g.n_ff_shexp, stream_);
        prefill::q8::quantize(pf_shexp_h_, n_tok, g.n_ff_shexp, g.n_ff_shexp, pf_q8_act_, stream_);
        prefill::q8::gemm(lw.shexp_down.codes, lw.shexp_down.scales_t, g.n_embd, g.n_ff_shexp, pf_q8_act_, n_tok,
                          pf_shexp_out_, g.n_embd, prefill::q8::Epilogue::Store, stream_);

        // Routed experts via pipelined batched MMQ (kMmqGroup = 16 experts per launch, single H2D copy)
        const int total_pairs = n_tok * g.n_used;
        kernels::moe_sort(pf_router_ids_, n_tok, g.n_used, g.n_expert, pf_sort_scratch_, pf_bounds_, pf_sort_tok_,
                          pf_sort_dst_, pf_sort_exp_, stream_);
        cudaMemcpyAsync(pf_bounds_host_, pf_bounds_, (size_t) (g.n_expert + 1) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream_);
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            return {model::Status::Error, "qwen35moe: CUDA error in prefill moe_sort"};
        }

        prefill::mmq::quantize(pf_x_norm_, pf_sort_tok_, pf_xq_, lw.gu_type, g.n_embd, g.n_embd, total_pairs, stream_);

        order.clear();
        order.reserve((size_t) g.n_expert);
        for (int e = 0; e < g.n_expert; ++e) {
            if (pf_bounds_host_[e + 1] > pf_bounds_host_[e]) order.push_back(e);
        }
        const size_t n_act = order.size();
        const size_t ng = (n_act + kMmqGroup - 1) / kMmqGroup;
        for (size_t j = 0; j < n_act; ++j) pf_grp_bounds_host_[j] = pf_bounds_host_[order[j]];
        pf_grp_bounds_host_[n_act] = total_pairs;
        for (size_t grp = 0; grp < ng; ++grp) {
            for (size_t i = 0; i <= kMmqGroup; ++i) {
                pf_grp_bounds_host_[n_act + 1 + grp * (kMmqGroup + 1) + i] =
                    pf_grp_bounds_host_[std::min(n_act, grp * kMmqGroup + i)] - pf_grp_bounds_host_[grp * kMmqGroup];
            }
        }
        const size_t grp_b_count = n_act + 1 + ng * (kMmqGroup + 1);
        cudaMemcpyAsync(pf_grp_bounds_dev_, pf_grp_bounds_host_, grp_b_count * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_);

        stage_of.assign(n_act, -1);
        auto stage_one = [&](size_t j) -> bool {
            const int e = order[j];
            if (model_.tier()->locate(il, e).dev != nullptr) return true;
            const uint8_t* hblob = model_.tier()->host_blob(il, e);
            if (!hblob) {
                err = "qwen35moe: missing expert blob in prefill (il=" + std::to_string(il) +
                      " e=" + std::to_string(e) + " n_act=" + std::to_string(n_act) + ")";
                return false;
            }
            const int sl = stage_next;
            stage_next = (stage_next + 1) % kStageSlots;
            if (stage_live[sl]) cudaStreamWaitEvent(pf_copy_stream_, pf_used_[used_of[sl]], 0);
            cudaMemcpyAsync(pf_stage_dev_ + (size_t) sl * max_stride, hblob, lw.blob_bytes, cudaMemcpyHostToDevice,
                            pf_copy_stream_);
            cudaEventRecord(pf_copied_[sl], pf_copy_stream_);
            stage_live[sl] = true;
            stage_of[j] = sl;
            return true;
        };

        const size_t lookahead = (size_t) (kStageSlots - kMmqGroup - 1);
        size_t staged = 0;
        const auto nl = kernels::native_expert_layout(lw.gu_type, lw.d_type, g.n_embd, g.n_ff_exp);
        const size_t gu_stride = prefill::mmq::gu_slot_bytes(lw.gu_type, lw.gu_type, g.n_ff_exp, g.n_embd);
        const size_t d_stride = prefill::mmq::matrix_bytes(lw.d_type, g.n_embd, g.n_ff_exp);
        const size_t gate_bytes = nl.up_off;
        const size_t up_bytes = nl.down_off - nl.up_off;
        const size_t d_bytes = nl.bytes - nl.down_off;

        for (size_t grp = 0; grp < ng; ++grp) {
            const size_t j0 = grp * kMmqGroup;
            const size_t j1 = std::min(n_act, j0 + kMmqGroup);
            const int ngx = (int) (j1 - j0);
            while (staged < n_act && staged <= (j1 - 1) + lookahead) {
                if (!stage_one(staged++)) return {model::Status::Error, err};
            }

            prefill::mmq::GatherGroup gg;
            gg.first = 0;
            gg.n = ngx;
            int gg_slots[kMmqGroup];
            int gg_nslots = 0;
            for (int q = 0; q < ngx; ++q) {
                const size_t j = j0 + (size_t) q;
                const int sl = stage_of[j];
                if (sl < 0) {
                    gg.blob[q] = model_.tier()->locate(il, order[j]).dev;
                } else {
                    gg.blob[q] = pf_stage_dev_ + (size_t) sl * max_stride;
                    gg_slots[gg_nslots++] = sl;
                }
            }
            if (gg_nslots > 0) {
                cudaStreamWaitEvent(stream_, pf_copied_[gg_slots[gg_nslots - 1]], 0);
            }
            if (!prefill::mmq::gather_native_group(gg, nl.up_off, gate_bytes, nl.down_off, d_bytes, pf_grp_gu_,
                                                   gu_stride, pf_grp_d_, d_stride, stream_, 0, nullptr, up_bytes)) {
                for (int q = 0; q < ngx; ++q) {
                    const uint8_t* b = gg.blob[q];
                    prefill::mmq::gather_native(b, b + nl.up_off, gate_bytes, b + nl.down_off, d_bytes,
                                                pf_grp_gu_ + (size_t) q * gu_stride,
                                                pf_grp_d_ + (size_t) q * d_stride, stream_, nullptr, nullptr, up_bytes);
                }
            }
            if (gg_nslots > 0) {
                const int rel = gg_slots[gg_nslots - 1];
                cudaEventRecord(pf_used_[rel], stream_);
                for (int i = 0; i < gg_nslots; ++i) used_of[gg_slots[i]] = rel;
            }

            cudaMemsetAsync(pf_grp_gu_ + (size_t) ngx * gu_stride, 0, max_pad, stream_);
            cudaMemsetAsync(pf_grp_d_ + (size_t) ngx * d_stride, 0, max_pad, stream_);

            const int32_t r0 = pf_grp_bounds_host_[j0];
            const int32_t nr = pf_grp_bounds_host_[j1] - r0;
            int64_t maxr = 0;
            for (size_t j = j0; j < j1; ++j) {
                maxr = std::max<int64_t>(maxr, pf_grp_bounds_host_[j + 1] - pf_grp_bounds_host_[j]);
            }

            prefill::mmq::Product gu;
            gu.w = pf_grp_gu_;
            gu.type = lw.gu_type;
            gu.w_rows = 2 * g.n_ff_exp;
            gu.w_cols = g.n_embd;
            gu.expert_bytes = gu_stride;
            gu.n = ngx;
            gu.xq = pf_xq_;
            gu.bounds = pf_grp_bounds_dev_ + j0;
            gu.ids = pf_id_map_dev_;
            gu.total_rows = total_pairs;
            gu.max_rows = maxr;
            gu.dst = pf_moe_gu_;
            gu.ld_dst = 2 * g.n_ff_exp;
            mmq_ctx_->run(gu, stream_);

            kernels::swiglu_scaled(pf_moe_gu_ + (size_t) r0 * 2 * g.n_ff_exp,
                                   pf_moe_gu_ + (size_t) r0 * 2 * g.n_ff_exp + g.n_ff_exp, nullptr, nullptr, pf_moe_h_,
                                   nr, g.n_ff_exp, 2 * g.n_ff_exp, stream_);
            prefill::mmq::quantize(pf_moe_h_, nullptr, pf_moe_hq_, lw.d_type, g.n_ff_exp, g.n_ff_exp, nr, stream_);

            prefill::mmq::Product dn;
            dn.w = pf_grp_d_;
            dn.type = lw.d_type;
            dn.w_rows = g.n_embd;
            dn.w_cols = g.n_ff_exp;
            dn.expert_bytes = d_stride;
            dn.n = ngx;
            dn.xq = pf_moe_hq_;
            dn.bounds = pf_grp_bounds_dev_ + (n_act + 1) + grp * (kMmqGroup + 1);
            dn.ids = pf_sort_dst_ + r0;
            dn.total_rows = nr;
            dn.max_rows = maxr;
            dn.dst = pf_moe_out_;
            dn.ld_dst = g.n_embd;
            mmq_ctx_->run(dn, stream_);
        }

        launch_moe_reduce_add(pf_moe_out_, pf_router_weights_, n_tok, g.n_used, (int) g.n_embd, pf_shexp_out_,
                              pf_shexp_gate_, pf_x_, stream_);
    }

    if (model_.mtp().present && max_win_ > 1 && n_tok > 0) {
        if (tokens_host && n_tok > 1) {
            // Keep MTP KV aligned for the final prefill tokens (last <= max_win_ tokens)
            const int tail_n = std::min(n_tok - 1, max_win_);
            const int start_t = n_tok - tail_n;
            cudaMemcpyAsync(mtp_prev_tok_, tokens_host + start_t, (size_t) tail_n * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream_);
            for (int t = 0; t < tail_n; ++t) {
                if (auto res = forward_mtp_tokens(mtp_prev_tok_ + t, pf_x_ + (size_t) (start_t + t - 1) * g.n_embd, 1,
                                                  pos0 + start_t + t, nullptr, nullptr);
                    !res.ok()) {
                    return res;
                }
            }
        }
        cudaMemcpyAsync(h_last_, pf_x_ + (size_t) (n_tok - 1) * g.n_embd, (size_t) g.n_embd * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream_);
        h_last_valid_ = true;
        h_last_pos_ = pos0 + n_tok - 1;
    }
    if (zha_active()) zha_committed_pos_ = pos0 + n_tok;

    if (const cudaError_t ce = cudaStreamSynchronize(stream_); ce != cudaSuccess) {
        basalt::log::error("basalt qwen35moe", "CUDA error in prefill: %s", cudaGetErrorString(ce));
        return {model::Status::Error, std::string("qwen35moe: CUDA error in prefill: ") + cudaGetErrorString(ce)};
    }
    return {};
}

model::Result Qwen35MoeSession::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens <= 0) return {};
    if (r.pos + r.n_tokens > model_.context()) {
        return {model::Status::Refused, "qwen35moe: context length exceeded"};
    }
    reset_if_pos0(r.pos);
    std::string err;
    if (!ensure_kv(r.pos + r.n_tokens, err)) return {model::Status::Error, err};
    if (!ensure_prefill_ws(std::min<int64_t>(kChunk, r.n_tokens), err)) return {model::Status::Error, err};
    const int step = std::max(1, (int) pf_cap_);
    int done = 0;
    while (done < r.n_tokens) {
        if (r.stop && r.stop()) break;
        const int n = std::min(step, r.n_tokens - done);
        if (auto res = forward_prefill_rows(r.tokens + done, nullptr, n, r.pos + done, nullptr); !res.ok()) {
            return res;
        }
        done += n;
        if (r.progress) r.progress(done);
    }
    if (!r.more) end_prompt();
    return {};
}

model::Result Qwen35MoeSession::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                             model::ImageGrid& grid) {
    if (!model_.flags().vision) {
        return {model::Status::NotImplemented, "qwen35moe: vision not enabled (pass --vision)"};
    }
    vision::Image img;
    std::string err;
    if (!vision::decode_image(data, bytes, img, err)) {
        return {model::Status::Error, "qwen35moe: image decode: " + err};
    }
    vision::Geometry vg;
    const vision::Size canvas = vision::fit_size(img.w, img.h, vg);
    const vision::Image resized = vision::to_canvas(img, canvas);
    std::vector<float> planar, patches;
    vision::normalize_planar(resized, planar);
    vision::patchify(planar, canvas, vg, patches);

    const int merge_px = vg.patch * vg.merge;
    grid.nx = canvas.w / merge_px;
    grid.ny = canvas.h / merge_px;
    n_rows = grid.nx * grid.ny;

    if (model_.vision_cpu()) {
        if (!model_.cpu_encoder()->encode(patches, canvas, rows)) {
            return {model::Status::Error, "qwen35moe: CPU vision encode failed"};
        }
    } else if (!model_.vision_attach(n_rows, err)) {
        basalt::log::warn("basalt qwen35moe", "vision: GPU attach failed (%s); falling back to CPU encoder",
                          err.c_str());
        std::string cpu_err;
        vision::CpuEncoder* cenc = model_.ensure_cpu_encoder(cpu_err);
        if (!cenc || !cenc->encode(patches, canvas, rows)) {
            return {model::Status::Error, err + " (CPU fallback failed: " + cpu_err + ")"};
        }
    } else {
        if (!model_.cuda_encoder()->encode(patches, canvas, rows)) {
            const std::string e = model_.cuda_encoder()->last_error();
            model_.vision_detach();
            return {model::Status::Error, "qwen35moe: CUDA vision encode: " + e};
        }
    }
    return {};
}

model::Result Qwen35MoeSession::encode_patches(const std::vector<float>& patches, int w, int h,
                                               std::vector<float>& rows) {
    if (!model_.flags().vision) {
        return {model::Status::NotImplemented, "qwen35moe: vision not enabled"};
    }
    const int n_rows = (w / 32) * (h / 32);
    std::string err;
    if (model_.vision_cpu()) {
        if (!model_.cpu_encoder()->encode(patches, {w, h}, rows)) {
            return {model::Status::Error, "qwen35moe: CPU vision encode_patches failed"};
        }
    } else if (!model_.vision_attach(n_rows, err)) {
        basalt::log::warn("basalt qwen35moe", "vision: GPU attach failed (%s); falling back to CPU encoder",
                          err.c_str());
        std::string cpu_err;
        vision::CpuEncoder* cenc = model_.ensure_cpu_encoder(cpu_err);
        if (!cenc || !cenc->encode(patches, {w, h}, rows)) {
            return {model::Status::Error, err + " (CPU fallback failed: " + cpu_err + ")"};
        }
    } else {
        if (!model_.cuda_encoder()->encode(patches, {w, h}, rows)) {
            const std::string e = model_.cuda_encoder()->last_error();
            model_.vision_detach();
            return {model::Status::Error, "qwen35moe: CUDA vision encode: " + e};
        }
    }
    return {};
}

void Qwen35MoeSession::images_done() { model_.vision_detach(); }

model::Result Qwen35MoeSession::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid) {
    if (n_rows <= 0) return {};
    if (pos + n_rows > model_.context()) {
        return {model::Status::Refused, "qwen35moe: context length exceeded"};
    }
    reset_if_pos0(pos);
    std::string err;
    if (!ensure_kv(pos + n_rows, err)) return {model::Status::Error, err};
    if (!ensure_prefill_ws(std::min<int64_t>(kChunk, n_rows), err)) return {model::Status::Error, err};
    const Geometry& g = model_.geo();
    const int64_t p = pos + rope_delta_;
    const int nx = grid.nx > 0 ? grid.nx : 0, ny = grid.ny > 0 ? grid.ny : 0;
    const bool is_grid = nx > 0 && ny > 0 && (int64_t) nx * ny == n_rows;
    const int step = std::max(1, (int) pf_cap_);
    std::vector<int32_t> pos3;
    for (int at = 0; at < n_rows;) {
        const int n = std::min(step, n_rows - at);
        pos3.resize((size_t) n * 3);
        for (int t = 0; t < n; ++t) {
            const int j = at + t;
            pos3[(size_t) t * 3 + 0] = (int32_t) (is_grid ? p : p + j);
            pos3[(size_t) t * 3 + 1] = (int32_t) (is_grid ? p + j / nx : p + j);
            pos3[(size_t) t * 3 + 2] = (int32_t) (is_grid ? p + j % nx : p + j);
        }
        if (auto res = forward_prefill_rows(nullptr, rows + (size_t) at * g.n_embd, n, pos + at, pos3.data()); !res.ok()) {
            return res;
        }
        at += n;
    }
    if (is_grid) rope_delta_ += std::max(nx, ny) - n_rows;
    return {};
}

bool Qwen35MoeSession::upload_logit_bias(float*& dst_dev, const float* host_bias, std::string& err) {
    const core::OnDevice dev_guard(model_.device());
    const size_t bytes = (size_t) model_.geo().n_vocab * sizeof(float);
    if (!dst_dev) {
        dst_dev = reinterpret_cast<float*>(dev_alloc(bytes, err, "logit_bias"));
        if (!dst_dev) return false;
    }
    if (const cudaError_t ce = cudaMemcpyAsync(dst_dev, host_bias, bytes, cudaMemcpyHostToDevice, stream_);
        ce != cudaSuccess) {
        err = std::string("qwen35moe: logit_bias H2D failed: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool Qwen35MoeSession::upload_allow_mask(uint32_t*& dst_dev, const uint32_t* host_mask, std::string& err) {
    const core::OnDevice dev_guard(model_.device());
    const size_t bytes = (((size_t) model_.geo().n_vocab + 31u) / 32u) * sizeof(uint32_t);
    if (!dst_dev) {
        dst_dev = reinterpret_cast<uint32_t*>(dev_alloc(bytes, err, "allow_mask"));
        if (!dst_dev) return false;
    }
    if (const cudaError_t ce = cudaMemcpyAsync(dst_dev, host_mask, bytes, cudaMemcpyHostToDevice, stream_);
        ce != cudaSuccess) {
        err = std::string("qwen35moe: allow_mask H2D failed: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

model::Result Qwen35MoeSession::set_logit_bias(const float* bias) {
    logit_bias_on_ = (bias != nullptr);
    if (!logit_bias_on_) return {};
    std::string err;
    if (!upload_logit_bias(logit_bias_dev_, bias, err)) return {model::Status::Error, err};
    return {};
}

model::Result Qwen35MoeSession::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    if (row < 0 || row >= last_win_rows_) {
        return {model::Status::Error, "qwen35moe: resample_row out of range"};
    }
    const core::OnDevice dev_guard(model_.device());
    const Geometry& g = model_.geo();
    if (allow_mask) {
        std::string err;
        if (!upload_allow_mask(allow_mask_dev_, allow_mask, err)) return {model::Status::Error, err};
    }
    if (bias) {
        std::string err;
        if (!upload_logit_bias(mask_bias_dev_, bias, err)) return {model::Status::Error, err};
    }
    kernels::SamplerParams sp = last_sampling_;
    sp.logit_bias = bias ? mask_bias_dev_ : (logit_bias_on_ ? logit_bias_dev_ : nullptr);
    sp.allow_mask = allow_mask ? allow_mask_dev_ : nullptr;
    sp.counter += (uint64_t) row;
    sp.n_drawn = 0;
    const int32_t* hist_ptr =
        (last_history_len_ > 0 && history_dev_) ? history_dev_ + (size_t) row * last_history_len_ : nullptr;
    kernels::sample_tokens(logits_ + (size_t) row * g.n_vocab, 1, (int) g.n_vocab, hist_ptr, last_history_len_, sp,
                           pick_dev_, stream_);
    cudaMemcpyAsync(&token, pick_dev_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    if (const cudaError_t ce = cudaStreamSynchronize(stream_); ce != cudaSuccess) {
        basalt::log::error("basalt qwen35moe", "CUDA error in resample_row: %s", cudaGetErrorString(ce));
        return {model::Status::Error, std::string("qwen35moe: CUDA error in resample_row: ") + cudaGetErrorString(ce)};
    }
    return {};
}

model::Result Qwen35MoeSession::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n <= 0 || row0 + n > last_win_rows_) {
        return {model::Status::Error, "qwen35moe: row_logprobs out of range"};
    }
    const core::OnDevice dev_guard(model_.device());
    const Geometry& g = model_.geo();
    const size_t scr_f = kernels::row_logprobs_scratch_floats(n, (int) g.n_vocab);
    float* scr = nullptr;
    int32_t* picks_dev = nullptr;
    float* out_dev = nullptr;
    if (cudaMalloc(&scr, scr_f * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&picks_dev, (size_t) n * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&out_dev, (size_t) n * kernels::kLogprobStride * sizeof(float)) != cudaSuccess) {
        cudaFree(scr); cudaFree(picks_dev); cudaFree(out_dev);
        return {model::Status::Error, "qwen35moe: OOM in row_logprobs"};
    }
    cudaMemcpyAsync(picks_dev, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    kernels::row_logprobs(logits_ + (size_t) row0 * g.n_vocab, n, (int) g.n_vocab, picks_dev, top, out_dev, scr,
                          stream_);
    cudaMemcpyAsync(out, out_dev, (size_t) n * kernels::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    const cudaError_t ce = cudaStreamSynchronize(stream_);
    cudaFree(scr);
    cudaFree(picks_dev);
    cudaFree(out_dev);
    if (ce != cudaSuccess) {
        basalt::log::error("basalt qwen35moe", "CUDA error in row_logprobs: %s", cudaGetErrorString(ce));
        return {model::Status::Error, std::string("qwen35moe: CUDA error in row_logprobs: ") + cudaGetErrorString(ce)};
    }
    return {};
}

model::Result Qwen35MoeSession::copy_logits(int row, float* out) {
    if (row < 0 || row >= last_win_rows_) {
        return {model::Status::Error, "qwen35moe: copy_logits out of range"};
    }
    const core::OnDevice dev_guard(model_.device());
    const Geometry& g = model_.geo();
    cudaMemcpyAsync(out, logits_ + (size_t) row * g.n_vocab, (size_t) g.n_vocab * sizeof(float), cudaMemcpyDeviceToHost,
                    stream_);
    if (const cudaError_t ce = cudaStreamSynchronize(stream_); ce != cudaSuccess) {
        basalt::log::error("basalt qwen35moe", "CUDA error in copy_logits: %s", cudaGetErrorString(ce));
        return {model::Status::Error, std::string("qwen35moe: CUDA error in copy_logits: ") + cudaGetErrorString(ce)};
    }
    return {};
}

size_t Qwen35MoeSession::running_bytes() const {
    const Geometry& g = model_.geo();
    return 24 + gdn_state_bytes_ + (h_last_ ? (size_t) g.n_embd * sizeof(float) : 0);
}

model::Result Qwen35MoeSession::running_state(int64_t pos, bool save, core::RunningState& s) {
    (void) save;
    const Geometry& g = model_.geo();
    s.head.resize(24);
    std::memcpy(s.head.data(), &pos, sizeof(int64_t));
    std::memcpy(s.head.data() + 8, &rope_delta_, sizeof(int64_t));
    s.head[16] = h_last_valid_ ? 1 : 0;
    s.regions.clear();
    s.regions.push_back({gdn_state_, gdn_state_bytes_});
    if (h_last_) s.regions.push_back({h_last_, (size_t) g.n_embd * sizeof(float)});
    s.stream = stream_;
    return {};
}

model::Result Qwen35MoeSession::running_restored(int64_t pos, const uint8_t* head) {
    if (head) {
        std::memcpy(&rope_delta_, head + 8, sizeof(int64_t));
        h_last_valid_ = (head[16] != 0);
        h_last_pos_ = pos > 0 ? pos - 1 : -1;
    }
    return {};
}

size_t Qwen35MoeSession::cells_bytes(int64_t positions) const {
    if (positions <= 0) return 0;
    const Geometry& g = model_.geo();
    const int64_t row_elems = (int64_t) g.n_kv * g.head_dim;
    size_t per_pos = 0;
    if (model_.kv_format() == KvFormat::Int8) {
        per_pos = 2 * (kernels::kv_code_bytes((size_t) row_elems, false) +
                       kernels::kv_scale_bytes((size_t) row_elems, false));
    } else if (model_.kv_format() == KvFormat::K8V4) {
        per_pos = kernels::kv_code_bytes((size_t) row_elems, false) +
                  kernels::kv_scale_bytes((size_t) row_elems, false) + (size_t) g.n_kv * kQ4RowBytes;
    } else {
        per_pos = 2 * (size_t) row_elems * sizeof(uint16_t);
    }
    return (size_t) n_kv_layers_ * (size_t) positions * per_pos;
}

model::Result Qwen35MoeSession::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    const core::OnDevice dev_guard(model_.device());
    const Geometry& g = model_.geo();
    const int64_t row_elems = (int64_t) g.n_kv * g.head_dim;
    const int64_t near_n = std::min(positions, kv_resident_);
    const int64_t far_n = positions > kv_resident_ ? positions - kv_resident_ : 0;
    kv.resize((size_t) n_kv_layers_);
    auto d2h = [&](core::ConversationBuffer& buf, const void* near_dev, size_t near_b,
                   const void* far_host, size_t far_b) {
        buf.resize(near_b + far_b);
        if (near_b > 0) {
            const uint8_t* src = static_cast<const uint8_t*>(near_dev);
            buf.visit(0, near_b, [&](uint8_t* p, size_t n, size_t at) {
                cudaMemcpyAsync(p, src + at, n, cudaMemcpyDeviceToHost, stream_);
                return true;
            });
        }
        if (far_b > 0) {
            const uint8_t* src = static_cast<const uint8_t*>(far_host);
            buf.visit(near_b, far_b, [&](uint8_t* p, size_t n, size_t at) {
                std::memcpy(p, src + at, n);
                return true;
            });
        }
    };
    for (int i = 0; i < n_kv_layers_; ++i) {
        auto& dst = kv[(size_t) i];
        dst.cells = positions;
        dst.heads = g.n_kv;
        dst.head_dim = g.head_dim;
        dst.page_size = 1;
        if (model_.kv_format() == KvFormat::Int8 || model_.kv_format() == KvFormat::K8V4) {
            const bool k8v4 = (model_.kv_format() == KvFormat::K8V4);
            const size_t ncb = kernels::kv_code_bytes((size_t) near_n * row_elems, false);
            const size_t nsb = kernels::kv_scale_bytes((size_t) near_n * row_elems, false);
            const size_t fcb = kernels::kv_code_bytes((size_t) far_n * row_elems, false);
            const size_t fsb = kernels::kv_scale_bytes((size_t) far_n * row_elems, false);
            d2h(dst.k, k_i8_[(size_t) i], ncb, far_n > 0 ? k_far_i8_h_[(size_t) i] : nullptr, fcb);
            d2h(dst.k_scale, ks_i8_[(size_t) i], nsb, far_n > 0 ? ks_far_i8_h_[(size_t) i] : nullptr, fsb);
            if (!k8v4) {
                d2h(dst.v, v_i8_[(size_t) i], ncb, far_n > 0 ? v_far_i8_h_[(size_t) i] : nullptr, fcb);
                d2h(dst.v_scale, vs_i8_[(size_t) i], nsb, far_n > 0 ? vs_far_i8_h_[(size_t) i] : nullptr, fsb);
            } else {
                const size_t nvb = (size_t) near_n * (size_t) g.n_kv * kQ4RowBytes;
                const size_t fvb = (size_t) far_n * (size_t) g.n_kv * kQ4RowBytes;
                d2h(dst.v, v_q4_[(size_t) i], nvb, far_n > 0 ? v_far_q4_h_[(size_t) i] : nullptr, fvb);
                dst.v_scale.resize(0);
            }
        } else {
            const size_t nb = (size_t) near_n * row_elems * sizeof(uint16_t);
            const size_t fb = (size_t) far_n * row_elems * sizeof(uint16_t);
            d2h(dst.k, k_fp16_[(size_t) i], nb, far_n > 0 ? k_far_fp16_h_[(size_t) i] : nullptr, fb);
            d2h(dst.v, v_fp16_[(size_t) i], nb, far_n > 0 ? v_far_fp16_h_[(size_t) i] : nullptr, fb);
        }
    }
    if (const cudaError_t ce = cudaStreamSynchronize(stream_); ce != cudaSuccess) {
        basalt::log::error("basalt qwen35moe", "CUDA error in save_cells: %s", cudaGetErrorString(ce));
        return {model::Status::Error, std::string("qwen35moe: CUDA error in save_cells: ") + cudaGetErrorString(ce)};
    }
    return {};
}

model::Result Qwen35MoeSession::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if ((int) kv.size() != n_kv_layers_) {
        return {model::Status::Error, "qwen35moe: restore_cells layer count mismatch"};
    }
    const core::OnDevice dev_guard(model_.device());
    std::string err;
    if (!ensure_kv(positions, err)) return {model::Status::Error, err};
    const Geometry& g = model_.geo();
    const int64_t row_elems = (int64_t) g.n_kv * g.head_dim;
    const int64_t near_n = std::min(positions, kv_resident_);
    const int64_t far_n = positions > kv_resident_ ? positions - kv_resident_ : 0;
    auto h2d = [&](void* near_dev, size_t near_b, void* far_host, size_t far_b, const core::ConversationBuffer& buf) {
        if (near_b > 0) {
            uint8_t* dst = static_cast<uint8_t*>(near_dev);
            buf.visit(0, near_b, [&](const uint8_t* p, size_t n, size_t at) {
                cudaMemcpyAsync(dst + at, p, n, cudaMemcpyHostToDevice, stream_);
                return true;
            });
        }
        if (far_b > 0) {
            uint8_t* dst = static_cast<uint8_t*>(far_host);
            buf.visit(near_b, far_b, [&](const uint8_t* p, size_t n, size_t at) {
                std::memcpy(dst + at, p, n);
                return true;
            });
        }
    };
    for (int i = 0; i < n_kv_layers_; ++i) {
        const auto& src = kv[(size_t) i];
        if (model_.kv_format() == KvFormat::Int8 || model_.kv_format() == KvFormat::K8V4) {
            const bool k8v4 = (model_.kv_format() == KvFormat::K8V4);
            const size_t ncb = kernels::kv_code_bytes((size_t) near_n * row_elems, false);
            const size_t nsb = kernels::kv_scale_bytes((size_t) near_n * row_elems, false);
            const size_t fcb = kernels::kv_code_bytes((size_t) far_n * row_elems, false);
            const size_t fsb = kernels::kv_scale_bytes((size_t) far_n * row_elems, false);
            h2d(k_i8_[(size_t) i], ncb, far_n > 0 ? k_far_i8_h_[(size_t) i] : nullptr, fcb, src.k);
            h2d(ks_i8_[(size_t) i], nsb, far_n > 0 ? ks_far_i8_h_[(size_t) i] : nullptr, fsb, src.k_scale);
            if (!k8v4) {
                h2d(v_i8_[(size_t) i], ncb, far_n > 0 ? v_far_i8_h_[(size_t) i] : nullptr, fcb, src.v);
                h2d(vs_i8_[(size_t) i], nsb, far_n > 0 ? vs_far_i8_h_[(size_t) i] : nullptr, fsb, src.v_scale);
            } else {
                const size_t nvb = (size_t) near_n * (size_t) g.n_kv * kQ4RowBytes;
                const size_t fvb = (size_t) far_n * (size_t) g.n_kv * kQ4RowBytes;
                h2d(v_q4_[(size_t) i], nvb, far_n > 0 ? v_far_q4_h_[(size_t) i] : nullptr, fvb, src.v);
            }
        } else {
            const size_t nb = (size_t) near_n * row_elems * sizeof(uint16_t);
            const size_t fb = (size_t) far_n * row_elems * sizeof(uint16_t);
            h2d(k_fp16_[(size_t) i], nb, far_n > 0 ? k_far_fp16_h_[(size_t) i] : nullptr, fb, src.k);
            h2d(v_fp16_[(size_t) i], nb, far_n > 0 ? v_far_fp16_h_[(size_t) i] : nullptr, fb, src.v);
        }
    }
    mtp_kv_lo_ = -1;
    if (zha_active()) {
        const int done_pages = (int) (far_n / kZhaPage);
        for (int i = 0; i < model_.n_attn_layers(); ++i) {
            ZhaLayer& zl = zha_layers_[(size_t) i];
            zha_cache_clear(zl, g.n_kv, zha_max_far_pages_, kZhaPoolPages, true, stream_);
            if (done_pages > 0) {
                const kernels::KvFar fk = kv_far_layer(i);
                zha_build_minmax_i8(fk.q8, 0, 0, done_pages, g.n_kv, zha_max_far_pages_, zl.k_min, zl.k_max,
                                    zl.built_dev, stream_);
                zl.built_host = done_pages;
            }
        }
        zha_committed_pos_ = positions;
    }
    if (const cudaError_t ce = cudaStreamSynchronize(stream_); ce != cudaSuccess) {
        basalt::log::error("basalt qwen35moe", "CUDA error in restore_cells: %s", cudaGetErrorString(ce));
        return {model::Status::Error, std::string("qwen35moe: CUDA error in restore_cells: ") + cudaGetErrorString(ce)};
    }
    return {};
}

model::ModelSession::ExpertCounts Qwen35MoeSession::expert_counts() const {
    ExpertCounts ec;
    if (model_.tier()) {
        ec.hits = model_.tier()->hits();
        ec.lookups = model_.tier()->lookups();
        ec.offloaded = model_.tier()->offloaded();
        ec.files = model_.tier()->file_lookups();
    }
    return ec;
}

std::vector<model::ModelSession::CardExperts> Qwen35MoeSession::experts_by_card() const {
    std::vector<CardExperts> out;
    if (model_.tier()) {
        for (const auto& cs : model_.tier()->slots_by_card()) {
            out.push_back({cs.device, cs.slots, cs.bytes});
        }
    }
    return out;
}

std::string Qwen35MoeSession::info_words() const {
    std::ostringstream ss;
    const char* kv_str = model_.kv_format() == KvFormat::K8V4
                             ? "k8v4"
                             : (model_.kv_format() == KvFormat::Int8 ? "int8" : "fp16");
    ss << "kv=" << kv_str
       << " ctx=" << model_.context();
    if (kv_far_cells_ > 0) ss << " kv_res=" << kv_resident_;
    ss << " mtp=" << (model_.mtp().present ? 1 : 0)
       << " spec=" << max_win_;
    return ss.str();
}

}  // namespace basalt::models::qwen35moe
