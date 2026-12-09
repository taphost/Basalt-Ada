#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_vocab.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {

/// Block-diffusion drafter (DFlash2) for qwen4exp: 5 causal sliding-window layers (window=2048, block=8),
/// tapping 5 target layers' post-HC-attention mixed residuals and proposing 7 parallel tokens per step.
class QfnDflash2 {
public:
    static constexpr int kMaxTargets = 8;
    static constexpr int kRingExtra = 16;

    QfnDflash2() = default;
    ~QfnDflash2();
    QfnDflash2(const QfnDflash2&) = delete;
    QfnDflash2& operator=(const QfnDflash2&) = delete;

    static bool present(const ModelFile& mf);
    static bool plan_bytes(const ModelFile& mf, const ModelGeometry& g, int max_verify_S,
                           uint64_t& out_bytes, std::string& err, int n_slots = 0);

    bool load(const ModelFile& mf, const ModelGeometry& g, const NativeHead* head,
              int max_verify_S, LoadPlan& reads, std::string& err, int n_slots = 0);
    bool finish(std::string& err);

    /// Note prompt tokens into the DFlash2 listed-head context ring (no-op in Whole mode).
    void note_prompt(const int32_t* ids, int64_t n);
    void note_prompt(const int64_t* ids, int64_t n);

    bool loaded() const { return loaded_; }
    int main_store() const { return n_slots_; }
    int num_stores() const { return (int) stores_.size(); }
    int block_size() const { return block_size_; }
    int max_drafts() const { return std::max(0, block_size_ - 1); }
    int max_verify_S() const { return max_verify_S_; }
    int selector_top_k() const { return selector_top_k_; }
    const int32_t* last_ids_dev(int store = -1) const {
        const int st = store < 0 ? n_slots_ : store;
        return d_out_ids_ ? d_out_ids_ + (size_t) st * (size_t) std::max(1, block_size_ - 1) : nullptr;
    }
    const int32_t* last_q_ids_dev(int store = -1) const {
        const int st = store < 0 ? n_slots_ : store;
        return d_q_ids_ ? d_q_ids_ + (size_t) st * (size_t) std::max(1, block_size_ - 1) * (size_t) selector_top_k_ : nullptr;
    }
    const float* last_q_p_dev(int store = -1) const {
        const int st = store < 0 ? n_slots_ : store;
        return d_q_p_ ? d_q_p_ + (size_t) st * (size_t) std::max(1, block_size_ - 1) * (size_t) selector_top_k_ : nullptr;
    }
    int sliding_window() const { return sliding_window_; }
    int tap_slot(int layer) const;

    /// Device pointer [max_verify_S][hidden_size] written by Verifier on tapped layers.
    float* verify_tap_ptr(int slot);

    /// Commit `n_accepted` tapped rows from verify_tap_ptr(0..4) into DFlash2 KV at [pos0, pos0 + n_accepted).
    bool commit_verify(int n_accepted, int64_t pos0, cudaStream_t stream, std::string& err, int store = -1);

    /// Commit `n_rows` tapped rows asynchronously on commit_stream_ once `after` completes, overlapping the LM head.
    bool commit_after(cudaEvent_t after, int n_rows, int64_t pos0, cudaStream_t join_stream, std::string& err,
                      int store = -1);
    /// Trim committed KV range after `commit_after` to the `n_kept` actually accepted rows.
    void note_commit_kept(int n_kept, int64_t pos0, int store = -1);
    /// Warm commit_stream_ kernels on an idle device at startup so lazy module loads never stall a live window.
    bool warm_commit(cudaStream_t stream, std::string& err);
    /// Join any in-flight commit_stream_ work onto `stream`.
    bool join_commit(cudaStream_t stream, std::string& err);

    struct CommitSeg {
        int store = 0;
        int row0 = 0;
        int count = 0;
        int64_t pos0 = 0;
    };
    /// Commit accepted rows of multiple batch slots in one pass into each segment's own store.
    bool commit_verify_batch(const CommitSeg* segs, int n_segs, int total_rows, cudaStream_t stream, std::string& err);

    /// Tap BF16 mixed residuals during batched prefill, keeping only [max(0, prompt_end - sliding_window), prompt_end).
    bool prefill_tap_bf16(int slot, const uint16_t* mixed_bf, int64_t T, int64_t p0, int64_t prompt_end,
                          cudaStream_t stream, std::string& err);

    /// Commit the overlapping tail of prefill chunk [p0, p0 + T) into DFlash2 KV.
    bool commit_prefill(int64_t p0, int64_t T, int64_t prompt_end, cudaStream_t stream, std::string& err,
                        int store = -1);

    /// Run 5-layer causal block-diffusion drafting from `anchor` at `pos`, writing up to `max_drafts` tokens + confidences.
    bool draft(int32_t anchor, int64_t pos, int max_drafts, int32_t* out_ids, float* out_probs,
               cudaStream_t stream, std::string& err, float temp = 0.0f, uint64_t seed = 0, int store = -1);

    /// Split draft into async GPU launch + wait so caller can overlap host emit/commit/adapt with GPU drafting.
    bool draft_launch(int32_t anchor, int64_t pos, int max_drafts, cudaStream_t stream, std::string& err,
                      float temp = 0.0f, uint64_t seed = 0, int store = -1);
    bool draft_wait(int max_drafts, int32_t* out_ids, float* out_probs, cudaStream_t stream, std::string& err,
                    int store = -1);

    struct DraftReq {
        int store = 0;
        int32_t anchor = 0;
        int64_t pos = 0;
        int max_drafts = 0;
        float temp = 0.0f;
        uint64_t seed = 0;
        int32_t* out_ids = nullptr;
        float* out_probs = nullptr;
    };
    /// Draft up to `n_reqs` batch slots' next blocks in shared GPU passes, each slot on its own KV ring.
    bool draft_batch(const DraftReq* reqs, int n_reqs, cudaStream_t stream, std::string& err);

    void reset(int64_t resume_pos = 0);
    void reset_store(int store, int64_t resume_pos = 0);
    /// A slot copy leaves its drafter's rings behind: start attention at `pos`; 0 clears the floor.
    void forget_before(int store, int64_t pos);
    /// Keep a copied slot's history contiguous when a prompt chunk only commits its tail.
    void skip_prompt_gap(int store, int64_t tail);
    bool copy_store(int src_store, int dst_store, int64_t upto, cudaStream_t stream, std::string& err);

    uint64_t vram_bytes() const { return vram_bytes_; }
    uint64_t host_pinned_bytes() const { return host_bytes_; }

private:
    struct LayerWeights {
        uint8_t* attn_q = nullptr;
        uint8_t* attn_k = nullptr;
        uint8_t* attn_v = nullptr;
        uint8_t* attn_output = nullptr;
        uint8_t* ffn_gate = nullptr;
        uint8_t* ffn_up = nullptr;
        uint8_t* ffn_down = nullptr;
        uint8_t* attn_conv = nullptr;
        uint8_t* ffn_conv = nullptr;
        float* attn_norm = nullptr;
        float* ffn_norm = nullptr;
        float* q_norm = nullptr;
        float* k_norm = nullptr;
        float* attn_conv_base = nullptr;
        float* ffn_conv_base = nullptr;
    };

    void release();
    void* dev_alloc(size_t bytes, std::string& err);
    void project_verify_taps(int n_rows, int64_t pos0, cudaStream_t stream);
    bool commit_kv_from_acc(int store, int n, int64_t pos0, cudaStream_t stream, std::string& err);
    bool flush_commit_tail(int upto, cudaStream_t cstream, bool record_ev, std::string& err);
    void draft_pre_attn(int l, int rows, int block_T, cudaStream_t stream);
    void draft_post_attn(int l, int rows, int block_T, cudaStream_t stream);
    void draft_head(int n_draft, int store, cudaStream_t stream, bool& head_ok);
    void draft_part(int k, const NativeEmbed* emb, int n_draft, int store, cudaStream_t stream, bool& head_ok);
    void run_draft_part(int k, const NativeEmbed* emb, int n_draft, int store, cudaStream_t stream, bool& head_ok);

    bool loaded_ = false;
    const NativeHead* head_ = nullptr;
    int n_layers_ = 0;
    int hidden_size_ = 0;
    int intermediate_size_ = 0;
    int n_head_ = 0;
    int n_kv_ = 0;
    int head_dim_ = 0;
    int sliding_window_ = 2048;
    int ring_cap_ = 2064;
    int block_size_ = 8;
    bool is_causal_ = true;
    float rope_theta_ = 10000000.0f;
    float eps_ = 1e-6f;
    int32_t mask_token_id_ = 248077;
    int conv_group_ = 16;
    int selector_rank_ = 256;
    int selector_top_k_ = 16;
    int n_vocab_ = 0;
    int max_verify_S_ = 8;

    std::vector<int> target_layers_;
    std::vector<int> tap_layers_;
    basalt::kernels::RopeSpec rope_;

    std::vector<uint8_t*> fc_;
    float* hidden_norm_ = nullptr;
    float* norm_ = nullptr;
    uint16_t* sel_hidden_ = nullptr;
    uint16_t* pred_host_ = nullptr;
    uint16_t* succ_host_ = nullptr;
    const uint16_t* d_pred_ = nullptr;
    const uint16_t* d_succ_ = nullptr;
    std::vector<LayerWeights> layers_;

    struct PendingQ8 {
        void* ptr = nullptr;
        int64_t rows = 0;
        int64_t cols = 0;
    };
    std::vector<PendingQ8> pending_q8_;

    struct Store {
        std::vector<uint16_t*> dk;
        std::vector<uint16_t*> dv;
        int64_t kv_pos = 0;
        int64_t kv_start = 0;
    };
    int n_slots_ = 0;
    int max_batch_pass_ = 1;
    std::vector<Store> stores_;
    std::vector<float*> verify_tap_;
    std::vector<uint16_t*> prefill_tap_;

    void* d_act_ = nullptr;
    float* d_acc_ = nullptr;
    float* d_x_ = nullptr;
    float* d_xn_ = nullptr;
    float* d_tmp_ = nullptr;
    float* d_dyn_ = nullptr;
    float* d_q_ = nullptr;
    float* d_qo_ = nullptr;
    float* d_k_ = nullptr;
    float* d_v_ = nullptr;
    float* d_gate_ = nullptr;
    float* d_up_ = nullptr;
    float* d_attn_scratch_ = nullptr;
    void* d_head_xq_ = nullptr;
    float* d_logits_ = nullptr;
    float* d_sel_h_ = nullptr;
    float* d_lp_ = nullptr;
    float* d_lp_scratch_ = nullptr;
    int32_t* d_tok_ = nullptr;
    int32_t* d_pos_ = nullptr;
    int32_t* d_out_ids_ = nullptr;
    float* d_out_probs_ = nullptr;
    int32_t* d_q_ids_ = nullptr;
    float* d_q_p_ = nullptr;
    float* d_mask_x_ = nullptr;
    bool mask_x_set_ = false;
    int32_t* d_mask_ids_ = nullptr;
    float* d_pairs_ = nullptr;

    // Dedicated overlapped commit stream & disjoint scratch (#1490).
    cudaStream_t commit_stream_ = nullptr;
    cudaEvent_t commit_start_ev_ = nullptr;
    cudaEvent_t commit_done_ev_ = nullptr;
    std::vector<cudaEvent_t> commit_ev_;
    void* d_c_act_ = nullptr;
    float* d_c_xn_ = nullptr;
    float* d_c_k_ = nullptr;
    float* d_c_v_ = nullptr;
    int32_t* d_c_pos_ = nullptr;
    int32_t* h_c_pos_ = nullptr;
    basalt::kernels::wgemm::Workspace c_wg_ws_;
    bool commit_pending_ = false;
    int commit_store_ = 0;
    int commit_n_ = 0;
    int64_t commit_pos0_ = 0;
    int commit_next_l_ = 0;

    // Per-layer CUDA graphs for DFlash2 draft (#1488).
    std::vector<cudaGraphExec_t> draft_graphs_;
    bool graphs_on_ = true;
    int64_t draft_rounds_ = 0;

    // Pinned host staging for zero-alloc async H2D/D2H in draft_launch/draft_wait.
    int32_t* h_tok_ = nullptr;
    int32_t* h_pos_ = nullptr;
    int32_t* h_out_ids_ = nullptr;
    float* h_out_probs_ = nullptr;

    // Listed draft-vocabulary head (#1423): base list + 1,024-entry dynamic context ring.
    Dflash2Head head_mode_ = Dflash2Head::Whole;
    int n_base_ = 0;
    int n_scored_ = 0;
    int32_t* d_row_ids_ = nullptr;
    int32_t* ctx_stage_ = nullptr;
    cudaEvent_t ctx_ev_ = nullptr;
    Dflash2CtxRows ctx_rows_;
    std::mutex ctx_mu_;

    basalt::kernels::wgemm::Workspace wg_ws_;
    std::vector<void*> owned_dev_;
    uint64_t vram_bytes_ = 0;
    uint64_t host_bytes_ = 0;
};

}  // namespace basalt::core
