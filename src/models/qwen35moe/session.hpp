// src/models/qwen35moe/session.hpp - per-conversation state, decode/prefill forward, MTP drafter, and Vision for qwen35moe.
#pragma once

#include "basalt/core/elastic_array.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/qwen35moe/model.hpp"
#include "models/qwen35moe/zha.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <vector>

namespace basalt::models::qwen35moe {

class Qwen35MoeSession final : public model::ModelSession {
public:
    static constexpr int kMaxSpec = 8;
    static constexpr int kMmqGroup = 16;
    static constexpr int kStageSlots = 32;

    Qwen35MoeSession(Qwen35MoeModel& m, int id);
    ~Qwen35MoeSession() override;

    bool init(std::string& err);

    model::Result prepare() override;
    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result decode_kept(ModelSession* const* sessions, const int* kept, int n) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    void end_prompt() override;

    int max_window() const override;
    int max_verify_window() const override;
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;

    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result copy_logits(int row, float* out) override;

    size_t running_bytes() const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& s) override;
    model::Result running_restored(int64_t pos, const uint8_t* head) override;
    size_t cells_bytes(int64_t positions) const override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;

    ExpertCounts expert_counts() const override;
    std::vector<CardExperts> experts_by_card() const override;
    int64_t kv_bytes() const override { return (int64_t) kv_bytes_total_; }
    std::string info_words() const override;

    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                               model::ImageGrid& grid) override;
    model::Result encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) override;
    bool reads_patches() const override { return model_.flags().vision; }
    void images_done() override;
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid) override;

private:
    void* dev_alloc(size_t bytes, std::string& err, const char* tag);
    bool upload_logit_bias(float*& dst_dev, const float* host_bias, std::string& err);
    bool upload_allow_mask(uint32_t*& dst_dev, const uint32_t* host_mask, std::string& err);
    void reset_if_pos0(int64_t pos);
    bool ensure_kv(int64_t cells, std::string& err);
    bool ensure_prefill_ws(int64_t chunk_len, std::string& err);
    void release_prefill_ws();

    kernels::KvInt8 kv_int8_layer(int attn_idx) const;
    kernels::KvFar kv_far_layer(int attn_idx) const;
    kernels::KvFar kv_far_host(int attn_idx) const;
    void stage_kv_rows(const kernels::KvFar& far_host, int64_t r0, int64_t r1, cudaStream_t s);
    void stage_kv_prefetch(int attn_idx, int64_t pos);
    kernels::KvFar stage_kv_far(int attn_idx, int64_t pos, int T);
    model::Result forward_decode_trunk(const int32_t* tokens_host, int n_tok, int64_t pos0, bool save_commit);
    model::Result forward_mtp_tokens(const int32_t* tokens_dev, const float* prev_hid_dev, int n_tok, int64_t pos0,
                                     float* hid_out, float* logits_out);
    model::Result forward_prefill_rows(const int32_t* tokens_host, const float* emb_rows_host, int n_tok, int64_t pos0,
                                       const int32_t* mrope_pos_host);

    Qwen35MoeModel& model_;
    int id_ = 0;
    cudaStream_t stream_ = nullptr;
    std::vector<void*> dev_owned_;

    // Attention KV caches: n_attn_ trunk layers (+ fixed VRAM sliding window for MTP layer 40)
    static constexpr int64_t kMtpCap = 4096;
    static constexpr int64_t kMtpKeep = 2048;
    int n_kv_layers_ = 0;
    uint16_t* mtp_k_fp16_ = nullptr;
    uint16_t* mtp_v_fp16_ = nullptr;
    int8_t* mtp_k_i8_ = nullptr;
    int8_t* mtp_v_i8_ = nullptr;
    uint16_t* mtp_ks_i8_ = nullptr;
    uint16_t* mtp_vs_i8_ = nullptr;
    int64_t mtp_kv_lo_ = -1;
    int64_t kv_resident_ = 0;
    int64_t kv_far_cells_ = 0;
    int64_t kv_backed_ = 0;
    std::vector<std::unique_ptr<core::ElasticArray>> el_k_, el_v_, el_ks_, el_vs_;
    std::vector<uint16_t*> k_fp16_, v_fp16_;
    std::vector<int8_t*> k_i8_, v_i8_;
    std::vector<uint16_t*> ks_i8_, vs_i8_;
    std::vector<uint16_t*> k_far_fp16_h_, v_far_fp16_h_, k_far_fp16_d_, v_far_fp16_d_;
    std::vector<int8_t*> k_far_i8_h_, v_far_i8_h_, k_far_i8_d_, v_far_i8_d_;
    std::vector<uint16_t*> ks_far_i8_h_, vs_far_i8_h_, ks_far_i8_d_, vs_far_i8_d_;
    std::vector<uint8_t*> v_q4_, v_far_q4_h_, v_far_q4_d_;
    int8_t* pf_near_v_i8_ = nullptr;
    uint16_t* pf_near_vs_i8_ = nullptr;
    uint8_t* pf_far_vq4_stage_ = nullptr;
    cudaStream_t kv_stage_stream_ = nullptr;
    cudaEvent_t kv_stage_free_ = nullptr, kv_stage_ready_ = nullptr;
    size_t kv_bytes_total_ = 0;

    // ZHA sparse far-KV state (trunk GQA layers only)
    std::vector<ZhaLayer> zha_layers_;
    ZhaWork zha_work_{};
    int zha_max_far_pages_ = 0;
    int64_t zha_committed_pos_ = 0;
    bool zha_active() const { return model_.zha_enabled() && !zha_layers_.empty(); }

    // GDN recurrent state & conv history (contiguous across n_gdn_ layers)
    float* gdn_state_ = nullptr;   // [n_gdn_][state_stride_]
    size_t gdn_state_stride_ = 0;  // S * h_v * S + C * 3 (floats)
    size_t gdn_state_bytes_ = 0;

    // GDN decode commit staging
    int max_win_ = 1;
    float* commit_h_ = nullptr;
    float* commit_qkv_ = nullptr;
    float* commit_gate_ = nullptr;
    float* commit_beta_ = nullptr;
    size_t commit_h_stride_ = 0;
    size_t commit_gb_stride_ = 0;
    int32_t* commit_keep_dev_ = nullptr;

    // Decode scratch buffers (sized for max_win_)
    kernels::wgemm::Workspace wgemm_ws_;
    void* act_pack_ = nullptr;
    int32_t* tok_dev_ = nullptr;
    int32_t* pos_dev_ = nullptr;   // [max_win_ * 3]
    int32_t* dec_cell0_dev_ = nullptr;
    std::map<uint32_t, core::CapturedGraph> dec_graphs_;
    std::set<uint32_t> dec_direct_;
    float* x_ = nullptr;
    float* x_norm_ = nullptr;
    float* q_full_ = nullptr;
    float* q_rot_ = nullptr;
    float* k_proj_ = nullptr;
    float* v_proj_ = nullptr;
    float* attn_out_ = nullptr;
    float* attn_gated_ = nullptr;
    float* gqa_scratch_ = nullptr;
    size_t gqa_scratch_floats_ = 0;
    float* gdn_o_ = nullptr;
    float* gdn_y_ = nullptr;
    void* yq_scratch_ = nullptr;

    // Router + MoE decode scratch
    float* router_logits_ = nullptr;
    int32_t* router_ids_ = nullptr;
    float* router_weights_ = nullptr;
    float* shexp_gate_ = nullptr;
    float* shexp_g_ = nullptr;
    float* shexp_u_ = nullptr;
    float* shexp_h_ = nullptr;
    float* shexp_out_ = nullptr;
    float* moe_out_ = nullptr;
    void* moe_scratch_ = nullptr;
    unsigned long long* moe_ptr_ = nullptr;
    int32_t* moe_start_ = nullptr;
    int32_t* moe_ngroups_ = nullptr;
    int32_t* moe_dst_ = nullptr;
    int32_t* moe_tok_ = nullptr;

    // Logits & sampler
    float* logits_ = nullptr;         // [max_win_, n_vocab]
    float* logit_bias_dev_ = nullptr; // [n_vocab] device buffer for set_logit_bias
    float* mask_bias_dev_ = nullptr;  // [n_vocab] device buffer for resample_row
    uint32_t* allow_mask_dev_ = nullptr; // [(n_vocab + 31) / 32] device bitmask for resample_row
    bool logit_bias_on_ = false;
    kernels::SamplerParams last_sampling_{};
    int last_history_len_ = 0;
    int32_t* pick_dev_ = nullptr;   // [max_win_]
    int32_t* history_dev_ = nullptr;
    int history_cap_ = 0;
    int last_win_rows_ = 0;
    int64_t last_win_pos0_ = 0;
    std::vector<int32_t> last_win_tokens_;

    // MTP state & drafting
    float* h_last_ = nullptr;        // [n_embd] last committed trunk hidden state
    float* h_win_ = nullptr;         // [max_win_, n_embd] trunk hidden states from last decode_window
    bool h_last_valid_ = false;
    int64_t h_last_pos_ = -1;
    float* mtp_eh_in_ = nullptr;     // [max_win_, 2 * n_embd]
    float* mtp_hid_ = nullptr;       // [n_embd]
    int32_t* mtp_tok_dev_ = nullptr;
    float* mtp_logits_ = nullptr;    // [n_vocab]
    int32_t* mtp_pick_dev_ = nullptr;
    unsigned long long* mtp_tab_dev_ = nullptr;
    std::vector<int32_t> draft_ids_;
    std::vector<float> draft_conf_;
    int32_t* mtp_prev_tok_ = nullptr; // [max_win_]

    // Prefill workspace (allocated on demand, freed in end_prompt)
    int64_t pf_cap_ = 0;
    bool pf_tier_lent_ = false;
    cudaStream_t pf_copy_stream_ = nullptr;
    cudaEvent_t pf_copied_[kStageSlots] = {};
    cudaEvent_t pf_used_[kStageSlots] = {};
    std::vector<void*> pf_owned_;
    std::unique_ptr<prefill::mmq::Context> mmq_ctx_;
    int32_t* pf_tok_dev_ = nullptr;
    int32_t* pf_pos_dev_ = nullptr;
    float* pf_x_ = nullptr;
    float* pf_x_norm_ = nullptr;
    void* pf_q8_act_ = nullptr;
    float* pf_q_full_ = nullptr;
    float* pf_k_ = nullptr;
    float* pf_v_ = nullptr;
    float* pf_q_rot_ = nullptr;
    float* pf_attn_out_ = nullptr;
    float* pf_attn_gated_ = nullptr;
    float* pf_gqa_split_ = nullptr;
    size_t pf_gqa_split_floats_ = 0;
    kernels::KvFar pf_kv_far_stage_ = {};
    float* pf_gdn_qkv_ = nullptr;
    float* pf_gdn_h_ = nullptr;
    float* pf_gdn_z_ = nullptr;
    float* pf_gdn_ab_ = nullptr;
    float* pf_gdn_gate_ = nullptr;
    float* pf_gdn_beta_ = nullptr;
    void* pf_gdn_work_ = nullptr;
    float* pf_gdn_y_ = nullptr;
    float* pf_gdn_yn_ = nullptr;
    float* pf_router_logits_ = nullptr;
    int32_t* pf_router_ids_ = nullptr;
    float* pf_router_weights_ = nullptr;
    void* pf_sort_scratch_ = nullptr;
    int32_t* pf_bounds_ = nullptr;
    int32_t* pf_sort_tok_ = nullptr;
    int32_t* pf_sort_dst_ = nullptr;
    int32_t* pf_sort_exp_ = nullptr;
    int32_t* pf_bounds_host_ = nullptr;
    int32_t* pf_grp_bounds_host_ = nullptr;
    int32_t* pf_grp_bounds_dev_ = nullptr;
    std::vector<int32_t> pf_id_map_host_;
    int32_t* pf_id_map_dev_ = nullptr;
    void* pf_xq_ = nullptr;
    float* pf_moe_gu_ = nullptr;
    float* pf_moe_h_ = nullptr;
    void* pf_moe_hq_ = nullptr;
    float* pf_moe_out_ = nullptr;
    float* pf_shexp_gate_ = nullptr;
    float* pf_shexp_g_ = nullptr;
    float* pf_shexp_u_ = nullptr;
    float* pf_shexp_h_ = nullptr;
    float* pf_shexp_out_ = nullptr;
    uint8_t* pf_stage_dev_ = nullptr;
    uint8_t* pf_grp_gu_ = nullptr;
    uint8_t* pf_grp_d_ = nullptr;

    // Telemetry
    int64_t rope_delta_ = 0;
    int64_t moe_lookups_ = 0;
    int64_t moe_hits_ = 0;
};

}  // namespace basalt::models::qwen35moe
