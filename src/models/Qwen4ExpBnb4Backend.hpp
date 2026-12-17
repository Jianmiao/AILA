#pragma once

#include "IModelBackend.hpp"
#include "../utils/EnvUtils.hpp"
#include "../ops/Bnb4BitLinear.hpp"
#include "../ops/GatedDeltaNetOps.hpp"
#include "../ops/GdnChunkOps.hpp"
#include "../ops/HyperConnectionOps.hpp"
#include "../ops/MoeExpertOps.hpp"
#include "../ops/MoeExpertXmx.hpp"
#include "../ops/Ops.hpp"
#include "../ops/QsaKvStreamOps.hpp"
#include "../core/Tensor.hpp"
#include "Qwen4ExpExpertExecutor.hpp"
#include "Qwen4ExpHostArena.hpp"
#include "Qwen4ExpAdaptiveCache.hpp"
#include "Qwen4ExpPle.hpp"
#include "Qwen4ExpHotsetPolicy.hpp"
#include "Qwen4ExpLsMailbox.hpp"
#include "engine/Types.hpp"
#include <aurex/ops_hc_moe.hpp>

#include <cstddef>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

struct Qwen4ExpL0DecodePlan;
namespace aila { class DFlash2Runtime; }

struct Qwen4ExpHyperConnectionLayer {
    Tensor* hc_norm_weight = nullptr; // f32, preprocessed for grouped_rms_norm (1+w)
    Linear input_mix_weight_down;     // (10240, 320)
    Linear input_mix_weight_up;       // (320, 10240)
    Linear block_inject_weight;       // (10240, 4)
    // Raw [out, in] bf16 weights for the native decode GEMV path.
    Tensor* mix_down_w = nullptr;
    Tensor* mix_up_w = nullptr;
    Tensor* inject_w = nullptr;
    // W8A16 (INT8 group-64, BF16/F32 scales) quantized HC projections (AILA_Q4E_HC_W8A16=1).
    Tensor mix_down_q8_w;
    Tensor mix_down_q8_s;
    Tensor mix_up_q8_w;
    Tensor mix_up_q8_s;
    bool w8a16 = false;
};

struct Qwen4ExpLayer {
    bool is_linear = false;

    // Hyper-connections
    Qwen4ExpHyperConnectionLayer attn_hc;
    Qwen4ExpHyperConnectionLayer mlp_hc;

    // Attention
    // Linear Attention (36 layers):
    Bnb4BitLinear linear_all_proj; // in_proj_qkv (10240), in_proj_z (6144), a (48), b (48) -> 16480
    Bnb4BitLinear linear_o_proj;   // 2560 rows, in_features = 6144
    Tensor* linear_norm_weight = nullptr; // [128] f32
    Tensor* linear_A_log = nullptr;       // [48] f32
    Tensor* linear_dt_bias = nullptr;     // [48] bf16
    Tensor* linear_conv1d_weight = nullptr; // [10240, 4] bf16
    ops::DeltaNetGeometry geom;

    // Full Attention (12 layers):
    Bnb4BitLinear qkv_proj;        // q (12288 = 2*24*256), k (512), v (512) -> 13312
    Bnb4BitLinear o_proj;          // 2560 rows, in_features = 6144
    Tensor* q_norm_weight = nullptr; // [256] bf16 (1+w)
    Tensor* k_norm_weight = nullptr; // [256] bf16 (1+w)

    // QSA Indexer (M2 & W2)
    Linear index_qk_proj;          // (2560, 640) bf16
    Linear index_k_proj;           // (2560, 128) bf16 (A2: K-only projection for <= 2051)
    Tensor* index_qk_weight = nullptr; // raw [640, 2560]
    Tensor index_k_weight;         // view [128, 2560] pointing to K rows of index_qk_weight
    Tensor* index_q_norm_weight = nullptr; // [128] bf16 (1+w)
    Tensor* index_k_norm_weight = nullptr; // [128] bf16 (1+w)

    // MoE
    Linear router_gate;            // (2560, 512) bf16
    Linear shared_expert_gate;     // (2560, 1) bf16
    Tensor* router_w = nullptr;          // raw [512, 2560]
    Tensor* shared_expert_gate_w = nullptr; // raw [1, 2560]
    Bnb4BitLinear shared_gate_up_proj; // (1280, 2560)
    Bnb4BitLinear shared_down_proj;    // (2560, 640)
};

struct Qwen4ExpLayerCache {
    // Full Attention
    Tensor k;
    Tensor v;
    // 双卡切分：本卡只存自己那一半 KV head（[1][cap][256]），peer 卡那份另存。
    // 只有 AILA_TP_ATTN>=2 时有效，单卡时这两个 Tensor 为空。
    Tensor k_peer;
    Tensor v_peer;
    Tensor k_scale_peer; // int8 KV 时 peer 卡那份 scale
    Tensor v_scale_peer;
    // Opt-in INT8 KV: per-(kv_head, token) f32 dequantization scale for k/v.
    // Only allocated when AILA_KV_QUANT=1 AILA_KV_QUANT_FORMAT=int8.
    Tensor k_scale; // [2, capacity]
    Tensor v_scale; // [2, capacity]
    Tensor indexer_k; // [capacity, 128] bf16, or [8, 128] device tail when indexer_k_tail_only
    bool indexer_k_tail_only = false;
    Tensor indexer_compressed_k; // [capacity / 4, 128] bf16 (A1)
    int num_compressed_blocks = 0; // Number of complete blocks compressed (A1)
    // QSA KV Streaming (authoritative segmented host USM + device slot pool)
    bool kv_stream_enabled = false;
    int kv_host_segment_tokens = 0;
    int kv_host_last_segment_tokens = 0;
    int kv_host_total_segments = 0;
    std::vector<Tensor> host_k_segs; // each [2, seg_tokens, 256] bf16 or s8 (pinned host USM)
    std::vector<Tensor> host_v_segs; // each [2, seg_tokens, 256] bf16 or s8 (pinned host USM)
    std::vector<Tensor> host_k_scale_segs; // each [2, seg_tokens] f32 (int8 KV only)
    std::vector<Tensor> host_v_scale_segs; // each [2, seg_tokens] f32 (int8 KV only)
    ops::QsaKvStreamMap kv_stream_map;

    // Host backups populated only while the owning Session is GPU-suspended.
    std::vector<sycl::ext::oneapi::bfloat16> suspended_indexer_k_tail;
    std::vector<sycl::ext::oneapi::bfloat16> suspended_indexer_compressed_k;
    std::vector<uint8_t> suspended_k;
    std::vector<uint8_t> suspended_v;
    std::vector<float> suspended_k_scale;
    std::vector<float> suspended_v_scale;
    std::vector<sycl::ext::oneapi::bfloat16> suspended_indexer_k;
    int suspended_kv_tokens = 0;

    ops::QsaKvHostSegments KvHostSegments(int capacity) const noexcept {
        ops::QsaKvHostSegments segs{};
        segs.host_capacity = capacity;
        segs.segment_tokens = kv_host_segment_tokens;
        segs.last_segment_tokens = (static_cast<int>(host_k_segs.size()) == kv_host_total_segments)
            ? kv_host_last_segment_tokens
            : kv_host_segment_tokens;
        segs.num_segments = static_cast<int>(host_k_segs.size());
        for (int s = 0; s < segs.num_segments && s < ops::QsaKvHostSegments::kMaxSegments; ++s) {
            segs.k[s] = const_cast<void*>(host_k_segs[s].data());
            segs.v[s] = const_cast<void*>(host_v_segs[s].data());
            if (static_cast<size_t>(s) < host_k_scale_segs.size() && host_k_scale_segs[s].valid()) {
                segs.k_scale[s] = const_cast<float*>(host_k_scale_segs[s].data_as<float>());
                segs.v_scale[s] = const_cast<float*>(host_v_scale_segs[s].data_as<float>());
            }
        }
        return segs;
    }

    ops::QsaKvSingleHostSegments KvSingleHostSegments(int capacity, bool is_value) const noexcept {
        ops::QsaKvSingleHostSegments segs{};
        const auto& data_vecs = is_value ? host_v_segs : host_k_segs;
        const auto& scale_vecs = is_value ? host_v_scale_segs : host_k_scale_segs;
        segs.host_capacity = capacity;
        segs.segment_tokens = kv_host_segment_tokens;
        segs.last_segment_tokens = (static_cast<int>(data_vecs.size()) == kv_host_total_segments)
            ? kv_host_last_segment_tokens
            : kv_host_segment_tokens;
        segs.num_segments = static_cast<int>(data_vecs.size());
        for (int s = 0; s < segs.num_segments && s < ops::QsaKvSingleHostSegments::kMaxSegments; ++s) {
            segs.data[s] = const_cast<void*>(data_vecs[s].data());
            if (static_cast<size_t>(s) < scale_vecs.size() && scale_vecs[s].valid()) {
                segs.scale[s] = const_cast<float*>(scale_vecs[s].data_as<float>());
            }
        }
        return segs;
    }

    // Linear Attention
    Tensor linear_state;
    Tensor linear_conv_state;
    std::vector<float> host_linear_state;
    std::vector<float> host_linear_conv_state;
    int linear_conv_head = 0;
    bool device_state_dirty = false;
    // Opt-in device-authoritative GDN ring head. The pointer addresses one
    // [head, previous_head, arrivals] row in the Session-owned table below.
    // Host authority is the default and keeps linear_conv_head authoritative.
    int* linear_conv_head_dev = nullptr;
    bool linear_conv_head_device_authority = false;
    // True when the host mirror matches the device row. False does not block
    // reads while device authority owns the advancing head.
    bool linear_conv_head_device_synced = true;
};

struct Qwen4ExpBuffers {
    // Owns the opt-in phase scratch. Declared before views so it dies last.
    Tensor phase_scratch;
    Tensor hidden4;       // [max_seq, 10240]
    Tensor hc_N;          // [max_seq, 10240]
    Tensor hc_mix_down;   // [max_seq, 320]
    Tensor hc_mix_up;     // [max_seq, 10240]
    Tensor hc_inject_buf; // [max_seq, 4]
    Tensor hc_inject_f32; // [max_seq, 4]
    Tensor hc_inject_prev_f32; // [max_seq, 4] f32
    Tensor x;             // [max_seq, 2560]
    Tensor y;             // [max_seq, 2560]

    // Full Attention
    Tensor full_qkv;      // [max_seq, 13312]
    Tensor q;             // [max_seq, 6144]
    Tensor z;             // [max_seq, 6144]
    Tensor k;             // [max_seq, 512]
    Tensor v;             // [max_seq, 512]
    Tensor attn_out;      // [max_seq, 6144]
    Tensor decode_scores; // [24, max_seq]
    Tensor decode_attn_partials; // [24, 64 * 256]
    Tensor scores;        // [24, max_seq, max_seq]
    Tensor incr_scores;   // [24, max_seq, max_seq]

    // QSA Indexer
    Tensor indexer_qk;           // [max_seq, 640]
    Tensor indexer_q;            // [max_seq, 512]
    Tensor indexer_k_stage;      // [attn_cap + 4, 128] bf16 (device window for tail-only streamed indexer)
    Tensor indexer_block_scores; // [max_blocks] f32
    Tensor indexer_active_tokens;// [2051] s32
    Tensor indexer_active_blocks;// [516] s32 (Phase A3)
    Tensor qsa_tile_block_scores;// [kQsaQueryTile, max_blocks] f32 (Phase A4)
    Tensor qsa_tile_active_blocks;// [kQsaQueryTile, 516] s32 (Phase A4)
    Tensor qsa_reuse_blocks; // compact selector output for QSA row reuse
    Tensor qsa_sparse_block_map;  // logical block -> compact stage block id
    Tensor qsa_sparse_block_list; // unique logical blocks touched by tile
    Tensor qsa_sparse_ctl;        // [4] counters for sparse staging
    Tensor qsa_tile_valid_counts;// [qsa_query_tile_, 2] s32 (Phase P2)
    Tensor qsa_resolved_blocks;  // [4, 516] s32 (KV stream resolved physical slots)
    Tensor qsa_resolved_tail_indices; // [16] s32 (KV stream tail-only token indices)
    bool kv_stream_stage_in_phase_scratch = false;
    size_t kv_stream_stage_k_max_bytes = 0;
    size_t kv_stream_stage_v_max_bytes = 0;
    size_t kv_stream_stage_scale_bytes = 0;
    size_t kv_stream_stage_v_offset = 0;
    size_t kv_stream_stage_k_scale_offset = 0;
    size_t kv_stream_stage_v_scale_offset = 0;
    Tensor kv_stream_stage_k;     // lazy fallback if phase_scratch unavailable
    Tensor kv_stream_stage_v;
    Tensor kv_stream_stage_k_scale;
    Tensor kv_stream_stage_v_scale;


    // Linear Attention
    Tensor linear_all;    // [max_seq, 16480]
    Tensor attn_xq;       // decode-only [max attention projection input] signed bytes
    Tensor attn_xs;       // decode-only [max attention projection input / 64] f32

    // MoE
    Tensor router_scores;      // [max_seq, 512]

    Tensor moe_h;              // [10, 640]
    // Decode-only NF4/Q8 activation scratch; allocated before the first forward.
    Tensor moe_x_q8;           // [hidden] signed bytes in u8 storage
    Tensor moe_x_q8_scale;     // [hidden / 64] f32
    Tensor moe_h_q8;           // [top_k, intermediate] signed bytes in u8 storage
    Tensor moe_h_q8_scale;     // [top_k, intermediate / 64] f32
    Tensor shared_gate_buf;    // [max_seq, 1]
    Tensor shared_gate_up_buf; // [max_seq, 1280]
    Tensor shared_inter_buf;   // [max_seq, 640]
    Tensor shared_out_buf;     // [max_seq, 2560]
    Tensor moe_window_sum; // compact path [window,H] int64 Q36, independent of expert submission order
    Tensor moe_compact_invalid; // fail closed on nonfinite/out-of-range contributions
    Tensor moe_inverse_map; // [window,top_k] -> global activation index
    Tensor moe_down_acc;       // [max_seq, top_k, 2560] f32 (Phase S4 expert-major down accumulation)

    // Output
    Tensor logits;
};

class Qwen4ExpBnb4Backend : public IModelBackend {
    struct SessionOwner {};

    struct LayerStateSnapshot {
        std::vector<float> linear_state_host;
        std::vector<float> linear_conv_state_host;
        std::vector<sycl::ext::oneapi::bfloat16> indexer_k_tail;
        int linear_conv_head = 0;
        int num_compressed_blocks = 0;
    };
    struct StateSnapshot {
        int length = -1;
        std::vector<LayerStateSnapshot> layers;
        Qwen4ExpPleSnapshot ple_snapshot;
    };

public:
    class Session {
    public:
        ~Session();
        Session(const Session&) = delete;
        Session& operator=(const Session&) = delete;
        Session(Session&&) = delete;
        Session& operator=(Session&&) = delete;

        int CurrentLength() const { return currentLength_; }
        int Capacity() const { return capacity_; }
        uint64_t session_instance_id() const { return session_instance_id_; }
        uint64_t generation() const { return generation_; }
        uint64_t ple_ticket_epoch() const { return ple_ticket_epoch_; }
        void bump_generation() {
            ++generation_;
            InvalidatePleTickets();
        }
        void InvalidatePleTickets() noexcept { ++ple_ticket_epoch_; }
        // MTP rollback changes device/host history without creating a new
        // session identity. Invalidate speculative PLE tickets, leaving
        // generation() reserved for Reset/Truncate semantics.
        void InvalidateMtpRestoreState() noexcept {
            InvalidatePleTickets();
        }
        // Exact device payload of the tensors this Session owns (Full K/V,
        // QSA indexer keys, DeltaNet state/conv history, PLE conv state).
        // Excludes model weights, expert cache and shared execution scratch.
        std::size_t CacheBytes() const { return cacheBytes_; }

        const std::vector<StateSnapshot>& snapshot_slots_for_testing() const { return snapshots_; }
        const StateSnapshot* snapshot_for_testing(int length) const {
            for (const auto& snapshot : snapshots_) {
                if (snapshot.length == length) return &snapshot;
            }
            return nullptr;
        }
        bool HasSnapshotAt(int length) const noexcept {
            for (const auto& snapshot : snapshots_) {
                if (snapshot.length == length) return true;
            }
            return false;
        }
        std::vector<Qwen4ExpLayerCache>& layer_caches_for_testing() { return layerCaches_; }
        int& current_length_for_testing() { return currentLength_; }
        int& consecutive_no_miss_layers_for_testing() { return consecutive_no_miss_layers_; }
        Qwen4ExpPleState& ple_state_for_testing() { return ple_state_; }
        int consecutive_no_miss_layers() const { return consecutive_no_miss_layers_; }
        bool HasVisionOrMrope() const noexcept {
            return !embeddingOverridePositions_.empty() ||
                   mropePosT_.valid() || mropePosH_.valid() || mropePosW_.valid() ||
                   mropeTextPositionDelta_ != 0;
        }
        bool IsGpuSuspended() const noexcept { return gpu_suspended_; }
        void EnsureKvHostCapacity(Context& ctx, int requiredTokens);

    private:
        friend class Qwen4ExpBnb4Backend;
        friend struct Qwen4ExpGenerationTestAccess;
        friend struct Qwen4ExpMtpProbe;
        friend class Qwen4ExpMtpRuntime;
        friend class aila::DFlash2Runtime;
        Session(Context& ctx, int capacity,
                std::shared_ptr<const SessionOwner> owner,
                std::size_t maxSnapshots, uint64_t instanceId,
                int kvStreamResidentTokens = 0,
                int numLayers = 48,
                int linearValueHeads = 48,
                int linearConvChannels = 10240);

        Context* context_ = nullptr;
        // 双卡时指向 peer 卡的 Context（AILA_TP_ATTN>=2 才有），否则为空。
        Context* tp_peer_ctx_ = nullptr;
        Tensor tp_k_stage_, tp_v_stage_;
        std::shared_ptr<const SessionOwner> owner_;
        uint64_t session_instance_id_ = 0;
        int currentLength_ = 0;
        int capacity_ = 0;
        int kv_stream_resident_tokens_ = 0;
        int linear_value_heads_ = 48;
        int linear_conv_channels_ = 10240;
        int kv_host_allocated_tokens_ = 0;
        bool kv_host_int8_ = false;
        bool gpu_suspended_ = false;
        std::size_t cacheBytes_ = 0;
        uint64_t generation_ = 1;
        uint64_t ple_ticket_epoch_ = 1;
        int consecutive_no_miss_layers_ = 0;

        std::vector<Qwen4ExpLayerCache> layerCaches_;
        Qwen4ExpPleState ple_state_;
        Qwen4ExpPleSnapshot suspended_ple_snapshot_;
        std::vector<StateSnapshot> snapshots_;
        // Allocated only by AILA_Q4E_GRAPH_GDN_STATE=1. One row per layer
        // keeps addresses stable for a future whole-token graph capture.
        Tensor gdn_conv_heads_dev_;
        std::vector<int> gdn_conv_heads_host_;
        bool graph_gdn_state_enabled_ = false;

        Tensor mropePosT_, mropePosH_, mropePosW_;
        int mropePromptLength_ = 0;
        int mropeTextPositionDelta_ = 0;
        std::vector<int> embeddingOverridePositions_;
        std::vector<sycl::ext::oneapi::bfloat16> embeddingOverrideValues_;
        int embeddingOverrideHiddenSize_ = 0;
    };

    Qwen4ExpBnb4Backend();
    ~Qwen4ExpBnb4Backend() override;

    bool load(Context& ctx, ModelWeights& weights, const ModelSpec& spec,
              int max_seq_len, std::string* error_message) override;
    // Layer split: mirror the arena-wide nested quant metadata onto the peer
    // device for the layers that shard owns. Must run after
    // host_arena_.LoadFromModelWeights(). Frees the earlier mirror, if any.
    bool build_peer_nested_metadata(std::string* error_message);
    Tensor& forward(Context& ctx, const int* token_ids_device, int seq_len) override;
    bool supports_interior_checkpoint(int count, int checkpoint_after) const override;
    Tensor& forward(Context& ctx, const int* token_ids_device, int seq_len,
                    const ForwardOptions& options) override;
    void reset() override;
    bool truncate_kv_cache(int new_len) override;
    int get_current_context_len() const override {
        return defaultSession_ ? defaultSession_->CurrentLength() : 0;
    }
    int max_seq_len() const override { return max_seq_len_; }
    int vocab_size() const override { return cfg_.vocab_size; }
    int hidden_size() const { return hidden_size_; }
    int num_hidden_layers() const { return cfg_.num_hidden_layers; }
    ModelFamily family() const override { return ModelFamily::Qwen4Exp; }
    uint64_t runtime_generation() const noexcept { return runtime_generation_; }
    uint64_t residency_generation() const noexcept {
        return expert_cache().ResidencyGeneration();
    }
    uint64_t descriptor_generation() const noexcept {
        return expert_cache().DescriptorGeneration();
    }
    uint64_t topology_generation() const noexcept { return topology_generation_; }
    int ResolvedKvResidentTokens() const noexcept {
        return resolved_kv_resident_tokens_;
    }
    void TrimDecodeRuntimeBuffers(Context& ctx);
    void TrimPeerDecodeRuntimeBuffers(Context& ctx);
    void AfterDeferredPrefillTrim(Context& ctx, Session& session) {
        MaybeGrowKvStreamAfterPrefill(ctx, session, false);
    }
    void CommitStreamedIndexerTail(Context& ctx, Session& session, int prevLen, int committedLen);

    std::unique_ptr<Session> CreateSession(Context& ctx, std::size_t maxSnapshots = 4);
    // Qwen4Exp has no cross-session decode batch path; the Model session
    // backend also excludes ForwardDecodeBatch at compile time.
    bool SupportsDecodeBatch() const noexcept { return false; }
    Tensor& Forward(Context& ctx, Session& session,
                    const int* tokenIdsDevice, int count,
                    const ForwardOptions& options = {});
    Tensor& ForwardLegacyLogits(Context& ctx, Session& session,
                                const int* tokenIdsDevice, int count);
    void Reset(Session& session);
    int Truncate(Session& session, int newLength);
    bool SuspendSession(Context& ctx, Session& session);
    void ResumeSession(Context& ctx, Session& session);
    void PrepareDecodeVerification(Context& ctx);
    void WarmupPrefillKernels(Context& ctx);
    bool ConsumeLastL0Argmax(int* outToken) {
        if (last_l0_argmax_rows_ == 1) {
            const auto& lr = last_l0_argmax_[0];
            last_l0_argmax_rows_ = 0;
            if (lr.nonfinite || lr.index < 0 || lr.index >= cfg_.vocab_size) {
                throw std::runtime_error("Qwen4Exp returned nonfinite or invalid L0 greedy logits");
            }
            if (outToken) *outToken = static_cast<int>(lr.index);
            return true;
        }
        return false;
    }
    bool ConsumeLastL0ArgmaxRows(int expectedRows, int32_t* outTokens) {
        if (last_l0_argmax_rows_ == expectedRows && expectedRows >= 1 && expectedRows <= 4) {
            for (int r = 0; r < expectedRows; ++r) {
                const auto& lr = last_l0_argmax_[static_cast<size_t>(r)];
                if (lr.nonfinite || lr.index < 0 || lr.index >= cfg_.vocab_size) {
                    last_l0_argmax_rows_ = 0;
                    throw std::runtime_error("Qwen4Exp returned nonfinite or invalid L0 greedy logits");
                }
                if (outTokens) outTokens[r] = static_cast<int32_t>(lr.index);
            }
            last_l0_argmax_rows_ = 0;
            return true;
        }
        return false;
    }

    void init_for_testing(Context& ctx, int num_layers = 4, int max_seq_len = 64) {
        context_ = &ctx;
        max_seq_len_ = max_seq_len;
        layers_.resize(num_layers);
        for (int i = 0; i < num_layers; ++i) {
            layers_[i].is_linear = ((i + 1) % 4 != 0);
        }
    }
    void capture_snapshot_for_testing(Context& ctx, Session& session, int nextLength, int count = 1,
                                      bool force = false) {
        CaptureSnapshot(ctx, session, nextLength, count, force);
        session.currentLength_ = nextLength;
    }
    void ensure_runtime_buffers_for_testing(Context& ctx, int seq_len) {
        ensure_runtime_buffers(ctx, seq_len);
    }
    const Qwen4ExpBuffers& buf_for_testing() const { return buf(); }
    int qsa_query_tile() const { return qsa_query_tile_; }

    bool supports_vision_embedding_override() const override { return true; }
    void SetEmbeddingOverrides(Session& session,
                               const std::vector<int>& positions,
                               const std::vector<sycl::ext::oneapi::bfloat16>& embeddings,
                               int hidden_size);
    void ClearEmbeddingOverrides(Session& session);
    void SetMropePositions(Context& ctx,
                           Session& session,
                           const std::vector<int>& pos_t,
                           const std::vector<int>& pos_h,
                           const std::vector<int>& pos_w,
                           int text_pos_delta);
    void ClearMropePositions(Session& session);
    void TrimVisionStateToLength(Session& session, int newLength, int newTextPosDelta);
    void set_embedding_overrides(const std::vector<int>& positions,
                                 const std::vector<sycl::ext::oneapi::bfloat16>& embeddings,
                                 int hidden_size) override;
    void clear_embedding_overrides() override;
    void set_mrope_positions(Context& ctx, const std::vector<int>& pos_t,
                             const std::vector<int>& pos_h,
                             const std::vector<int>& pos_w,
                             int text_pos_delta) override;
    void clear_mrope_positions() override;

    void set_prefill_xmx(bool enabled) {
        ++topology_generation_;
        for (auto& layer : layers_) {
            if (layer.is_linear) {
                layer.linear_o_proj.set_allow_dense_xmx(enabled);
                layer.linear_all_proj.set_allow_dense_xmx(enabled);
            } else {
                layer.o_proj.set_allow_dense_xmx(enabled);
                layer.qkv_proj.set_allow_dense_xmx(enabled);
            }
            layer.shared_gate_up_proj.set_allow_dense_xmx(enabled);
            layer.shared_down_proj.set_allow_dense_xmx(enabled);
        }
        ple_.key_proj().set_allow_dense_xmx(enabled);
        ple_.value_proj().set_allow_dense_xmx(enabled);
    }

    void set_direct_prefill_io(bool enabled) {
        ++topology_generation_;
        for (auto& layer : layers_) {
            if (layer.is_linear) {
                layer.linear_o_proj.set_direct_prefill_io(enabled);
                layer.linear_all_proj.set_direct_prefill_io(enabled);
            } else {
                layer.o_proj.set_direct_prefill_io(enabled);
                layer.qkv_proj.set_direct_prefill_io(enabled);
            }
            layer.shared_gate_up_proj.set_direct_prefill_io(enabled);
            layer.shared_down_proj.set_direct_prefill_io(enabled);
        }
        ple_.key_proj().set_direct_prefill_io(enabled);
        ple_.value_proj().set_direct_prefill_io(enabled);
    }

    const aila::HeteroExecutionStats& hetero_stats() const { return expert_executors_[0].stats(); }
    bool LmHeadQ8Enabled() const { return lmHeadQ8Enabled_; }
    uint64_t LmHeadQ8ForwardCount() const { return lmHeadQ8ForwardCount_; }
    uint64_t LmHeadQ8RowCount() const { return lmHeadQ8RowCount_; }
    // Single LM-head entry point shared by the target forward, the MTP draft and
    // the 2..4-row verification window. The returned event covers the submitted
    // head arithmetic; it is empty when the head ran as n single-row GEMVs.
    sycl::event ForwardLmHead(Context& ctx, Tensor& input, Tensor& output, int rows);
    aila::Qwen4ExpExpertExecutor& expert_executor() { return expert_executors_[active_shard_ & 1]; }
    const aila::Qwen4ExpExpertExecutor& expert_executor() const { return expert_executors_[active_shard_ & 1]; }
    // Layer-split pipeline entry points. The primary half runs L0..split-1 and
    // publishes its activation into the peer slot; the peer half runs split..39
    // for the same chunk without touching the session length or the LM head.
    // Both are no-ops unless the layer split is live, so callers can probe first.
    bool pipeline_prefill_enabled() const;
    // Cross-process layer split: the primary process posts its staged activation
    // into a shared section and a second process runs the upper layers. Kept off
    // the in-process path so single-card/TP behaviour is untouched.
    bool ls_mailbox_active() const { return ls_mailbox_ != nullptr && !ls_peer_role_; }
    bool ls_peer_role() const { return ls_peer_role_; }
    void StartLsMailboxThreadIfConfigured();
    bool ls_mb_prepare_stage(Context& ctx, int count);
    bool ls_mb_post_block(Context& ctx, const void* dev_src, int count, int pos, int reply,
                          bool already_staged = false);
    // reply mode 2 returns the peer-computed argmax instead of copying hidden4.
    bool ls_mb_collect_block(Context& ctx, void* dev_dst, int count,
                             int* argmax_out = nullptr, int* argmax_nonfinite_out = nullptr);
    void ls_mailbox_serve_loop();
    void forward_primary_half(Context& ctx, Session& session, const int* token_ids_device,
                              int count, const ForwardOptions& base, int mailbox_reply = 0);
    // MTP verify across processes: primary half + peer reply mode 3 (argmax rows
    // and hidden4 rows). Returns false when the split path is inactive.
    bool ls_mailbox_forward_verify(Context& ctx, Session& session,
                                   const int* token_ids_device, int count,
                                   const ForwardOptions& base);
    // Ask the peer process to roll its recurrent/conv state back to start+emitted.
    bool ls_mailbox_peer_rollback(Context& ctx, int start_pos, int emitted);
    // Split rollback into post + wait so the primary rollback can overlap peer rollback.
    bool ls_mailbox_peer_rollback_begin(int start_pos, int emitted);
    bool ls_mailbox_peer_rollback_commit(Context& ctx, int emitted);
    // Primary layer boundary for rollback limitation (-1 when not split).
    int ls_mailbox_primary_layer_end() const;
    // Peer-side rollback storage/checkpoint helpers (used by serve loop).
    bool ensure_peer_rollback_storage(Context& ctx, Session& session);
    bool ls_peer_apply_rollback(Context& ctx, Session& session, int start_pos, int emitted);
    // Returns the primary logits tensor; with need_logits=false it is only a
    // placeholder for callers that must yield a Tensor&.
    Tensor& forward_primary_half_logits(Context& ctx, Session& session,
                                        const int* token_ids_device, int count,
                                        const ForwardOptions& base, int mailbox_reply = 0);
    void forward_peer_half(Session& session, int count, int pos,
                           const ForwardOptions& base);
    // Threaded pipeline (AILA_Q4E_LS_PIPE=2): the peer half runs on a dedicated
    // thread that owns its shard binding; the caller only stages and enqueues.
    void peer_thread_start(Session& session);
    void peer_thread_stop();
    void peer_thread_wait_idle();
    // Tail of the prompt under the layer-split pipeline. The chunk that finishes
    // the prompt needs logits, so it cannot use the plain primary+peer pair, and
    // running a full 40-layer Forward on the calling thread right after the
    // worker existed is what produced UR error 39. These two calls keep the
    // two-stage split for that chunk: the peer half runs on the worker with
    // prefill_remaining = 0 so it hands the final activation back, then the
    // final mixer and LM head run on the primary.
    // Returns true when the peer already produced the greedy argmax (head fast path).
    bool forward_peer_half_tail(Session& session, int count, int pos,
                                const ForwardOptions& base);
    Tensor& forward_tail_logits(Context& ctx, Session& session, int count, int pos);
    // Run the logits-producing chunk entirely on the peer worker: phase 0 on that
    // thread does the primary layers on the primary device, hands the activation
    // over, runs the peer layers, hands the result back and computes the LM head
    // on the primary - i.e. the one code path that is known to produce correct
    // logits, just executed on the thread that already owns the shard bindings.
    void forward_tail_full(Session& session, const int* token_ids_device, int count, int pos,
                           const ForwardOptions& base);
    Tensor& last_token_logits() noexcept { return lastTokenLogits_; }
    Tensor& primary_logits() noexcept { return bufs_[0].logits; }
    // Drain and retire the worker so the calling thread can run an in-line full
    // forward (the tail/decode slice) with the same bindings the serial mode has.
    void peer_pipeline_finish();
    bool peer_thread_active() const {
#ifdef _WIN32
        if (peer_thread_handle_ != nullptr) return true;
#endif
        return peer_thread_.joinable();
    }
    // True when the prompt's last (logits-producing) chunk can still use the
    // layer split instead of a full 40-layer forward on the calling thread.
    // Deliberately does not depend on ls_thread_mode_ (set only once the worker
    // starts): the tail is often the call that starts it.
    bool layer_split_tail_enabled() {
        return layer_split_at_ > 0 && peer_ctx_ != nullptr && pipeline_prefill_enabled();
    }
    void SetColdEpochEnabled(bool enabled) { cold_epoch_enabled_=enabled; }
    // Cold acceptance reference only. Drain GPU/CPU work and stop forwards
    // before changing this hook; it is false throughout normal runtime use.
    void SetDecodeHcReferenceForTest(bool enabled) { decodeHcReferenceForTest_ = enabled; }
    // Forces original resident and attention GPU projection arithmetic. Drain
    // work before toggling this hook; normal execution leaves it false.
    void SetGpuNf4Q8ReferenceForTest(bool enabled) { gpuNf4Q8ReferenceForTest_ = enabled; }
    uint64_t GdnHistoryFusionCount() const { return gdnHistoryFusionCount_; }
    // Actual submitted projections, ordered linear_all, linear_o, full_qkv, full_o.
    const std::array<uint64_t, 4>& AttentionNf4Q8ProjectionCounts() const { return attentionNf4Q8ProjectionCounts_; }
    uint64_t AttentionNf4Q8ProjectionCount() const {
        return attentionNf4Q8ProjectionCounts_[0] + attentionNf4Q8ProjectionCounts_[1] +
            attentionNf4Q8ProjectionCounts_[2] + attentionNf4Q8ProjectionCounts_[3];
    }

    const aila::Qwen4ExpHostArena& host_arena() const noexcept { return host_arena_; }
    aila::Qwen4ExpHostArena& host_arena() noexcept { return host_arena_; }
    const aila::Qwen4ExpAdaptiveCache& adaptive_cache() const noexcept { return expert_cache(); }
    aila::Qwen4ExpAdaptiveCache& adaptive_cache() noexcept { return expert_cache(); }
    bool HasResidentEmbedding() const noexcept { return embed_host_.valid() && resident_embedding_ != nullptr; }
    bool HasResidentPleShards() const noexcept { return ple_.has_resident_host_shards(); }

private:
    bool decodeHcReferenceForTest_ = false;
    bool gpuNf4Q8ReferenceForTest_ = false;
    bool gpuNf4Q8Supported_ = false;
    bool gpuNf4Q8Logged_ = false;
    bool attentionNf4Q8Enabled_ = false;
    uint64_t gdnHistoryFusionCount_ = 0;
    bool attentionNf4Q8Logged_ = false;
    std::array<uint64_t, 4> attentionNf4Q8ProjectionCounts_{};
    bool moeFrontFusedGpu_ = false;
    bool moeFrontFusedLogged_ = false;
    bool verify_x_already_staged_ = false;
    // One forward owns this ticket. y/inject remain in their existing buffers
    // until the next HC norm consumes them on the in-order compute queue.
    struct DecodePendingMlpResidual {
        Context& ctx;
        sycl::ext::oneapi::bfloat16* hidden;
        const sycl::ext::oneapi::bfloat16* y;
        const float* inject;
        int hiddenSize;
        int rows = 1;
        bool pending = false;
        uint64_t deferred = 0;
        uint64_t consumedNorm = 0;
        uint64_t materialized = 0;
        DecodePendingMlpResidual(Context& context, sycl::ext::oneapi::bfloat16* hiddenPtr,
            const sycl::ext::oneapi::bfloat16* yPtr, const float* injectPtr, int dim, int rowCount = 1)
            : ctx(context), hidden(hiddenPtr), y(yPtr), inject(injectPtr), hiddenSize(dim), rows(rowCount) {}
        DecodePendingMlpResidual(const DecodePendingMlpResidual&) = delete;
        DecodePendingMlpResidual& operator=(const DecodePendingMlpResidual&) = delete;
        ~DecodePendingMlpResidual() noexcept;
        void Defer();
        void Materialize();
        void ConsumeNorm(const float* normWeight, float eps,
            sycl::ext::oneapi::bfloat16* normalized);
        // Marks a deferred MLP residual as consumed by a fused inject-add+norm
        // submission (e.g. aurex::hc_inject_add_grouped_rms_norm_bf16) so no
        // norm is re-submitted on unwind. Mirrors ConsumeNorm's clear-after-submit.
        void MarkConsumed();
    };
    Tensor& ForwardImpl(Context& ctx, Session& session,
                        const int* tokenIdsDevice, int count, bool lastTokenOnly,
                        const ForwardOptions& options);
    sycl::event RunCompactExpertDown(Context& ctx, int first, int acts,
        int pairs, int quads, const sycl::event& ready);
    void RunAttentionLayerTile(Context& ctx, Session& session, int layer,
        Tensor& input, Tensor& output, int count, int startPos,
        StateSnapshot* interior, int checkpointAfter, bool allowQ8 = false);
    void RunAttentionWindow(Context& ctx, Session& session, int layer, int count,
        int startPos, StateSnapshot* interior, int checkpointAfter, bool allowQ8 = false);
    // Same tiling as RunAttentionWindow, but input/output rows start at
    // row_offset in buf().x / buf().y. Layer-major runs chunk 0 and chunk 1 as
    // two independent 4096-row attention windows inside one layer pass.
    void RunAttentionWindowAt(Context& ctx, Session& session, int layer, int count,
        int startPos, int row_offset, bool allowQ8 = false);
    void PrepareKvStagingBuffers(Context& ctx, int stageLen, bool int8Kv,
        bool sparsePrefill, Tensor& stageK, Tensor& stageV,
        Tensor& stageKScale, Tensor& stageVScale);
    Session& DefaultSession(Context& ctx);
    void ValidateSession(const Session& session) const;
    void CaptureSnapshot(Context& ctx, Session& session, int nextLength,
                         int tokenCount, bool force = false);
    StateSnapshot& ReserveSnapshot(Session& session, int nextLength);
    void ValidateGdnHeadPath(const Session& session, int count) const;
    bool PleTicketEpochMatches(const Session& session, const PleTicket& ticket) const noexcept;
    static bool GdnDeviceHeadReadable(const Qwen4ExpLayerCache& cache) noexcept;
    void SynchronizeGdnDeviceHeadsToHost(Context& ctx, Session& session);
    void PublishGdnHostHeadsToDevice(Context& ctx, Session& session);
    void PrepareGdnGraphState(Context& ctx, Session& session);
    void MarkGdnGraphStateDirty(Session& session);
    bool CanCaptureInteriorCheckpoint(const Session& session, int count, int checkpointAfter) const;
    friend struct Qwen4ExpGenerationTestAccess;
    friend struct Qwen4ExpMtpProbe;
    friend class Qwen4ExpMtpDraft;
    friend class Qwen4ExpMtpRuntime;
    friend class aila::DFlash2Runtime;

    struct DFlash2CaptureHook {
        const std::vector<int>* capture_layer_indices = nullptr;
        bf16* aux_hidden_concat_dev = nullptr;
        int aux_max_rows = 0;
        int aux_row_offset = 0;
        bf16* linear_inputs_dev = nullptr;
        int linear_inputs_stride = 0;
    };
    DFlash2CaptureHook dflash2_capture_{};
    friend class InferenceEngine;
    void ensure_runtime_buffers(Context& ctx, int seq_len);
    // Per-thread XMX expert plan buffers + scratch. The capacity-growing path
    // below creates them, but a worker whose capacity was already grown by the
    // request thread never walks it and would dispatch XMX with null state.
    void init_thread_xmx_state(Context& ctx);
    // Layer-split: allocate an independent workspace set for the peer device.
    void ensure_runtime_buffers_into(Context& ctx, Qwen4ExpBuffers& buf, int& cap_state, uint64_t& gen, int seq_len);
    void free_pinned_host_buffers();
    sycl::event RunGroupedExperts(Context& ctx, int layer, int count,
        int firstUnique, int numUnique, int& actStart, int& tileStart,
        int minRows, const sycl::event& ready,
        int route_base = 0, int token_base = 0, const int* use_counts = nullptr,
        const sycl::ext::oneapi::bfloat16* x_base = nullptr,
        sycl::ext::oneapi::bfloat16* moe_h_base = nullptr,
        float* down_acc_base = nullptr,
        sycl::event* staging_consumer_out = nullptr);
    // R1 expert-XMX consumer (AILA_Q4E_PREFILL_EXPERT_XMX=1): usage-sorted
    // chunks of <=16 experts, dequantize-once bf16 weights, oneDNN batched
    // GEMMs. Replaces the ALU bucketing consumer for this segment only.
    sycl::event RunGroupedExpertsXmx(Context& ctx, int layer, int count,
        int firstUnique, int numUnique, int& actStart, const sycl::event& ready,
        sycl::event* staging_consumer_out = nullptr);
    // Writes count embedding rows into buf().x, from VRAM or gathered from the host mmap,
    // applying any vision embedding overrides falling in [start_pos, start_pos + count).
    void EmbedTokens(
        Context& ctx, const int* tokenIdsDevice, int count,
        const int* tokenIdsHost = nullptr,
        const Session* session = nullptr,
        int start_pos = 0);
    // bf16 Linear with raw [out, in] weight: native GEMV for one row, oneDNN otherwise.
    void DenseLinear(Context& ctx, Linear& linear, Tensor* raw_weight,
                     Tensor& input, Tensor& output, int count, int out_features, int in_features);
    // grouped norm -> low-rank mix -> x = mean_s(mix * N); optionally inject = 2*sigmoid(W N / 4).
    // Returns the x-writing (up-mix) submission event when this path produces
    // one so the caller can order the activation D2H behind it without a
    // compute-queue barrier. Only the count==1 fused decode branch reports it;
    // all other shapes return nullopt (callers keep their old behavior).
    std::optional<sycl::event> RunHyperConnection(Context& ctx, Qwen4ExpHyperConnectionLayer& hc,
                                                  int count, bool with_inject);
    // P1: Fused residual add + grouped norm across attention -> MLP boundary
    std::optional<sycl::event> RunHyperConnectionCombined(
        Context& ctx, Qwen4ExpHyperConnectionLayer& hc, int count, bool with_inject,
        const sycl::ext::oneapi::bfloat16* pending_y, const float* pending_inj,
        DecodePendingMlpResidual* pending_mlp = nullptr);

    ModelSpec spec_;
    Qwen4ExpTextConfig cfg_;
    // P3: opt-in routing collector for offline hotset profile export
    // (AILA_Q4E_HOTSET_EXPORT). Populated on the adaptive pipeline and written
    // as a full 24576-key profile at teardown.
    Qwen4ExpHotsetPolicy export_policy_;
    bool export_enabled_ = false;
    std::string export_path_;
    std::string export_identity_;
    int hidden_size_ = 2560;
    int max_seq_len_ = 2048;
    int full_q_heads_ = 24, full_kv_heads_ = 2, full_head_dim_ = 256;
    int full_q_dim_ = 6144, full_kv_dim_ = 512, full_q_proj_dim_ = 12288, full_fused_qkv_dim_ = 13312;
    int linear_q_heads_ = 16, linear_kv_heads_ = 48, linear_head_dim_ = 128;
    int linear_q_dim_ = 2048, linear_kv_dim_ = 6144, linear_qkv_dim_ = 10240;
    int linear_z_dim_ = 6144, linear_all_dim_ = 16480;
    // Borrowed MTP window scratch: [layers,4,linear_all_dim]. The runtime or
    // diagnostic caller owns it through verification and prefix replay.
    bf16* verification_linear_inputs_for_test_ = nullptr;
    bf16* verification_router_inputs_for_test_ = nullptr;
    // Opt-in alignment probe (B4-2). When set together with
    // verification_stage_rows_for_test_ > 0, decode_verification forwards with
    // count <= rows copy the per-layer attention output (post o_proj, pre
    // MLP-HC) and per-layer router input (post MLP-HC, pre MoE) for every row
    // into caller-owned [layers, rows, hidden] bf16 buffers. These copies ride
    // the in-order queue and never change arithmetic.
    bf16* verification_attn_out_for_test_ = nullptr;
    bf16* verification_router_x_for_test_ = nullptr;
    bf16* verification_hidden_in_for_test_ = nullptr;
    bf16* verification_attn_in_for_test_ = nullptr;   // HC output = attention module input, [layers, rows, hidden]
    bf16* verification_attn_raw_for_test_ = nullptr;  // attention module raw output (pre o_proj), [layers, rows, 6144]
    int verification_stage_rows_for_test_ = 0;
    // Opt-in alignment (AILA_Q4E_VERIFY_SMALL_ROWS): while a 2..4 row
    // decode_verification forward runs, route the attention/shared projections,
    // the hyper-connections, PLE and the LM head through the single-row decode
    // kernels so the window matches sequential B1 decode. Default false keeps
    // the legacy multi-row GEMM schedule byte-for-byte unchanged.
    bool verify_rows_alignment_ = false;
    // AILA_Q4E_VERIFY_DECODE_KERNELS: same 2..4 row window, but only the
    // projection kernels move to ForwardDecodeRows / the fused two-launch
    // hyper-connection. The LM head keeps its single-launch multi-row kernel
    // and the per-row verify shapes stay off, so it costs less than
    // verify_rows_alignment_ while still matching B1 projection arithmetic.
    bool verify_decode_kernels_ = false;
    std::optional<sycl::kernel_bundle<sycl::bundle_state::executable>> verification_attention_pair_bundle_;
    bool component_profile_active_for_test_ = false;
    std::array<double, 5> component_profile_ms_for_test_{};
    int qsa_query_tile_ = 64;
    int resolved_kv_resident_tokens_ = 0;

    Context* context_ = nullptr;
    std::shared_ptr<const SessionOwner> sessionOwner_;
    // CreateSession() and graph orchestration share the backend thread.
    uint64_t next_session_instance_id_ = 1;
    std::unique_ptr<Session> defaultSession_;

    std::vector<Qwen4ExpLayer> layers_;
    Qwen4ExpHyperConnectionLayer mixer_;
    Qwen4ExpPle ple_;
    PleTicket ple_ticket_;
    PleTicket ple_next_ticket_;
    std::array<aila::Qwen4ExpExpertExecutor, 2> expert_executors_;
    aila::Qwen4ExpHostArena host_arena_;
    // Layer split: one expert arena per device shard; the peer holds its layers resident.
    aila::Qwen4ExpAdaptiveCache adaptive_caches_[2];
    inline static thread_local int active_cache_ = 0;
    aila::Qwen4ExpAdaptiveCache& expert_cache() noexcept { return adaptive_caches_[active_cache_]; }
    const aila::Qwen4ExpAdaptiveCache& expert_cache() const noexcept { return adaptive_caches_[active_cache_]; }
    std::unique_ptr<sycl::queue> copy_q_;
    int ping_pong_index_ = 0;
    void* resident_embedding_ = nullptr;
    bool resident_embedding_large_pages_ = false;
    // Per-shard routing scratch (index = active_shard_ & 1). Two shards dispatch
    // on two threads, so a single shared copy let one shard clobber the other's
    // routing map mid-flight.
    std::array<std::vector<ops::MoeExpertSlotDev>, 2> adaptive_prefill_slots_arr_;
    sycl::event RunAdaptivePrefill(Context& ctx,int layer,bool fuse_shared,int count);
    int resident_decode_mode_ = 0; // 0 legacy, 1 host Ready binding, 2 GPU resident selection
    // Token-scoped Bresenham credit for the opt-in adaptive cold split.
    int cold_split_credit_ = 0;
    int cold_split_num_ = 0;
    bool direct_arena_stage_ = false;
    bool cold_split_this_forward_ = false;
    inline static thread_local bool deferred_cpu_join_pending_ = false;
    inline static thread_local sycl::event deferred_cpu_merge_event_{};
    bool defer_adaptive_swap_to_caller_ = false;
    bool pending_adaptive_swap_ = false;
    int pending_adaptive_max_swaps_ = 0;
    void RunPendingAdaptiveSwap(Context& ctx);
    int cold_mode_ = 0; // 0 dynamic, 1 frozen + GPU cold, 2 frozen + bounded CPU cold
    bool resident_prefill_ = false;
    bool cold_epoch_enabled_ = true; // disabled explicitly during synthetic engine warmup
    Tensor resident_down_, resident_weights_, resident_route_ids_, resident_selected_;
    // Layer split: the peer shard writes its own decode accumulator. A peer
    // kernel may only touch device USM of its own Level Zero context, so the
    // primary copy must never be handed to layer-split decode.
    Tensor resident_down_peer_, resident_weights_peer_;
    // Shard-agnostic handles for the decode accumulators: the layer-split peer
    // half gets its own pair, so the two threads must never share one Tensor.
    Tensor* resident_down_cur_ = &resident_down_;
    Tensor* resident_down_cur_peer_ = &resident_down_peer_;
    Tensor* resident_weights_cur_ = &resident_weights_;
    Tensor* resident_weights_cur_peer_ = &resident_weights_peer_;
    // Threaded pipeline keeps a fixed shard<->pointer pairing instead of swapping
    // them at the handoff, so both threads can address their own accumulator.
    bool ls_thread_mode_ = false;
    Tensor* resident_down_active() const {
        return (ls_thread_mode_ && active_shard_ == 1) ? resident_down_cur_peer_ : resident_down_cur_;
    }
    Tensor* resident_weights_active() const {
        return (ls_thread_mode_ && active_shard_ == 1) ? resident_weights_cur_peer_ : resident_weights_cur_;
    }
    // ---- Layer-split pipeline thread (AILA_Q4E_LS_PIPE=2) -------------------
    // One worker drives the peer half of every staged chunk. It binds its shard
    // by copying the canonical peer_scratch_ pointers, never by swapping them,
    // so the in-line final chunk still finds a usable peer binding.
    struct LsPeerTask { int pos = 0; int count = 0; bool tail = false; bool full = false; };
    std::thread peer_thread_;
#ifdef _WIN32
    // Big-stack variant: the per-layer forward uses very large frames, and the
    // default 1 MiB std::thread stack is not enough for the peer shard's prefill.
    void* peer_thread_handle_ = nullptr;
#endif
    std::mutex peer_mu_;
    std::condition_variable peer_cv_;
    std::condition_variable peer_idle_cv_;
    // Cross-process layer split (AILA_Q4E_LS_PIPE=4). The primary process owns
    // the section; the peer process (AILA_Q4E_PEER_ROLE=1) maps it and serves.
    std::unique_ptr<aila::LsMailbox> ls_mailbox_;
    std::thread ls_mailbox_thread_;
    std::atomic_bool ls_mailbox_stop_{false};
    bool ls_peer_role_ = false;
    int ls_mb_next_slot_ = 0;
    int ls_mb_inflight_[aila::LsMailbox::kSlots] = {0, 0};
    int ls_mb_last_slot_ = -1;
    // Pinned bounce buffer for the mailbox copies: copying straight to/from the
    // pageable shared section costs a driver staging allocation on every token.
    void* ls_mb_stage_host_ = nullptr;
    size_t ls_mb_stage_host_bytes_ = 0;
    // Peer MTP verify rollback buffers (peer process only).
    bool ls_peer_rollback_ready_ = false;
    std::vector<size_t> ls_peer_ckpt_state_off_;
    std::vector<size_t> ls_peer_ckpt_conv_off_;
    Tensor ls_peer_state_ckpt_;
    Tensor ls_peer_conv_ckpt_;
    Tensor ls_peer_linear_inputs_;
    Tensor ls_peer_rollback_out_;
    std::vector<int> ls_peer_saved_conv_heads_;
    std::vector<int> ls_peer_saved_blocks_;
    int ls_peer_saved_len_ = 0;
    std::vector<LsPeerTask> peer_queue_;
    bool peer_stop_ = false;
    bool peer_busy_ = false;
    Session* peer_session_ = nullptr;
    // Payload for a task flagged `full`: the worker runs the whole 40-layer
    // phase-0 forward (with logits) on it instead of the peer shard alone.
    const int* peer_full_ids_ = nullptr;
    ForwardOptions peer_full_opts_{};
    void peer_thread_main();
    void bind_peer_scratch_copy();
    // Opt-in adaptive multi-row verification scratch: device [4*top_k, hidden]
    // rank rows and [4*top_k] routed weights. Allocated only by
    // PrepareDecodeVerification, so ordinary decode never grows device memory.
    Tensor verify_down_, verify_weights_;
    int* resident_selected_host_ = nullptr;
    void* resident_probe_data_ = nullptr;
    void (*resident_probe_)(void*,Qwen4ExpBnb4Backend&,int) = nullptr;
    sycl::event RunResidentDecode(Context& ctx, int layer, bool fuse_shared, int count,
                                  bool verify_rows = false);
    bool BuildL0DecodePlan(Context& ctx, Session& session, int rows = 1, bool sparse_phase = false,
                           int layer_begin = 0, int layer_end = -1, bool force_head = false,
                           const void* shard_in_host = nullptr, void* shard_out_host = nullptr,
                           bool peer_rollback_capture = false);
    bool TryForwardL0Decode(Context& ctx, Session& session, const int* tokenIdsDevice,
                            const ForwardOptions& options, int count = 1,
                            int layer_begin = 0, int layer_end = -1, bool force_head = false);
    void MaybeGrowKvStreamAfterPrefill(Context& ctx, Session& session, bool trim_first, bool bypass_ctx_gate = false);
    bool saw_large_prefill_chunk_ = false;
    bool kv_post_prefill_done_ = false;

    std::array<std::unique_ptr<Qwen4ExpL0DecodePlan>, 4> l0_decode_plans_;
    bool last_forward_was_l0_ = false;
    int consecutive_b1_decode_steps_ = 0;
    int last_l0_argmax_rows_ = 0;
    std::array<aurex::ArgmaxMarginResult, 4> last_l0_argmax_{};
    bool mtp_sycl_idle_for_l0_ = false;

    Tensor* embed_weight_ = nullptr; // resident copy, only when AILA_Q4E_HOST_EMBED=0
    // Otherwise rows are gathered from the mmap per forward: decode needs one 5 KB row, and the
    // 1.3 GB table left in VRAM would displace ~460 expert slots.
    HostTensorView embed_host_{};
    inline static thread_local int* embed_host_ids_ = nullptr;      // pinned [runtime_seq_capacity_]
    inline static thread_local uint8_t* embed_host_rows_ = nullptr; // pinned [runtime_seq_capacity_, hidden] bf16
    // Async H2D that reads embed_host_ids_ / embed_host_rows_. Their pinned
    // blocks may only be rewritten after it retires, so a host-id forward
    // waits on this event instead of draining the queue with a d2h readback.
    sycl::event embed_h2d_event_{};
    Tensor lm_head_weight_transposed_;
    Linear lm_head_;
    Tensor lm_head_q8_weight_;
    Tensor lm_head_q8_scale_;
    bool lmHeadQ8Enabled_ = false;
    Tensor lm_head_nf4_weight_;
    Tensor lm_head_nf4_absmax_;
    bool lmHeadNf4Enabled_ = false;
    uint64_t lmHeadQ8ForwardCount_ = 0, lmHeadQ8RowCount_ = 0;
    Tensor lastTokenLogits_;
    Tensor unusedLogits_; // Invalid output for forwards that only advance cached state.

    // Layer-split: one workspace set per device shard (0 = primary, 1 = peer).
    // Layer split: upper layers (>= layer_split_at_) live on the peer device.
    int layer_split_at_ = 0;
    int peer_seq_capacity_ = 0;
    Context* peer_ctx_ = nullptr;
    Context& layer_ctx_for(int L) {
        static const bool s_peer_weights = aila::env::read_int("AILA_Q4E_PEER_WEIGHTS", 1) != 0;
        if (s_peer_weights && layer_split_at_ > 0 && peer_ctx_ != nullptr && L >= layer_split_at_) {
            return *peer_ctx_;
        }
        return *context_;
    }
    Qwen4ExpBuffers bufs_[2];
    // Which shard's buffer set this thread is driving. Thread-local: the
    // layer-split pipeline runs L0-19 and L20-39 on two threads and each owns
    // its own bufs_[], so neither shard can swap the other's scratch out from
    // under it. Single-thread behaviour is unchanged.
    inline static thread_local int active_shard_ = 0;
    Qwen4ExpBuffers& buf() noexcept { return bufs_[active_shard_]; }
    const Qwen4ExpBuffers& buf() const noexcept { return bufs_[active_shard_]; }
    // Layer split: H2D staging for the peer shard must be submitted on a queue
    // bound to the peer device. The primary copy queue cannot touch peer USM.
    std::unique_ptr<sycl::queue> copy_q_peer_;
    sycl::queue& staging_copy_queue() noexcept {
        return (active_shard_ == 1 && copy_q_peer_) ? *copy_q_peer_ : *copy_q_;
    }
    Qwen4ExpBuffers buf_peer_;   // peer device workspace (layer-split only)
    // Layer split: the arena-wide NF4 nested metadata (per-expert absmax tables
    // and the 256-entry quant maps) is allocated by host_arena_ on the primary
    // device. The peer shard cannot dereference those pointers, so it keeps a
    // mirrored copy on its own device. Indexed by the global layer id.
    std::vector<aila::LayerNestedMetadata> peer_nested_;
    std::vector<void*> peer_nested_allocs_;
    const aila::LayerNestedMetadata& nested_meta_for(int layer) const noexcept {
        if (active_shard_ == 1 && layer >= 0 && layer < static_cast<int>(peer_nested_.size()) &&
            peer_nested_[static_cast<size_t>(layer)].valid) {
            return peer_nested_[static_cast<size_t>(layer)];
        }
        return host_arena_.GetLayerNestedMetadata(layer);
    }
    ops::GdnChunkScratch gdn_chunk_scratch_;
    int gdn_chunk_mode_ = 0; // 0 recurrence, 1 FP32 chunk control, 2 BF16 XMX products
    uint64_t gdn_chunk_calls_ = 0;
    // Pinned host [runtime_seq_capacity_, top_k] router outputs written directly by the top-k kernel.
    inline static thread_local int* router_host_ids_ = nullptr;
    inline static thread_local float* router_host_weights_ = nullptr;
    // Per-layer pinned host descriptors for Aurex ESIMD Nested256 MoE decode (48 layers x 2 banks hot/cold).
    inline static thread_local aurex::MoeNf4NestedSlotDesc* esimd_moe_slots_host_ = nullptr;
    inline static thread_local int* esimd_moe_ranks_host_ = nullptr;
    inline static thread_local int* esimd_moe_tokens_host_ = nullptr;
    inline static thread_local int* esimd_moe_r2r_host_ = nullptr;
    inline static thread_local float* esimd_moe_weights_host_ = nullptr;
    // S1 Batched prefill MoE slot descriptors and weights (host pinned buffers and device mirrors).
    inline static thread_local ops::MoeExpertSlotDev* batch_slots_host_ = nullptr;
    inline static thread_local ops::MoeExpertSlotDev* batch_slots_dev_ = nullptr;
    inline static thread_local float* batch_weights_dev_ = nullptr;

    // Phase S4, W4 & G3: Expert-major prefill bucket sort and mapping tables (host pinned and device mirrors).
    inline static thread_local int* expert_offsets_host_ = nullptr;
    inline static thread_local int* expert_counts_host_ = nullptr;
    inline static thread_local int* expert_curr_pos_host_ = nullptr;
    inline static thread_local int* expert_eight_pos_host_ = nullptr;
    inline static thread_local int* expert_quad_pos_host_ = nullptr;
    inline static thread_local int* expert_pair_pos_host_ = nullptr;
    inline static thread_local int* expert_single_pos_host_ = nullptr;
    inline static thread_local int* expert_map_token_host_ = nullptr;
    inline static thread_local int* expert_map_rank_host_ = nullptr;
    inline static thread_local ops::MoeExpertSlotDev* expert_map_slot_host_ = nullptr;
    inline static thread_local int* expert_map_token_dev_ = nullptr;
    inline static thread_local int* expert_map_rank_dev_ = nullptr;
    inline static thread_local ops::MoeExpertSlotDev* expert_map_slot_dev_ = nullptr;
    inline static thread_local ops::MoeExpertTile* expert_tiles_host_ = nullptr;
    inline static thread_local Tensor expert_tiles_dev_;
    bool grouped_xmx_supported_ = false;
    int grouped_xmx_min_rows_override_ = -1; // test harness only; -1 uses cached environment
    // R1 expert-XMX path. The plan staging holds the per-chunk bases/tokens/
    // ranks/slots; the ops scratch owns the bf16 weight banks and oneDNN
    // primitives and is allocated only when the flag is on.
    struct XmxPlanMember { int expert = 0; int offset = 0; int rows = 0; };
    std::vector<XmxPlanMember> xmx_members_;
    std::vector<unsigned char> xmx_plan_host_[2];
    inline static thread_local unsigned char* xmx_plan_pinned_[2] = {nullptr, nullptr};
    inline static thread_local unsigned char* xmx_plan_dev_[2] = {nullptr, nullptr};
    // Per-dispatch plan bookkeeping: the peer shard writes its plan buffer from
    // its own thread, so a shared cursor/offsets let the two threads overwrite
    // each other's plan slots.
    int xmx_plan_bytes_ = 0;
    inline static thread_local int xmx_plan_cursor_ = 0;
    bool xmx_route_bucketed_ = false;
    int xmx_tokens_off_ = 0;
    int xmx_ranks_off_ = 0;
    int xmx_slots_off_ = 0;
    inline static thread_local int xmx_bank_ = 0;
    // Per-thread: the flag describes what THIS thread's XMX plan/scratch state can
    // actually run, and the plan buffers are thread-local.
    inline static thread_local bool prefill_expert_xmx_ = false;
    inline static thread_local ops::MoeExpertXmxScratch xmx_scratch_{};
    // Layer split: every context-bound scratch allocation that
    // ensure_runtime_buffers_into() creates belongs to exactly one card, because
    // device USM (and pinned host USM used as a DMA source) is scoped to its
    // Level Zero context. The peer shard therefore owns a second copy of the
    // whole set; swapping this struct in and out of the live members is what
    // keeps layers 0-19 on the primary's pointers and layers 20-39 on the
    // peer's. Without it the peer pass overwrites the primary's device maps and
    // the first expert DMA fails with UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY(39).
    struct ShardScratch {
        int* router_host_ids = nullptr;
        float* router_host_weights = nullptr;
        aurex::MoeNf4NestedSlotDesc* esimd_moe_slots_host = nullptr;
        int* esimd_moe_ranks_host = nullptr;
        int* esimd_moe_tokens_host = nullptr;
        int* esimd_moe_r2r_host = nullptr;
        float* esimd_moe_weights_host = nullptr;
        int* embed_host_ids = nullptr;
        uint8_t* embed_host_rows = nullptr;
        float* batch_weights_dev = nullptr;
        ops::MoeExpertSlotDev* batch_slots_host = nullptr;
        ops::MoeExpertSlotDev* batch_slots_dev = nullptr;
        int* expert_offsets_host = nullptr;
        int* expert_counts_host = nullptr;
        ops::MoeExpertTile* expert_tiles_host = nullptr;
        Tensor expert_tiles_dev;
        int* expert_curr_pos_host = nullptr;
        int* expert_eight_pos_host = nullptr;
        int* expert_quad_pos_host = nullptr;
        int* expert_pair_pos_host = nullptr;
        int* expert_single_pos_host = nullptr;
        int* expert_map_token_host = nullptr;
        int* expert_map_rank_host = nullptr;
        ops::MoeExpertSlotDev* expert_map_slot_host = nullptr;
        int* expert_map_token_dev = nullptr;
        int* expert_map_rank_dev = nullptr;
        ops::MoeExpertSlotDev* expert_map_slot_dev = nullptr;
        unsigned char* xmx_plan_pinned[2] = {nullptr, nullptr};
        unsigned char* xmx_plan_dev[2] = {nullptr, nullptr};
        ops::MoeExpertXmxScratch xmx_scratch{};
        // Chunked GDN prefill scratch is per shard: Reserve() keeps the first
        // allocation that is large enough, so a single shared struct would hand
        // the peer's pointers to the primary's L=5 kernel (measured: the queue
        // wedges for ~1.5 s and the next kernel reports UR_RESULT_ERROR_UNKNOWN).
        ops::GdnChunkScratch gdn_chunk_scratch{};
    };
    ShardScratch peer_scratch_;
    // Layer split: the chunked GDN prefill scratch is per shard, but unlike the
    // pointer members above it is never swapped into the live member. Reserve()
    // keeps the first allocation large enough, so a single shared struct would
    // hand the peer's pointers to the primary's L=5 kernel (measured: the queue
    // wedges ~1.5 s and the next kernel reports UR_RESULT_ERROR_UNKNOWN). It is
    // resolved by the context that runs the layers instead, which also makes it
    // safe for two shards to be in flight on two threads at the same time.
    ops::GdnChunkScratch& gdn_scratch_for(Context& c) noexcept {
        return (peer_ctx_ != nullptr && &c == peer_ctx_) ? peer_scratch_.gdn_chunk_scratch
                                                        : gdn_chunk_scratch_;
    }
    // Canonical copy of the primary shard's per-shard scratch. Captured at the end
    // of load(); bind_shard(0) swaps it into the (thread_local) live members so an
    // inference thread that did not run the load can still see them.
    ShardScratch primary_scratch_;
    // Set while the peer's buffer pass runs so it cannot free the primary's
    // pinned host arrays (free_pinned_host_buffers() frees the live members).
    bool scratch_free_suppressed_ = false;
    // When true, ensure_runtime_buffers_into allocates via Tensor::allocate_host
    // instead of device USM. Used for the peer shard on this driver.
    bool runtime_host_usm_ = false;
    // Bisect mask for the peer buffer pass: bit0 buf tensors, bit1 pinned host
    // arrays, bit2 device scratch, bit3 xmx plan + scratch. 15 = allocate all.
    int peer_alloc_mask_ = 15;
    // PEER_BUFS=5 diagnostic: leaked pinned host arrays (never freed) to tell a
    // mismatched free apart from a poisoned allocation.
    bool no_free_pinned_ = false;
    void swap_shard_scratch();
    void bind_shard(int shard);
    // Capture the live (loading-thread) values into primary_scratch_, and bind
    // them back on a thread that never ran load(). Guarded by explicit flags
    // instead of "is this pointer non-null": these buffers are allocated lazily,
    // so a value probe can only ever tell the truth about one of the 27 fields.
    void capture_primary_scratch();
    void bind_primary_scratch();
    void AuditNullScratch(const char* where);
    bool primary_scratch_valid_ = false;
    inline static thread_local bool scratch_bound_ = false;
    // Test-only override permits paired scheduling trials in one loaded model.
    int small_rows_resident_split_override_ = -1;
    bool expert_histogram_enabled_ = false;
    // Buckets 1,2,3-4,5-8,9-16,>16: requests, activations, resident hits, misses.
    std::array<std::array<uint64_t, 4>, 6> expert_histogram_{};
    uint64_t grouped_xmx_tiles_ = 0, grouped_xmx_acts_ = 0;
    // Optional bounded real-input acceptance hook; null in normal inference.
    void (*grouped_expert_probe_)(Qwen4ExpBnb4Backend&, int, int, int, int, int,
                                  const sycl::event&) = nullptr;
    // Test-only real-input/replacement seam. The returned event must cover all
    // extra slot readers before cache eviction; null for normal inference.
    void* expert_quality_probe_data_ = nullptr;
    sycl::event (*expert_quality_probe_)(void*, Qwen4ExpBnb4Backend&, int, int,
                                        int, int, const sycl::event&) = nullptr;

    // Prefill batched expert acquire scratch (expert -> slot / token uses for the current layer).
    // Indexed by shard: the peer shard dispatches concurrently and must not share
    // the primary's routing map.
    std::vector<int> prefill_expert_slot_;
    std::array<std::vector<int>, 2> prefill_expert_uses_arr_;
    std::array<std::vector<int>, 2> prefill_unique_arr_;
    std::vector<int> prefill_unique_slots_;

    // Prefill speculative next-layer prefetch scratch.
    std::vector<int> prefill_pred_unique_;
    std::vector<int> prefill_pred_uses_;
    std::vector<int> sort_scratch_;

    // AILA_Q4E_PREDICT_STATS diagnostic counters (no buffers are owned here).
    uint64_t pred_total_ = 0, pred_overlap_ = 0, pred_miss_total_ = 0, pred_miss_hit_ = 0;
    Bnb4BitLinearScratch linear_scratch_;
    // Layer split: projection scratch is context-bound, so the peer shard keeps its own.
    Bnb4BitLinearScratch linear_scratch_peer_;
    Bnb4BitLinearScratch& linear_scratch_for(Context& c) noexcept {
        return (peer_ctx_ != nullptr && &c == peer_ctx_) ? linear_scratch_peer_ : linear_scratch_;
    }
    int runtime_seq_capacity_ = 0;
    uint64_t runtime_generation_ = 0;
    // Peer-thread capacity bookkeeping. In the threaded pipeline the peer shard
    // grows its own buffers from its own thread, so it must not share the
    // primary's capacity/generation counters (that made the peer path think the
    // primary buffers were already sized).
    int peer_runtime_seq_capacity_ = 0;
    uint64_t peer_runtime_generation_ = 0;
    uint64_t topology_generation_ = 0;
    int moe_compact_tile_ = 0; // bounded activation rows, separate from router window
    int prefill_attention_tile_ = 0; // opt-in; independent of the routing window
};
