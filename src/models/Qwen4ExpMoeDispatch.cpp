#include "Qwen4ExpBnb4Backend.hpp"
#include "Qwen4ExpBackendInternal.hpp"
#include "../core/AurexBridge.hpp"
#include "../ops/CpuTilePool.hpp"
#include "../memory/SessionMemory.hpp"
#include "../ops/QsaIndexerOps.hpp"
#include "../ops/Qwen4ExpAttentionPair.hpp"
#include "models/Qwen4ExpHotsetPolicy.hpp"
#include "models/Qwen4ExpMoeCopyQueue.hpp"
#include "../utils/EnvUtils.hpp"
#include "../utils/DxgiMemory.hpp"
#include "../profile/Profiling.hpp"
#include <sycl/sycl.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace fs = std::filesystem;
using bf16 = sycl::ext::oneapi::bfloat16;
using aila::StagingBatch;
using aila::Qwen4ExpAdaptiveCache;
using aila::Qwen4ExpHostArena;

using namespace aila::q4e_detail;

namespace {
void moe_mark(const char* tag, int layer);
void moe_markf(const char* tag, int layer, const char* msg);
void moe_sync(Context& ctx, const char* tag, int layer);
}

sycl::event Qwen4ExpBnb4Backend::RunResidentDecode(Context& ctx, int layer, bool fuse_shared, int count,
                                                   bool verify_rows) {
    if (expert_cache().IsAllocated()) {
        moe_mark("dec_enter", layer);
        constexpr int kMaxTopK = 16;
        const int top_k = cfg_.num_experts_per_tok, intermediate = cfg_.moe_intermediate_size;
        const bool nested = true;
        // Adaptive descriptors are produced only by MakeResidentSlot, which
        // stamps nested blocksize 256; the kernels drop the runtime division.
        const bool nested_fixed256 = true;
        const auto& nested_meta = nested_meta_for(layer);

        auto* h_base = buf().moe_h.data_as<bf16>();
        auto* down = (*resident_down_active()).data_as<float>();
        if (aila::env::read_flag("AILA_Q4E_LS_DECOWN", false)) {
            auto own = [&](const void* p) -> int {
                if (!p) return -1;
                try {
                    return sycl::get_pointer_device(const_cast<void*>(p),
                                                    ctx.queue().get_context()) == ctx.queue().get_device() ? 1 : 0;
                } catch (...) { return 9; }
            };
            AILA_LOG_INFO("[DecPtr] L=%d shard=%d thrmode=%d down=%d wts=%d x=%d h=%d emap=%d tiles=%d bw=%d",
                          layer, active_shard_, ls_thread_mode_ ? 1 : 0, own(down),
                          own((*resident_weights_active()).data()), own(buf().x.data()),
                          own(buf().moe_h.data()), own(expert_map_token_dev_),
                          own(expert_tiles_dev_.data()), own(batch_weights_dev_));
        }
        auto* x_base = buf().x.data_as<bf16>();
        auto* y_base = buf().y.data_as<bf16>();
        auto* sh_out_base = fuse_shared ? buf().shared_out_buf.data_as<bf16>() : nullptr;
        auto* sh_gate_base = fuse_shared ? buf().shared_gate_buf.data_as<bf16>() : nullptr;

        sycl::event last{};
        struct ResidentColdWork {
            aila::Qwen4ExpExpertExecutor& executor;
            bool active = false;
            ~ResidentColdWork() noexcept {
                if (active) executor.AbortResidentCold();
            }
        } cpu_work{expert_executor()};
        // P1 release gate. With the L0 v1 regular command list, submitted
        // kernels stay in the batch until the next SYCL wait or event status
        // query. Sampling the last event once before the CPU join lets the
        // queued resident/cold kernels execute during the condvar wait
        // (synthetic probe: 29.2 -> 25.4 ms/token; e2e gate pending).
        static const bool s_join_release =
            aila::env::read_int_raw("AILA_Q4E_JOIN_RELEASE", 1) != 0;

        // Opt-in multi-row CPU verification. The native host arena is the RAM
        // complement of the GPU hotset, so every routed miss can be served by
        // the bounded CPU worker in one rows-token batch while the resident
        // hotset runs on the GPU. Enabled only through AILA_Q4E_ARENA_VERIFY_ROWS
        // with the PrepareDecodeVerification scratch present (MTP path) and a
        // complete arena/GPU cover for every routed rank; otherwise the
        // per-token loop below is byte-for-byte unchanged.
        bool arena_verify = verify_rows && count >= 2 && count <= 4 && !decodeHcReferenceForTest_ &&
            verify_down_.valid() && verify_weights_.valid() &&
            expert_executor().CanExecuteArenaVerifyRows(host_arena_, count, top_k);
        if (arena_verify)
            for (int t = 0; t < count && arena_verify; ++t)
                for (int k = 0; k < top_k; ++k) {
                    const int e = router_host_ids_[t * top_k + k];
                    if (expert_cache().GetSlot(layer, e) < 0 && !host_arena_.GetExpertPointer(layer, e)) {
                        arena_verify = false;
                        break;
                    }
                }
        if (arena_verify) {
            expert_executor().StageResidentInput(x_base, count);
            float* verify_down = verify_down_.data_as<float>();
            expert_executor().StartArenaVerifyRows(host_arena_, layer, count, router_host_ids_, sycl::event{});
            ctx.queue().memcpy(verify_weights_.data_as<float>(), router_host_weights_,
                               size_t(count) * top_k * sizeof(float));
            for (int t = 0; t < count; ++t) {
                const int* t_ids = router_host_ids_ + t * top_k;
                const bf16* x_t = x_base + size_t(t) * hidden_size_;
                std::array<int, kMaxTopK> hit_slots{}, hit_ranks{};
                int hit_count = 0;
                for (int k = 0; k < top_k; ++k) {
                    const int slot = expert_cache().GetSlot(layer, t_ids[k]);
                    if (slot >= 0) { hit_slots[hit_count] = slot; hit_ranks[hit_count] = k; ++hit_count; }
                }
                if (cold_epoch_enabled_) expert_cache().ObserveRouting(layer, t_ids, top_k);
                if (export_enabled_ && cold_epoch_enabled_) export_policy_.Observe(layer, t_ids, 1, top_k, false);
                if (!hit_count) continue;
                std::array<ops::MoeExpertSlotDev, kMaxTopK> hot{};
                for (int i = 0; i < hit_count; ++i)
                    hot[i] = expert_cache().GetResidentSlotDev(hit_slots[i], &nested_meta);
                float* t_down = verify_down + size_t(t) * top_k * hidden_size_;
                last = ops::moe_decode_gate_up_swiglu_grouped(ctx, hot.data(), nullptr, x_t, h_base,
                    hit_count, hidden_size_, intermediate, 64, expert_cache().ResidentReady(), nullptr,
                    nested, nested_fixed256);
                last = ops::moe_decode_down_to_rank_f32(ctx, hot.data(), hit_ranks.data(), h_base, t_down,
                    hit_count, top_k, intermediate, hidden_size_, 64, nullptr, nullptr, &last, nested,
                    nested_fixed256);
                expert_cache().RecordResidentConsumer(last);
            }
            const auto cpu_ready = expert_executor().JoinArenaVerifyRows(verify_down);
            if (cpu_ready != sycl::event{}) last = cpu_ready;
            last = ops::moe_ordered_accumulate_down_rows(ctx, verify_down, verify_weights_.data_as<float>(),
                y_base, count, top_k, hidden_size_, sh_out_base, sh_gate_base, &last);
            if (resident_probe_) resident_probe_(resident_probe_data_, *this, layer);
            return last;
        }


        // G1 (opt-in, AILA_Q4E_VERIFY_CPU_COLD): a 2..4 row verify window
        // serves its cold experts through the same single-row arena CPU batch
        // as the count==1 T1 body, one row at a time and capped per row by
        // max_cpu_credits_ (AILA_Q4E_CPU_MAX_EXPERTS) exactly like T1. The
        // GPU resident hotset and the GPU-staged overflow stay byte-for-byte
        // the T1 path, so each verify row resolves every rank on the same
        // device (and same slot bytes) that a sequential T1 decode of that
        // row would. Stage all rows once so every per-row job indexes the
        // same pinned host image.
        static const bool s_verify_cpu_cold = aila::env::read_flag("AILA_Q4E_VERIFY_CPU_COLD", true);
        const bool verify_cpu_cold = s_verify_cpu_cold && verify_rows && count >= 2 && count <= 4 &&
            count <= expert_executor().max_cpu_tokens() && expert_executor().cpu_overlap_enabled();
        if (verify_cpu_cold && !verify_x_already_staged_) expert_executor().StageResidentInput(x_base, count);

        // G1b (opt-in, AILA_Q4E_VERIFY_CPU_BATCH): same cold prefixes as G1,
        // but the whole window runs as ONE CPU job so the coordinator pays one
        // join instead of one per row. Every row is classified before any GPU
        // work (GetSlot is a pure lookup and ObserveRouting only updates
        // counters), the per-row max_cpu_credits_ cap and the >cap GPU-staging
        // overflow are unchanged, and the loop below re-checks each row's
        // prefix and fails closed on any drift. Any unmet condition drops back
        // to the untouched per-row G1 path.
        static const bool s_verify_cpu_batch = aila::env::read_flag("AILA_Q4E_VERIFY_CPU_BATCH", true);
        bool verify_cpu_batch = s_verify_cpu_batch && verify_cpu_cold && !d1_stash_valid &&
            expert_executor().CanExecuteArenaColdRows(count);
        bool batch_all_hits = false;
        std::array<std::array<int, kMaxTopK>, 4> pre_hit_slots{}, pre_hit_ranks{}, pre_miss_experts{}, pre_miss_ranks{};
        std::array<int, 4> pre_hit_count{}, pre_miss_count{};
        bool pre_classified = false;
        std::array<int, 4> batch_begin{}, batch_count{};
        if (verify_cpu_batch) {
            pre_classified = true;
            int batch_total = 0;
            for (int t = 0; t < count; ++t) {
                const int* b_ids = router_host_ids_ + t * top_k;
                int b_hit = 0, b_miss = 0;
                for (int k = 0; k < top_k; ++k) {
                    const int exp_id = b_ids[k];
                    const int slot = expert_cache().GetSlot(layer, exp_id);
                    if (slot >= 0) {
                        pre_hit_slots[t][b_hit] = slot;
                        pre_hit_ranks[t][b_hit] = k;
                        ++b_hit;
                    } else {
                        pre_miss_experts[t][b_miss] = exp_id;
                        pre_miss_ranks[t][b_miss] = k;
                        ++b_miss;
                    }
                }
                pre_hit_count[t] = b_hit;
                pre_miss_count[t] = b_miss;
                for (int c = 0; c < b_miss && verify_cpu_batch; ++c)
                    verify_cpu_batch = host_arena_.GetExpertPointer(layer, pre_miss_experts[t][c]) != nullptr;
                batch_count[t] = std::min(b_miss, expert_executor().max_cpu_credits());
                batch_begin[t] = batch_total;
                batch_total += batch_count[t];
            }
            if (batch_total == 0 && verify_cpu_batch && verify_down_.valid() &&
                expert_executor().cpu_out_host_ptr() != nullptr) {
                verify_cpu_batch = false;
                batch_all_hits = true;
            } else if (batch_total < 1 || batch_total > ops::cpu::kMaxExpertBatchTasks) {
                verify_cpu_batch = false;
            }
            if (verify_cpu_batch) {
                // Strict row-major partition: the flattened list is exactly the
                // per-row miss prefix the loop below would send one row at a
                // time, so every (row, expert) task keeps its own bytes.
                std::array<int, ops::cpu::kMaxExpertBatchTasks> flat_experts{}, flat_ranks{};
                int offset = 0;
                for (int t = 0; t < count; ++t)
                    for (int c = 0; c < batch_count[t]; ++c, ++offset) {
                        flat_experts[offset] = pre_miss_experts[t][c];
                        flat_ranks[offset] = pre_miss_ranks[t][c];
                    }
                expert_executor().StartArenaColdRows(host_arena_, layer, count, flat_experts.data(),
                    flat_ranks.data(), batch_begin.data(), batch_count.data(), batch_total,
                    verify_x_already_staged_ ? nullptr : x_base);
                cpu_work.active = true;
            }
        }

        const bool batch_split_gpu_join = (verify_cpu_batch || batch_all_hits) && verify_down_.valid();
        const bool batch_pack_gpu_hot = batch_split_gpu_join;
        std::array<ops::MoeExpertSlotDev, 16> combined_hot{};
        std::array<int, 16> combined_tokens{}, combined_ranks{};
        int combined_hot_count = 0;
        bool batch_any_staging = false;
        bool batch_any_device_live = false;
        std::array<bool, 4> batch_device_live{};
        std::array<sycl::event, 4> batch_device_last{};
        std::array<int, 4> batch_row_cpu_count{};

        for (int t = 0; t < count; ++t) {
            const int* t_ids = router_host_ids_ + t * top_k;
            const float* t_weights = router_host_weights_ + t * top_k;
            const bf16* x_t = x_base + static_cast<size_t>(t) * hidden_size_;
            bf16* y_t = y_base + static_cast<size_t>(t) * hidden_size_;
            const bf16* sh_out_t = sh_out_base ? sh_out_base + static_cast<size_t>(t) * hidden_size_ : nullptr;
            const bf16* sh_gate_t = sh_gate_base ? sh_gate_base + t : nullptr;
            float* row_down = batch_split_gpu_join
                ? (verify_down_.data_as<float>() + static_cast<size_t>(t) * top_k * hidden_size_)
                : down;

            // 1. Separate hits and misses via adaptive cache
            int hit_count = 0;
            int miss_count = 0;
            std::array<int, kMaxTopK> hit_slots{};
            std::array<int, kMaxTopK> hit_ranks{};
            std::array<int, kMaxTopK> miss_experts{};
            std::array<int, kMaxTopK> miss_ranks{};

            if (pre_classified) {
                hit_count = pre_hit_count[t];
                miss_count = pre_miss_count[t];
                for (int i = 0; i < hit_count; ++i) {
                    hit_slots[i] = pre_hit_slots[t][i];
                    hit_ranks[i] = pre_hit_ranks[t][i];
                }
                for (int i = 0; i < miss_count; ++i) {
                    miss_experts[i] = pre_miss_experts[t][i];
                    miss_ranks[i] = pre_miss_ranks[t][i];
                }
            } else {
                for (int k = 0; k < top_k; ++k) {
                    const int exp_id = t_ids[k];
                    const int slot = expert_cache().GetSlot(layer, exp_id);
                    if (slot >= 0) {
                        hit_slots[hit_count] = slot;
                        hit_ranks[hit_count] = k;
                        hit_count++;
                    } else {
                        miss_experts[miss_count] = exp_id;
                        miss_ranks[miss_count] = k;
                        miss_count++;
                    }
                }
            }

            // 2. Observe routing for frequency tracking & stats
            if (cold_epoch_enabled_) {
                expert_cache().ObserveRouting(layer, t_ids, top_k, 1.0f);
            }
            if (export_enabled_ && cold_epoch_enabled_) export_policy_.Observe(layer, t_ids, 1, top_k, false);

            // Native CPU sources remain owned until Join below. CPU work can
            // overlap the already submitted shared expert and resident kernels.
            if (d1_stash_valid && d1_stash_layer != layer) d1_stash_valid=false;
            int cpu_count=0;
            bool direct_stage_for_row=direct_arena_stage_;
            // The multi-row gate falls back to the unchanged all-GPU staging
            // path whenever a routed miss has no native RAM owner, mirroring
            // the per-rank ownership the count==1 branch would have required.
            bool cpu_cold_ok = true;
            if (verify_cpu_cold && count > 1 && !pre_classified)
                for (int c = 0; c < miss_count && cpu_cold_ok; ++c)
                    cpu_cold_ok = host_arena_.GetExpertPointer(layer, miss_experts[c]) != nullptr;
            if (d1_stash_valid && d1_stash_layer == layer) {
                // D1: the CPU batch was already started at the router wait.
                // It must have taken exactly this miss prefix; otherwise the
                // early classification would silently change which rows the
                // CPU computes, so fail closed instead.
                cpu_count = d1_stash_cpu_count;
                if (cpu_count<0 || cpu_count>miss_count)
                    throw std::logic_error("Qwen4Exp: early CPU route prefix out of range");
                for (int c=0;c<cpu_count;++c)
                    if (d1_stash_ids[c]!=miss_experts[c] || d1_stash_ranks[c]!=miss_ranks[c])
                        throw std::logic_error("Qwen4Exp: early CPU route classification changed");
                d1_stash_valid=false;
            } else if (verify_cpu_batch) {
                cpu_count = batch_count[t];
            } else if (batch_all_hits) {
                cpu_count = 0;
            } else if (expert_executor().cpu_overlap_enabled() &&
                       (count==1 || (verify_cpu_cold && cpu_cold_ok))) {
                // x_base equals x_t for count==1, so the single-row call is
                // byte-for-byte the T1 call; multi-row calls index the row
                // staged by StageResidentInput above.
                int cpu_target = miss_count;
                const bool direct_cold_split = cold_split_this_forward_ &&
                    cold_split_num_ > 0 && direct_arena_stage_;
                if (direct_cold_split && miss_count > 0) {
                    // Smooth the target over the token instead of applying
                    // floor(miss_count * share) independently per layer.
                    cold_split_credit_ += miss_count * cold_split_num_;
                    const int gpu_share = std::min(miss_count, cold_split_credit_ >> 8);
                    cold_split_credit_ &= 255;
                    cpu_target = miss_count - gpu_share;
                    direct_stage_for_row = true;
                    static bool split_logged = false;
                    if (!split_logged) {
                        split_logged = true;
                        AILA_LOG_DEBUG("[Q4E DirectColdSplit] enabled=1 share=%d/256 "
                                      "scope=token cpu_max=%d direct_dma=1",
                            cold_split_num_, expert_executor().max_cpu_credits());
                    }
                }
                cpu_count = expert_executor().StartArenaCold(host_arena_,layer,miss_experts.data(),miss_ranks.data(),cpu_target,
                    verify_x_already_staged_ ? nullptr : x_base, t, count);
            }
            cpu_work.active=verify_cpu_batch || cpu_count>0;
            const int gpu_cold_count=miss_count-cpu_count;
            StagingBatch staging{};
            if (t == 0)
                moe_markf("dec_classified", layer,
                    (std::string("hit=") + std::to_string(hit_count) + " miss=" + std::to_string(miss_count) +
                     " cpu=" + std::to_string(cpu_count)).c_str());
            if (gpu_cold_count>0) {
                moe_sync(ctx, "dec_sync_prestage", layer);
                sycl::queue& dma_q = copy_q_ ? staging_copy_queue() : ctx.queue();
                staging = expert_cache().StageColdExpertsAsync(
                    host_arena_, dma_q, layer, miss_experts.data()+cpu_count, gpu_cold_count, ping_pong_index_,
                    &expert_executor(), direct_stage_for_row);
                ping_pong_index_ ^= 1;
                moe_sync(ctx, "dec_sync_poststage", layer);
            }

            // 4. Build GPU descriptors and launch XMX fused kernels
            // 4a. Execute hot hits (immediate GPU execution)
            if (hit_count > 0 && batch_pack_gpu_hot && combined_hot_count + hit_count <= 16 &&
                staging.count == 0 && !batch_any_staging) {
                for (int i = 0; i < hit_count; ++i) {
                    combined_hot[static_cast<size_t>(combined_hot_count)] =
                        expert_cache().GetResidentSlotDev(hit_slots[i], &nested_meta);
                    combined_tokens[static_cast<size_t>(combined_hot_count)] = t;
                    combined_ranks[static_cast<size_t>(combined_hot_count)] = hit_ranks[i];
                    ++combined_hot_count;
                }
            } else if (hit_count > 0) {
                if (combined_hot_count > 0) {
                    last = ops::moe_decode_gate_up_swiglu_grouped(
                        ctx, combined_hot.data(), nullptr,
                        x_base, h_base, combined_hot_count,
                        hidden_size_, intermediate, 64, expert_cache().ResidentReady(),
                        combined_tokens.data(), nested, nested_fixed256);
                    last = ops::moe_decode_down_to_rank_f32(
                        ctx, combined_hot.data(), combined_ranks.data(), h_base,
                        verify_down_.data_as<float>(), combined_hot_count, top_k, intermediate, hidden_size_, 64,
                        combined_tokens.data(), nullptr, &last, nested, nested_fixed256);
                    expert_cache().RecordResidentConsumer(last);
                    for (int prev_t = 0; prev_t < t; ++prev_t) {
                        batch_device_live[prev_t] = true;
                        batch_device_last[prev_t] = last;
                    }
                    combined_hot_count = 0;
                }
                std::array<ops::MoeExpertSlotDev, kMaxTopK> hot{};
                for (int i = 0; i < hit_count; ++i) {
                    hot[i] = expert_cache().GetResidentSlotDev(hit_slots[i], &nested_meta);
                }
                const bool use_esimd_moe = nested && nested_fixed256 &&
                    !decodeHcReferenceForTest_ && !gpuNf4Q8ReferenceForTest_ &&
                    esimd_moe_slots_host_ != nullptr && esimd_moe_ranks_host_ != nullptr &&
                    (hidden_size_ % 256 == 0) && (intermediate % 128 == 0) &&
                    layer >= 0 && layer < cfg_.num_hidden_layers;
                if (use_esimd_moe) {
                    static_assert(sizeof(aurex::MoeNf4NestedSlotDesc) == sizeof(ops::MoeExpertSlotDev),
                                  "MoeNf4NestedSlotDesc layout mismatch");
                    const size_t bank = static_cast<size_t>((layer * 2) * 4 + (t & 3)) * 16;
                    auto* dst_slots = esimd_moe_slots_host_ + bank;
                    auto* dst_ranks = esimd_moe_ranks_host_ + bank;
                    std::memcpy(dst_slots, hot.data(), static_cast<size_t>(hit_count) * sizeof(aurex::MoeNf4NestedSlotDesc));
                    std::memcpy(dst_ranks, hit_ranks.data(), static_cast<size_t>(hit_count) * sizeof(int));
                    last = aurex::moe_nf4_nested256_gate_up_swiglu_bf16(
                        ctx.aurex(), dst_slots, nullptr, nullptr,
                        hot[0].gate_up_nested.nested_quant_map, x_t, h_base,
                        hit_count, hidden_size_, intermediate, expert_cache().ResidentReady());
                    last = aurex::moe_nf4_nested256_down_to_rank_f32(
                        ctx.aurex(), dst_slots, nullptr, dst_ranks, nullptr,
                        hot[0].down_nested.nested_quant_map, h_base, row_down,
                        hit_count, top_k, intermediate, hidden_size_, &last);
                } else {
                    last = ops::moe_decode_gate_up_swiglu_grouped(
                        ctx, hot.data(), nullptr,
                        x_t, h_base, hit_count,
                        hidden_size_, intermediate, 64, expert_cache().ResidentReady(), nullptr, nested,
                        nested_fixed256);

                    last = ops::moe_decode_down_to_rank_f32(
                        ctx, hot.data(), hit_ranks.data(), h_base,
                        row_down, hit_count, top_k, intermediate, hidden_size_, 64,
                        nullptr, nullptr, &last, nested, nested_fixed256);
                }
                expert_cache().RecordResidentConsumer(last);
            }

            // 4b. Execute cold staging (waiting on PCIe DMA completion)
            if (staging.count > 0) {
                batch_any_staging = true;
                std::array<ops::MoeExpertSlotDev, kMaxTopK> cold{};
                for (int i = 0; i < staging.count; ++i) {
                    cold[i] = expert_cache().GetStagingSlotDev(staging.ping_pong_index, staging.staging_slots[i], &nested_meta);
                }
                auto* cold_h = h_base + size_t(hit_count) * intermediate;
                const bool use_esimd_moe = nested && nested_fixed256 &&
                    !decodeHcReferenceForTest_ && !gpuNf4Q8ReferenceForTest_ &&
                    esimd_moe_slots_host_ != nullptr && esimd_moe_ranks_host_ != nullptr &&
                    (hidden_size_ % 256 == 0) && (intermediate % 128 == 0) &&
                    layer >= 0 && layer < cfg_.num_hidden_layers;
                if (use_esimd_moe) {
                    const size_t bank = static_cast<size_t>((layer * 2 + 1) * 4 + (t & 3)) * 16;
                    auto* dst_slots = esimd_moe_slots_host_ + bank;
                    auto* dst_ranks = esimd_moe_ranks_host_ + bank;
                    std::memcpy(dst_slots, cold.data(), static_cast<size_t>(staging.count) * sizeof(aurex::MoeNf4NestedSlotDesc));
                    std::memcpy(dst_ranks, miss_ranks.data() + cpu_count, static_cast<size_t>(staging.count) * sizeof(int));
                    last = aurex::moe_nf4_nested256_gate_up_swiglu_bf16(
                        ctx.aurex(), dst_slots, nullptr, nullptr,
                        cold[0].gate_up_nested.nested_quant_map, x_t, cold_h,
                        staging.count, hidden_size_, intermediate, &staging.ready_event);
                    last = aurex::moe_nf4_nested256_down_to_rank_f32(
                        ctx.aurex(), dst_slots, nullptr, dst_ranks, nullptr,
                        cold[0].down_nested.nested_quant_map, cold_h, row_down,
                        staging.count, top_k, intermediate, hidden_size_, &last);
                } else {
                    last = ops::moe_decode_gate_up_swiglu_grouped(
                        ctx, cold.data(), nullptr,
                        x_t, cold_h, staging.count,
                        hidden_size_, intermediate, 64, &staging.ready_event, nullptr, nested,
                        nested_fixed256);

                    last = ops::moe_decode_down_to_rank_f32(
                        ctx, cold.data(), miss_ranks.data()+cpu_count, cold_h,
                        row_down, staging.count, top_k, intermediate, hidden_size_, 64,
                        nullptr, nullptr, &last, nested, nested_fixed256);
                }

                expert_cache().RecordStagingConsumer(staging.ping_pong_index,last);
            }

            if (batch_split_gpu_join) {
                batch_device_live[t] = hit_count > 0 || staging.count > 0;
                batch_device_last[t] = last;
                batch_row_cpu_count[t] = cpu_count;
                batch_any_device_live = batch_any_device_live || batch_device_live[t];
                continue;
            }

            // P1: release the queued kernels before the host blocks on the CPU
            // join (a condvar wait, not a SYCL wait), so the GPU executes the
            // resident/cold expert kernels while the CPU finishes its rows.
            bool device_event_live = hit_count > 0 || staging.count > 0;
            if (s_join_release) {
                if (!device_event_live) {
                    last = ctx.queue().ext_oneapi_submit_barrier();
                    device_event_live = true;
                }
                try { (void)last.get_info<sycl::info::event::command_execution_status>(); }
                catch (...) {}
            }
            const sycl::event device_last = last;
            static const bool s_defer_cpu_join = [] {
                const int l0_batch = std::max(
                    aila::env::read_int_raw("UR_L0_BATCH_SIZE", 0),
                    aila::env::read_int_raw("SYCL_PI_LEVEL_ZERO_BATCH_SIZE", 0));
                return l0_batch >= 32 &&
                    aila::env::read_flag("AILA_Q4E_DECODE_DEFER_CPU_JOIN", true);
            }();
            ops::MoeCpuHostDownRows deferred_rows{};
            if (s_defer_cpu_join && s_join_release && count == 1 && !verify_rows &&
                !verify_cpu_batch && staging.count == 0 && cpu_count > 0 &&
                !resident_probe_ &&
                expert_executor().PrepareDeferredHostReadRows(deferred_rows)) {
                deferred_rows.has_host_weights = true;
                for (int k = 0; k < top_k; ++k)
                    deferred_rows.host_weights[static_cast<size_t>(k)] = t_weights[k];
                last = ops::moe_ordered_accumulate_cpu_host_rows(ctx, down, nullptr,
                    y_t, 1, top_k, hidden_size_, deferred_rows, sh_out_t, sh_gate_t,
                    device_event_live ? &device_last : nullptr);
                deferred_cpu_join_pending_ = true;
                deferred_cpu_merge_event_ = last;
                cpu_work.active = false;
                return last;
            }

            const sycl::event* copy_order =
                (aila::q4e::moe_copy_via_copyq() && device_event_live) ? &device_last : nullptr;
            const auto cpu_ready=verify_cpu_batch
                ? expert_executor().JoinArenaColdRowsRow(down, t, copy_order)
                : expert_executor().JoinResidentCold(down, copy_order);
            if (cpu_count) last=cpu_ready;
            cpu_work.active=verify_cpu_batch && t + 1 < count;
            // 5. Accumulate ranked down rows into y
            const auto* cpu_rows=expert_executor().ResidentCpuHostRows();
            if (cpu_rows) {
                ops::MoeCpuHostDownRows rows_with_weights = *cpu_rows;
                rows_with_weights.has_host_weights = true;
                for (int k = 0; k < top_k; ++k)
                    rows_with_weights.host_weights[static_cast<size_t>(k)] = t_weights[k];
                last = ops::moe_ordered_accumulate_cpu_host_rows(ctx,down,nullptr,
                    y_t,1,top_k,hidden_size_,rows_with_weights,sh_out_t,sh_gate_t,
                    device_event_live ? &device_last : nullptr);
            } else {
                if (aila::q4e::moe_copy_via_copyq() && copy_q_) {
                    const sycl::event* weights_order = copy_order;
                    last = aila::q4e::submit_host_copy(ctx, &staging_copy_queue(), (*resident_weights_active()).data(),
                        t_weights, top_k * sizeof(float), weights_order);
                } else {
                    ctx.queue().memcpy((*resident_weights_active()).data(), t_weights, top_k * sizeof(float));
                }
                last = ops::moe_ordered_accumulate_down_rows(ctx,down,(*resident_weights_active()).data_as<float>(),
                    y_t,1,top_k,hidden_size_,sh_out_t,sh_gate_t,&last,expert_executor().ResidentCpuResultPacket());
            }
            expert_executor().FinishResidentCpuRead(last);
        }

        if (batch_split_gpu_join) {
            if (combined_hot_count > 0) {
                const bool use_esimd_combined = nested && nested_fixed256 &&
                    !decodeHcReferenceForTest_ && !gpuNf4Q8ReferenceForTest_ &&
                    esimd_moe_slots_host_ != nullptr && esimd_moe_ranks_host_ != nullptr &&
                    esimd_moe_tokens_host_ != nullptr &&
                    (hidden_size_ % 256 == 0) && (intermediate % 128 == 0) &&
                    layer >= 0 && layer < cfg_.num_hidden_layers;
                if (use_esimd_combined) {
                    const size_t bank = static_cast<size_t>((layer * 2) * 4) * 16;
                    auto* dst_slots = esimd_moe_slots_host_ + bank;
                    auto* dst_ranks = esimd_moe_ranks_host_ + bank;
                    auto* dst_tokens = esimd_moe_tokens_host_ + bank;
                    std::memcpy(dst_slots, combined_hot.data(),
                                static_cast<size_t>(combined_hot_count) * sizeof(aurex::MoeNf4NestedSlotDesc));
                    std::memcpy(dst_ranks, combined_ranks.data(),
                                static_cast<size_t>(combined_hot_count) * sizeof(int));
                    std::memcpy(dst_tokens, combined_tokens.data(),
                                static_cast<size_t>(combined_hot_count) * sizeof(int));
                    last = aurex::moe_nf4_nested256_gate_up_swiglu_bf16(
                        ctx.aurex(), dst_slots, nullptr, dst_tokens,
                        combined_hot[0].gate_up_nested.nested_quant_map, x_base, h_base,
                        combined_hot_count, hidden_size_, intermediate, expert_cache().ResidentReady());
                    last = aurex::moe_nf4_nested256_down_to_rank_f32(
                        ctx.aurex(), dst_slots, nullptr, dst_ranks, dst_tokens,
                        combined_hot[0].down_nested.nested_quant_map, h_base,
                        verify_down_.data_as<float>(), combined_hot_count, top_k,
                        intermediate, hidden_size_, &last);
                } else {
                    last = ops::moe_decode_gate_up_swiglu_grouped(
                        ctx, combined_hot.data(), nullptr,
                        x_base, h_base, combined_hot_count,
                        hidden_size_, intermediate, 64, expert_cache().ResidentReady(),
                        combined_tokens.data(), nested, nested_fixed256);
                    last = ops::moe_decode_down_to_rank_f32(
                        ctx, combined_hot.data(), combined_ranks.data(), h_base,
                        verify_down_.data_as<float>(), combined_hot_count, top_k, intermediate, hidden_size_, 64,
                        combined_tokens.data(), nullptr, &last, nested, nested_fixed256);
                }
                expert_cache().RecordResidentConsumer(last);
                batch_any_device_live = true;
                for (int t = 0; t < count; ++t) {
                    if (batch_device_live[t]) batch_device_last[t] = last;
                }
            }
            if (batch_all_hits) {
                const sycl::event gpu_hot_done = last;
                const bool gpu_hot_live = batch_any_device_live;
                std::array<ops::MoeCpuHostDownRows, 4> deferred_rows_batch{};
                for (int t = 0; t < count; ++t) {
                    const float* t_weights = router_host_weights_ + t * top_k;
                    auto& hr = deferred_rows_batch[static_cast<size_t>(t)];
                    hr.values = expert_executor().cpu_out_host_ptr();
                    hr.rows = 1;
                    hr.rank_to_row.fill(-1);
                    hr.has_host_weights = true;
                    for (int k = 0; k < top_k; ++k)
                        hr.host_weights[static_cast<size_t>(k)] = t_weights[k];
                }
                last = ops::moe_ordered_accumulate_cpu_host_rows_batch(
                    ctx, verify_down_.data_as<float>(), y_base, count, top_k, hidden_size_,
                    deferred_rows_batch.data(), sh_out_base, sh_gate_base,
                    gpu_hot_live ? &gpu_hot_done : nullptr);
                if (resident_probe_) resident_probe_(resident_probe_data_, *this, layer);
                return last;
            }
            static const bool s_defer_cpu_join_batch = [] {
                const int l0_batch = std::max(
                    aila::env::read_int_raw("UR_L0_BATCH_SIZE", 0),
                    aila::env::read_int_raw("SYCL_PI_LEVEL_ZERO_BATCH_SIZE", 0));
                return l0_batch >= 32 &&
                    aila::env::read_flag("AILA_Q4E_DECODE_DEFER_CPU_JOIN", true);
            }();
            const bool defer_cpu_join_batch_now = s_defer_cpu_join_batch && s_join_release &&
                !batch_any_staging && !resident_probe_ &&
                expert_executor().CanDeferArenaColdRowsHostRead();
            // Release all queued GPU expert kernels across the entire multi-row
            // window before blocking on the single batched CPU job, so row 1..N
            // GPU hot experts execute concurrently with the CPU worker instead
            // of waiting in the host batch behind row 0's CPU join. When
            // deferring with zero GPU device work, skip an empty barrier flush.
            if (s_join_release && (batch_any_device_live || !defer_cpu_join_batch_now)) {
                if (last == sycl::event{}) {
                    last = ctx.queue().ext_oneapi_submit_barrier();
                }
                try { (void)last.get_info<sycl::info::event::command_execution_status>(); }
                catch (...) {}
            }
            if (defer_cpu_join_batch_now) {
                const sycl::event gpu_hot_done = last;
                const bool gpu_hot_live = batch_any_device_live;
                std::array<ops::MoeCpuHostDownRows, 4> deferred_rows_batch{};
                for (int t = 0; t < count; ++t) {
                    const float* t_weights = router_host_weights_ + t * top_k;
                    (void)expert_executor().PrepareDeferredHostReadRowsRow(t, deferred_rows_batch[static_cast<size_t>(t)]);
                    deferred_rows_batch[static_cast<size_t>(t)].has_host_weights = true;
                    for (int k = 0; k < top_k; ++k)
                        deferred_rows_batch[static_cast<size_t>(t)].host_weights[static_cast<size_t>(k)] = t_weights[k];
                }
                last = ops::moe_ordered_accumulate_cpu_host_rows_batch(
                    ctx, verify_down_.data_as<float>(), y_base, count, top_k, hidden_size_,
                    deferred_rows_batch.data(), sh_out_base, sh_gate_base,
                    gpu_hot_live ? &gpu_hot_done : nullptr);
                deferred_cpu_join_pending_ = true;
                deferred_cpu_merge_event_ = last;
                cpu_work.active = false;
                return last;
            }
            for (int t = 0; t < count; ++t) {
                float* row_down = verify_down_.data_as<float>() + static_cast<size_t>(t) * top_k * hidden_size_;
                const float* t_weights = router_host_weights_ + t * top_k;
                bf16* y_t = y_base + static_cast<size_t>(t) * hidden_size_;
                const bf16* sh_out_t = sh_out_base ? sh_out_base + static_cast<size_t>(t) * hidden_size_ : nullptr;
                const bf16* sh_gate_t = sh_gate_base ? sh_gate_base + t : nullptr;
                const bool device_event_live = batch_device_live[t];
                const sycl::event device_last = batch_device_last[t];
                const sycl::event* copy_order =
                    (aila::q4e::moe_copy_via_copyq() && device_event_live) ? &device_last : nullptr;
                const auto cpu_ready = expert_executor().JoinArenaColdRowsRow(row_down, t, copy_order);
                if (batch_row_cpu_count[t]) last = cpu_ready;
                cpu_work.active = (t + 1 < count);
                const auto* cpu_rows = expert_executor().ResidentCpuHostRows();
                if (cpu_rows) {
                    ops::MoeCpuHostDownRows rows_with_weights = *cpu_rows;
                    rows_with_weights.has_host_weights = true;
                    for (int k = 0; k < top_k; ++k)
                        rows_with_weights.host_weights[static_cast<size_t>(k)] = t_weights[k];
                    last = ops::moe_ordered_accumulate_cpu_host_rows(ctx, row_down, nullptr,
                        y_t, 1, top_k, hidden_size_, rows_with_weights, sh_out_t, sh_gate_t,
                        device_event_live ? &device_last : nullptr);
                } else {
                    float* row_weights_dev = verify_weights_.valid()
                        ? (verify_weights_.data_as<float>() + static_cast<size_t>(t) * top_k)
                        : (*resident_weights_active()).data_as<float>();
                    if (aila::q4e::moe_copy_via_copyq() && copy_q_) {
                        last = aila::q4e::submit_host_copy(ctx, &staging_copy_queue(), row_weights_dev,
                            t_weights, top_k * sizeof(float), copy_order);
                    } else {
                        ctx.queue().memcpy(row_weights_dev, t_weights, top_k * sizeof(float));
                    }
                    last = ops::moe_ordered_accumulate_down_rows(ctx, row_down, row_weights_dev,
                        y_t, 1, top_k, hidden_size_, sh_out_t, sh_gate_t, &last,
                        expert_executor().ResidentCpuResultPacket());
                }
                expert_executor().FinishResidentCpuRead(last);
            }
        }

        if (resident_probe_) resident_probe_(resident_probe_data_, *this, layer);
        return last;
    }
    return sycl::event{};
}

namespace {
void moe_mark(const char* tag, int layer);
void moe_markf(const char* tag, int layer, const char* msg) {
    static const bool on = aila::env::read_flag("AILA_Q4E_LS_STAGE_SYNC", false);
    if (!on) return;
    FILE* f = nullptr;
    if (fopen_s(&f, "C:\\Aila\\tmp\\lsmark.txt", "a") == 0 && f != nullptr) {
        std::fprintf(f, "%s L=%d %s\n", tag, layer, msg ? msg : "");
        std::fflush(f);
        std::fclose(f);
    }
}
void moe_sync(Context& ctx, const char* tag, int layer) {
    if (!aila::env::read_flag("AILA_Q4E_LS_STAGE_SYNC", false)) return;
    try {
        ctx.queue().wait_and_throw();
        moe_mark(tag, layer);
    } catch (const std::exception& e) {
        const std::string m = std::string(tag) + ": " + e.what();
        moe_markf("EXC", layer, m.c_str());
        throw;
    }
}
void moe_mark(const char* tag, int layer) {
    static const bool on = aila::env::read_flag("AILA_Q4E_LS_STAGE_SYNC", false);
    if (!on) return;
    FILE* f = nullptr;
    if (fopen_s(&f, "C:\\Aila\\tmp\\lsmark.txt", "a") == 0 && f != nullptr) {
        std::fprintf(f, "%s L=%d\n", tag, layer);
        std::fflush(f);
        std::fclose(f);
    }
}
}

sycl::event Qwen4ExpBnb4Backend::RunAdaptivePrefill(Context& ctx,int layer,bool fuse_shared,int count) {
    moe_mark("moe_enter", layer);
    // Routing scratch is per shard, not per backend: the peer thread used to
    // overwrite the primary's bitmap / unique list / slot table mid-dispatch, so
    // the primary staged experts that were already GPU-resident and died on
    // "Cold expert is missing its RAM owner". Indexing by active_shard_ keeps the
    // two dispatches fully independent while staying plain storage (thread_local
    // broke the copy executor, which reads these on its own threads).
    const size_t routing_shard = size_t(active_shard_) & 1;
    auto& prefill_expert_uses_ = prefill_expert_uses_arr_[routing_shard];
    auto& prefill_unique_ = prefill_unique_arr_[routing_shard];
    auto& adaptive_prefill_slots_ = adaptive_prefill_slots_arr_[routing_shard];
    static const bool s_moe_in = aila::env::read_flag("AILA_Q4E_MOE_TRACE", false);
    if (s_moe_in) AILA_LOG_INFO("[MoeEnter] L=%d count=%d", layer, count);
    const int top_k=cfg_.num_experts_per_tok;
    // Synthetic load-time warmup must not steer the adaptive hotset.
    if (cold_epoch_enabled_) {
        const float prefill_weight = std::min(1.0f, 32.0f / static_cast<float>(std::max(1, count)));
        expert_cache().ObserveRouting(layer, router_host_ids_, count * top_k, prefill_weight);
    }
    if (export_enabled_ && cold_epoch_enabled_) export_policy_.Observe(layer, router_host_ids_, count, top_k, true);
    std::fill(prefill_expert_uses_.begin(),prefill_expert_uses_.end(),0);
    prefill_unique_.clear();
    for (int i=0;i<count*top_k;++i) {
        const int e=router_host_ids_[i];
        if (e<0 || e>=cfg_.num_experts) throw std::runtime_error("Invalid Qwen4Exp route");
        ++prefill_expert_uses_[e];
    }
    xmx_plan_cursor_ = 0;
    xmx_route_bucketed_ = false;
    static const bool s_bucket_route = aila::env::read_flag("AILA_Q4E_XMX_BUCKET_ROUTE", true);
    static const int s_prefill_xmx_gate_rows_top =
        std::max(0, aila::env::read_int("AILA_Q4E_PREFILL_EXPERT_XMX_GATE_ROWS", 1024));
    if (s_bucket_route && prefill_expert_xmx_ && count >= s_prefill_xmx_gate_rows_top &&
        expert_offsets_host_ && expert_curr_pos_host_ &&
        expert_map_token_host_ && expert_map_rank_host_) {
        int off = 0;
        for (int e = 0; e < cfg_.num_experts; ++e) {
            expert_offsets_host_[e] = off;
            expert_curr_pos_host_[e] = off;
            off += prefill_expert_uses_[e];
        }
        expert_offsets_host_[cfg_.num_experts] = off;
        const int routed_rows = count * top_k;
        for (int i = 0; i < routed_rows; ++i) {
            const int e = router_host_ids_[i];
            const int pos = expert_curr_pos_host_[e]++;
            expert_map_token_host_[pos] = i / top_k;
            expert_map_rank_host_[pos] = i % top_k;
        }
        xmx_route_bucketed_ = true;
    }
    if (s_moe_in) AILA_LOG_INFO("[MoeEnter] L=%d routing ok cursor=%d", layer, xmx_plan_cursor_);
    const auto& metadata=nested_meta_for(layer);
    for (int e=0;e<cfg_.num_experts;++e) {
        const int slot=expert_cache().GetSlot(layer,e);
        if (prefill_expert_uses_[e] && slot>=0) {
            prefill_unique_.push_back(e);
            adaptive_prefill_slots_[e]=expert_cache().GetResidentSlotDev(slot,&metadata);
        }
    }
    const int hits=int(prefill_unique_.size());
    for (int e=0;e<cfg_.num_experts;++e) {
        if (!prefill_expert_uses_[e] || expert_cache().GetSlot(layer,e)>=0) continue;
        prefill_unique_.push_back(e);
    }
    if (aila::env::read_flag("AILA_Q4E_PROFILE_MOE", false)) {
        if (FILE* pf = nullptr; fopen_s(&pf, "C:\\Aila\\tmp\\moe_prof.txt", "a") == 0 && pf != nullptr) {
            std::fprintf(pf, "rd shard=%d layer=%d count=%d hits=%d uniq=%d xmx=%d bytes=%d\n",
                         active_shard_, layer, count, hits, int(prefill_unique_.size()),
                         int(prefill_expert_xmx_), xmx_plan_bytes_);
            std::fclose(pf);
        }
    }
    const int min_rows = std::numeric_limits<int>::max();
    int act_start=0,tile_start=0;
    sycl::event last{};
    const int staging_banks=expert_cache().StagingBanks();
    const int lookahead=std::max(1,staging_banks-1);
    const int slots_per_chunk=expert_cache().StagingSlotsPerBuffer();
    const bool l0tr = (layer == 0 && layer_split_at_ > 0 &&
                       aila::env::read_flag("AILA_Q4E_GDN_TRACE", false));
    if (l0tr) {
        const auto dev_name = ctx.queue().get_device().get_info<sycl::info::device::name>();
        const void* a0 = adaptive_caches_[0].IsAllocated() ? adaptive_caches_[0].GetSlotDevicePtr(0) : nullptr;
        const void* a1 = adaptive_caches_[1].IsAllocated() ? adaptive_caches_[1].GetSlotDevicePtr(0) : nullptr;
        const void* s0 = hits ? static_cast<const void*>(
            adaptive_prefill_slots_[prefill_unique_[0]].gate_up_packed) : nullptr;
        AILA_LOG_INFO("[ExpTrace] enter count=%d hits=%d uniq=%d banks=%d spc=%d direct=%d dev=%s cache=%d usm=%.1fMB",
                      count, hits, int(prefill_unique_.size()), staging_banks, slots_per_chunk,
                      direct_arena_stage_ ? 1 : 0, dev_name.c_str(), active_cache_,
                      ctx.current_allocated_bytes() / double(1ULL << 20));
        AILA_LOG_INFO("[ExpTrace] ptrs x=%p h=%p down=%p arena0=%p arena1=%p slot=%p",
                      static_cast<const void*>(buf().x.data()),
                      static_cast<const void*>(buf().moe_h.data()),
                      static_cast<const void*>(buf().moe_down_acc.data()), a0, a1, s0);
    }
    if (hits) {
        const auto* ready=expert_cache().ResidentReady();
        if (l0tr) {
            ctx.queue().wait_and_throw();
            AILA_LOG_INFO("[ExpTrace] pre-gemm sync ok");
        }
        if (l0tr) AILA_LOG_INFO("[ExpTrace] hits begin n=%d", hits);
        last=RunGroupedExperts(ctx,layer,count,0,hits,act_start,tile_start,min_rows,ready ? *ready : sycl::event{});
        if (l0tr) AILA_LOG_INFO("[ExpTrace] hits done");
        expert_cache().RecordResidentConsumer(last);
    }
    static const bool staging_pump_logged=[&](){
        AILA_LOG_DEBUG("[Q4E PrefillStage] banks=%d lookahead=%d slots_per_bank=%d",staging_banks,lookahead,slots_per_chunk);
        return true;
    }();
    (void)staging_pump_logged;
    const int total_unique=int(prefill_unique_.size());
    const int bank_first=hits;
    const int num_chunks=total_unique>bank_first ? (total_unique-bank_first+slots_per_chunk-1)/slots_per_chunk : 0;
    std::array<StagingBatch,aila::AdaptiveCacheConfig::kMaxStagingBanks> staged_window{};
    auto chunk_begin=[&](int c){ return bank_first+c*slots_per_chunk; };
    auto chunk_count=[&](int c){ return std::min(slots_per_chunk,total_unique-chunk_begin(c)); };
    auto stage_chunk=[&](int c){
        const int s=chunk_begin(c),n=chunk_count(c);
        if (l0tr) AILA_LOG_INFO("[ExpTrace] stage begin c=%d s=%d n=%d", c, s, n);
        auto batch=expert_cache().StageColdExpertsAsync(host_arena_,staging_copy_queue(),layer,
            prefill_unique_.data()+s,n,ping_pong_index_,&expert_executor(), direct_arena_stage_);
        if (l0tr) AILA_LOG_INFO("[ExpTrace] stage done c=%d pp=%d", c, batch.ping_pong_index);
        ping_pong_index_=(ping_pong_index_+1)%staging_banks;
        for (int j=0;j<n;++j)
            adaptive_prefill_slots_[prefill_unique_[s+j]]=expert_cache().GetStagingSlotDev(batch.ping_pong_index,j,&metadata);
        staged_window[c%aila::AdaptiveCacheConfig::kMaxStagingBanks]=batch;
    };
    // Round 3 instrumentation (AILA_Q4E_PREFILL_EXPERT_TIMING=1): the expert phase is already
    // pipelined - it stages `lookahead` chunks ahead and hands each chunk's ready_event to
    // RunGroupedExperts as a dependency instead of waiting on the host - so the open question is
    // whether the host still blocks inside the staging call itself. These timers print the host wall
    // time of stage_chunk against RunGroupedExperts per chunk, which separates "the host is blocking"
    // from "the device is genuinely serialised by dependencies".
    static const bool s_prefill_expert_timing =
        aila::env::read_flag("AILA_Q4E_PREFILL_EXPERT_TIMING", false);
    static const bool s_stage_dequant_fence =
        aila::env::read_flag("AILA_Q4E_STAGE_DEQUANT_FENCE", true);
    for (int c=0;c<lookahead&&c<num_chunks;++c) stage_chunk(c);
    for (int c=0;c<num_chunks;++c) {
        const auto& batch=staged_window[c%aila::AdaptiveCacheConfig::kMaxStagingBanks];
        const auto t_gemm0 = std::chrono::steady_clock::now();
        sycl::event staging_consumer{};
        last=RunGroupedExperts(ctx,layer,count,chunk_begin(c),chunk_count(c),act_start,tile_start,min_rows,batch.ready_event,
                               0,0,nullptr,nullptr,nullptr,nullptr,&staging_consumer);
        if (l0tr) AILA_LOG_INFO("[ExpTrace] gemm done c=%d", c);
        const double gemm_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_gemm0).count();
        expert_cache().RecordStagingConsumer(
            batch.ping_pong_index,
            (s_stage_dequant_fence && staging_consumer != sycl::event{}) ? staging_consumer : last);
        const int next_chunk=c+lookahead;
        double stage_ms = 0.0;
        if (next_chunk<num_chunks) {
            const auto t_stage0 = std::chrono::steady_clock::now();
            stage_chunk(next_chunk);
            stage_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_stage0).count();
        }
        if (s_prefill_expert_timing) {
            AILA_LOG_INFO("[Q4E PrefillExpertTiming] layer=%d chunk=%d/%d gemm_host_ms=%.3f stage_host_ms=%.3f",
                          layer, c + 1, num_chunks, gemm_ms, stage_ms);
            // Same numbers to a side file: the shared logger truncates/drops
            // these lines when the per-layer [LayerSplit] trace is echoing.
            if (FILE* sf = nullptr;
                fopen_s(&sf, "C:\\Aila\\tmp\\ls_exp.txt", "a") == 0 && sf != nullptr) {
                std::fprintf(sf, "shard=%d layer=%d chunk=%d/%d count=%d gemm_host_ms=%.3f stage_host_ms=%.3f\n",
                             active_cache_, layer, c + 1, num_chunks, count, gemm_ms, stage_ms);
                std::fflush(sf);
                std::fclose(sf);
            }
        }
    }
    if (act_start!=count*top_k) throw std::logic_error("Incomplete Qwen4Exp prefill routing map");
    ctx.queue().memcpy(batch_weights_dev_,router_host_weights_,size_t(count)*top_k*sizeof(float));
    return ops::moe_ordered_accumulate_down_rows(ctx,buf().moe_down_acc.data_as<float>(),batch_weights_dev_,
        buf().y.data_as<bf16>(),count,top_k,hidden_size_,
        fuse_shared ? buf().shared_out_buf.data_as<bf16>() : nullptr,
        fuse_shared ? buf().shared_gate_buf.data_as<bf16>() : nullptr,&last,nullptr);
}

sycl::event Qwen4ExpBnb4Backend::RunGroupedExperts(
    Context& ctx, int layer, int count, int firstUnique, int numUnique,
    int& actStart, int& tileStart, int minRows, const sycl::event& ready,
    int route_base, int token_base, const int* use_counts,
    const bf16* x_base, bf16* moe_h_base, float* down_acc_base,
    sycl::event* staging_consumer_out) {
    // Ablation: skip the grouped-expert stage (delta = its real wall cost).
    static const int s_ablate_stage = aila::env::read_int("AILA_Q4E_ABLATE_STAGE", 0);
    if (s_ablate_stage & 2) return sycl::event{};
    const size_t routing_shard = size_t(active_shard_) & 1;
    auto& prefill_expert_uses_ = prefill_expert_uses_arr_[routing_shard];
    auto& prefill_unique_ = prefill_unique_arr_[routing_shard];
    auto& adaptive_prefill_slots_ = adaptive_prefill_slots_arr_[routing_shard];
    const int top_k = cfg_.num_experts_per_tok;
    const int* uses = use_counts ? use_counts : prefill_expert_uses_.data();
    const bf16* x_dev = x_base ? x_base : buf().x.data_as<bf16>();
    bf16* h_dev = moe_h_base ? moe_h_base : buf().moe_h.data_as<bf16>();
    float* down_dev = down_acc_base ? down_acc_base : buf().moe_down_acc.data_as<float>();
    // R1 expert-XMX consumer. Only the plain prefill call shape is replaced;
    // every other (test/alternate-base) call stays on the ALU path verbatim.
    //
    // Row-count gate: the systolic units only pay once M is large. Measured on
    // tools/prefill-bench.ps1 at the shipped 8192 chunk, XMX against ALU is
    //   M=2026 13,396 vs 11,838 ms (loses 13%)   M=2995 15,641 vs 15,412 (loses 1%)
    //   M=4952 19,971 vs 22,483 ms (wins 13%)    M=7878 26,159 vs 33,042 (wins 26%)
    // so the crossover is between 2995 and 4952 and 4096 is the gate. Note that
    // AILA_Q4E_PREFILL_EXPERT_XMX_MIN_M is NOT this knob - it is a padded-band
    // parameter, and raising it to 4096 forced every band to pad that far and
    // measured 39,636 ms at M=7878 against 26,159 ms.
    static const int s_prefill_xmx_gate_rows =
        std::max(0, aila::env::read_int("AILA_Q4E_PREFILL_EXPERT_XMX_GATE_ROWS", 1024));
    if (prefill_expert_xmx_ && count >= s_prefill_xmx_gate_rows &&
        use_counts == nullptr && x_base == nullptr && moe_h_base == nullptr &&
        down_acc_base == nullptr && route_base == 0 && token_base == 0) {
        return RunGroupedExpertsXmx(ctx, layer, count, firstUnique, numUnique, actStart, ready,
                                    staging_consumer_out);
    }
    static const bool reuse = aila::env::read_flag("AILA_Q4E_WEIGHT_REUSE", true);
    static const bool quads = aila::env::read_flag("AILA_Q4E_4TOKEN_REUSE", true);
    static const bool eights = aila::env::read_flag("AILA_Q4E_8TOKEN_REUSE", false);
    int ne = 0, nq = 0, np = 0, ns = 0, nx = 0;
    for (int u = firstUnique; u < firstUnique + numUnique; ++u) {
        const int n = uses[prefill_unique_[u]];
        if (n >= minRows) nx += n;
        else {
            ne += reuse && eights ? n / 8 : 0;
            const int rem8 = reuse && eights ? n % 8 : n;
            nq += reuse && quads ? rem8 / 4 : 0;
            const int rem4 = reuse && quads ? rem8 % 4 : rem8;
            np += reuse ? rem4 / 2 : 0;
            ns += reuse ? rem4 % 2 : rem4;
        }
    }
    const int alu = ne * 8 + nq * 4 + np * 2 + ns;
    // Eights lead the ALU layout so the descending-width dispatch chain keeps
    // every section behind its own gate/up section. With the default zero
    // eights this reduces to the HEAD quad/pair/single layout verbatim.
    int eo = actStart, qo = eo + ne * 8, po = qo + nq * 4, so = po + np * 2, xo = actStart + alu;
    const int tileBegin = tileStart;
    std::fill_n(expert_offsets_host_, cfg_.num_experts, -1);
    for (int u = firstUnique; u < firstUnique + numUnique; ++u) {
        const int e = prefill_unique_[u], n = uses[e];
        expert_curr_pos_host_[e] = 0;
        expert_offsets_host_[e] = n >= minRows ? xo : -2;
        if (n >= minRows) {
            for (int row = 0; row < n; row += 8)
                expert_tiles_host_[tileStart++] = {xo + row, std::min(8, n - row)};
            xo += n;
        } else {
            const int g = reuse && eights ? n / 8 : 0;
            const int rem = n - g * 8;
            const int q = reuse && quads ? rem / 4 : 0;
            const int rem4 = rem - q * 4, p = reuse ? rem4 / 2 : 0;
            expert_eight_pos_host_[e] = eo; eo += g * 8;
            expert_quad_pos_host_[e] = qo; qo += q * 4;
            expert_pair_pos_host_[e] = po; po += p * 2;
            expert_single_pos_host_[e] = so; so += rem4 - p * 2;
        }
    }
    for (int i = 0; i < count * top_k; ++i) {
        const int e = router_host_ids_[route_base + i], base = expert_offsets_host_[e];
        if (base == -1) continue; // another ready/miss microbatch
        const int seen = expert_curr_pos_host_[e]++, n = uses[e];
        int pos;
        if (base >= 0) pos = base + seen;
        else {
            const int g = reuse && eights ? (n / 8) * 8 : 0;
            const int q = reuse && quads ? ((n - g) / 4) * 4 : 0;
            const int p = reuse ? ((n - g - q) / 2) * 2 : 0;
            pos = seen < g ? expert_eight_pos_host_[e] + seen :
                seen < g + q ? expert_quad_pos_host_[e] + seen - g :
                seen < g + q + p ? expert_pair_pos_host_[e] + seen - g - q :
                expert_single_pos_host_[e] + seen - g - q - p;
        }
        expert_map_token_host_[pos] = token_base + i / top_k;
        expert_map_rank_host_[pos] = i % top_k;
        expert_map_slot_host_[pos] = adaptive_prefill_slots_[e];
    }
    moe_mark("moe_staged", layer);
    if (aila::env::read_flag("AILA_Q4E_MOE_TRACE", false)) AILA_LOG_INFO("[MoeEnter] L=%d staging done alu=%d nx=%d tileStart=%d", layer, alu, nx, tileStart);
    const int acts = alu + nx, tiles = tileStart - tileBegin;
    const bool mtrace = aila::env::read_flag("AILA_Q4E_MOE_TRACE", false);
    const bool mtr = mtrace || (layer == 0 && aila::env::read_flag("AILA_Q4E_GDN_TRACE", false));
    if (mtr) AILA_LOG_INFO("[ExpTrace] copy begin acts=%d tiles=%d alu=%d nx=%d", acts, tiles, alu, nx);
    // Microbatches use disjoint slices: host descriptors remain immutable until
    // their DMA is done. The next layer's router wait drains these consumers.
    {
        sycl::queue& q = ctx.queue();
        if (mtr) AILA_LOG_INFO("[ExpTrace] queue acquired dev=%s",
                               q.get_device().get_info<sycl::info::device::name>().c_str());
        try {
            q.memcpy(expert_map_token_dev_ + actStart, expert_map_token_host_ + actStart,
                     size_t(acts) * sizeof(int));
        } catch (const sycl::exception& ex) {
            AILA_LOG_INFO("[ExpTrace] memcpy1 threw: %s", ex.what());
            throw;
        }
        if (mtr) AILA_LOG_INFO("[ExpTrace] memcpy1 submitted");
        moe_sync(ctx, "moe_c1_token", layer);
    }
    if (mtrace) { ctx.queue().wait_and_throw(); AILA_LOG_INFO("[ExpTrace] L=%d token copy ok", layer); }
    if (mtr) AILA_LOG_INFO("[ExpTrace] copy token done");
    moe_sync(ctx, "moe_c2_rank", layer);
    ctx.queue().memcpy(expert_map_rank_dev_ + actStart, expert_map_rank_host_ + actStart, size_t(acts) * sizeof(int));
    if (mtrace) { ctx.queue().wait_and_throw(); AILA_LOG_INFO("[ExpTrace] L=%d rank copy ok", layer); }
    if (mtr) AILA_LOG_INFO("[ExpTrace] copy rank done");
    moe_sync(ctx, "moe_c3_slot", layer);
    ctx.queue().memcpy(expert_map_slot_dev_ + actStart, expert_map_slot_host_ + actStart, size_t(acts) * sizeof(ops::MoeExpertSlotDev));
    if (mtrace) { ctx.queue().wait_and_throw(); AILA_LOG_INFO("[ExpTrace] L=%d slot copy ok", layer); }
    if (mtr) AILA_LOG_INFO("[ExpTrace] copy slot done");
    moe_sync(ctx, "moe_c4_tiles", layer);
    auto* tilesDev = reinterpret_cast<ops::MoeExpertTile*>(expert_tiles_dev_.data());
    if (tiles) ctx.queue().memcpy(tilesDev + tileBegin, expert_tiles_host_ + tileBegin, size_t(tiles) * sizeof(ops::MoeExpertTile));
    if (mtrace) { ctx.queue().wait_and_throw(); AILA_LOG_INFO("[ExpTrace] L=%d tiles copy ok acts=%d tiles=%d", layer, acts, tiles); }
    if (mtr) AILA_LOG_INFO("[ExpTrace] copy tiles done");
    sycl::event last = ready;
    const bool nested = true;
    const bool nested_fixed256 = true;
    {
        char amsg[256];
        int v[4] = {-1, -1, -1, -1};
        if (!prefill_unique_.empty()) {
            const auto& sl0 = adaptive_prefill_slots_[prefill_unique_[0]];
            const void* ptrs[4] = { (const void*)sl0.gate_up_packed, (const void*)sl0.gate_up_absmax,
                                    (const void*)sl0.gate_up_nested.codes, (const void*)sl0.down_packed };
            for (int k = 0; k < 4; ++k) {
                if (ptrs[k] == nullptr) { v[k] = 7; continue; }
                try {
                    v[k] = (sycl::get_pointer_device(ptrs[k], ctx.queue().get_context()) == ctx.device()) ? 1 : 0;
                } catch (...) { v[k] = 9; }
            }
        }
        std::snprintf(amsg, sizeof(amsg), "alu=%d acts=%d uq=%d gp=%d ga=%d ncod=%d dp=%d", alu, acts,
                      int(prefill_unique_.size()), v[0], v[1], v[2], v[3]);
        moe_markf("moe_alu_begin", layer, amsg);
    }
    if (alu) {
        // P9: one-shot evidence that an AILA_Q4E_PREFILL_ACT_SLM arm really took
        // the SLM-staged expert kernels. The ops layer owns the routing rule; this
        // records the flag and the shapes so a run can prove which path it took
        // (see docs/plans/qwen38-r1-moe-kernel-slmbound-2026-10-16.md).
        static const bool act_slm_reported = [&] {
            static const bool act_slm = aila::env::read_flag("AILA_Q4E_PREFILL_ACT_SLM", false);
            AILA_LOG_DEBUG(
                "[Q4E PrefillActSlm] enabled=%d in_features=%d intermediate_size=%d "
                "gate_up_quad_tile_bytes=%d",
                act_slm ? 1 : 0, hidden_size_, cfg_.moe_intermediate_size,
                4 * hidden_size_ * static_cast<int>(sizeof(bf16)));
            return true;
        }();
        (void)act_slm_reported;
        last = ops::moe_expert_major_prefill_gate_up(ctx, expert_map_slot_dev_ + actStart,
            expert_map_token_dev_ + actStart, expert_map_rank_dev_ + actStart, nullptr,
            x_dev, h_dev, alu, top_k,
            hidden_size_, cfg_.moe_intermediate_size, 64, &last, nested, np, nq, ne, nested_fixed256);
        moe_sync(ctx, "moe_alu_gu_ok", layer);
        last = ops::moe_expert_major_prefill_down(ctx, expert_map_slot_dev_ + actStart,
            expert_map_token_dev_ + actStart, expert_map_rank_dev_ + actStart, nullptr,
            h_dev, down_dev, alu, top_k,
            cfg_.moe_intermediate_size, hidden_size_, 64, &last, nested, np, nq, ne, false, nested_fixed256);
        moe_sync(ctx, "moe_alu_ok", layer);
    }
    (void)tiles;
    (void)tilesDev;
    (void)tileBegin;
    if (expert_quality_probe_)
        last = expert_quality_probe_(expert_quality_probe_data_, *this, layer,
                                     count, actStart, acts, last);
    actStart += acts;
    return last;
}

sycl::event Qwen4ExpBnb4Backend::RunGroupedExpertsXmx(Context& ctx, int layer, int count,
    int firstUnique, int numUnique, int& actStart, const sycl::event& ready,
    sycl::event* staging_consumer_out) {
    (void)layer;
    const size_t routing_shard = size_t(active_shard_) & 1;
    auto& prefill_expert_uses_ = prefill_expert_uses_arr_[routing_shard];
    auto& prefill_unique_ = prefill_unique_arr_[routing_shard];
    auto& adaptive_prefill_slots_ = adaptive_prefill_slots_arr_[routing_shard];
    const int top_k = cfg_.num_experts_per_tok;
    const int hidden = hidden_size_;
    const int intermediate = cfg_.moe_intermediate_size;
    const int routed_rows = count * top_k;
    const bf16* x_dev = buf().x.data_as<bf16>();
    float* down_dev = buf().moe_down_acc.data_as<float>();
    static const int rows_budget =
        std::max(16, aila::env::read_int("AILA_Q4E_PREFILL_EXPERT_XMX_ROWS", 4096));
    static const bool s_single_plan_copy =
        aila::env::read_flag("AILA_Q4E_XMX_SINGLE_PLAN_COPY", true);
    static const bool s_compact_xmx =
        aila::env::read_flag("AILA_Q4E_PREFILL_EXPERT_XMX_COMPACT", true);
    const bool use_compact = s_compact_xmx && !xmx_scratch_.w_f16;
    static const int min_band_env =
        std::max(0, aila::env::read_int("AILA_Q4E_PREFILL_EXPERT_XMX_MIN_M", 192));
    const int effective_min_band = (count < 4096) ? std::min(min_band_env, 64) : min_band_env;
    const int min_band = effective_min_band > 0 ? ((effective_min_band + 15) & ~15) : 0;
    const int max_band_rows = xmx_scratch_.max_chunk_rows;
    static const int s_split_band_max =
        std::max(64, aila::env::read_int("AILA_Q4E_PREFILL_EXPERT_XMX_MAX_M", 256));
    const int split_band_rows = use_compact
        ? std::min(max_band_rows, rows_budget)
        : ((count >= 1024 && xmx_route_bucketed_)
            ? std::min(max_band_rows, s_split_band_max)
            : max_band_rows);

    xmx_members_.clear();
    int total_rows = 0;
    for (int u = firstUnique; u < firstUnique + numUnique; ++u) {
        const int e = prefill_unique_[u];
        const int n = prefill_expert_uses_[e];
        if (n <= 0) continue;
        total_rows += n;
        for (int off = 0; off < n; off += split_band_rows) {
            xmx_members_.push_back({e, off, std::min(split_band_rows, n - off)});
        }
    }
    if (xmx_members_.empty()) return ready;
    std::sort(xmx_members_.begin(), xmx_members_.end(),
        [](const XmxPlanMember& a, const XmxPlanMember& b) {
            if (a.rows != b.rows) return a.rows > b.rows;
            if (a.expert != b.expert) return a.expert < b.expert;
            return a.offset < b.offset;
        });

    sycl::event last = ready;
    sycl::event last_dequant = ready;
    // Pre-warmed oneDNN primitives exist only for M in {64, 128, 192, 256}, so a
    // large prefill rounds every band up to a 64-row multiple instead of
    // JIT-compiling a new matmul per encountered M mid-prefill.
    const bool canonical_band = count >= 1024;
    auto canonical_rows = [canonical_band](int rows) {
        const int rounded = (rows + 15) & ~15;
        return (canonical_band && rounded <= 256) ? ((rounded + 63) & ~63) : rounded;
    };
    size_t mi = 0;
    while (mi < xmx_members_.size()) {
        const size_t chunk_begin = mi;
        int b_count = 0, max_rows = 0, total_chunk_rows = 0;
        int rows_per_band = 0;
        if (use_compact) {
            const int compact_cap = std::min(rows_budget, max_band_rows);
            while (mi < xmx_members_.size() && b_count < 16) {
                const int n = xmx_members_[mi].rows;
                if (b_count > 0 && total_chunk_rows + n > compact_cap) break;
                max_rows = std::max(max_rows, n);
                total_chunk_rows += n;
                ++b_count;
                ++mi;
            }
            if (total_chunk_rows > max_band_rows) {
                throw std::runtime_error("Qwen4Exp: compact XMX chunk exceeds scratch capacity");
            }
        } else {
            if (xmx_members_[mi].rows > rows_budget) {
                b_count = 1;
                max_rows = xmx_members_[mi].rows;
                total_chunk_rows = xmx_members_[mi].rows;
                ++mi;
            } else {
                while (mi < xmx_members_.size() && b_count < 16) {
                    const int n = xmx_members_[mi].rows;
                    const int m_try = std::max(canonical_rows(std::max(max_rows, n)), min_band);
                    if (b_count > 0 && size_t(b_count + 1) * size_t(m_try) > size_t(rows_budget)) break;
                    max_rows = std::max(max_rows, n);
                    total_chunk_rows += n;
                    ++b_count;
                    ++mi;
                }
            }
            rows_per_band = std::max(canonical_rows(max_rows), min_band);
            if (size_t(b_count) * size_t(rows_per_band) > size_t(max_band_rows)) {
                throw std::runtime_error("Qwen4Exp: XMX chunk exceeds scratch capacity");
            }
        }

        const int bank = xmx_bank_;
        const size_t c_bases_bytes = size_t(17) * sizeof(int);
        const size_t c_rows_bytes = size_t(total_chunk_rows) * sizeof(int);
        const size_t c_ranks_off = c_bases_bytes + c_rows_bytes;
        const size_t c_slots_off = (c_ranks_off + c_rows_bytes + 63u) & ~size_t(63u);
        const size_t c_slots_bytes = size_t(b_count) * sizeof(ops::MoeExpertSlotDev);
        const size_t c_total_bytes = (c_slots_off + c_slots_bytes + 63u) & ~size_t(63u);
        const bool use_compact_pinned = s_single_plan_copy && xmx_plan_pinned_[0] != nullptr &&
            (size_t(xmx_plan_cursor_) + c_total_bytes <= size_t(xmx_plan_bytes_));

        unsigned char* host_base = use_compact_pinned
            ? (xmx_plan_pinned_[0] + xmx_plan_cursor_)
            : (xmx_plan_pinned_[bank] ? xmx_plan_pinned_[bank] : xmx_plan_host_[bank].data());
        unsigned char* dev_base = use_compact_pinned
            ? (xmx_plan_dev_[0] + xmx_plan_cursor_)
            : xmx_plan_dev_[bank];
        const size_t tok_off = use_compact_pinned ? c_bases_bytes : size_t(xmx_tokens_off_);
        const size_t rnk_off = use_compact_pinned ? c_ranks_off : size_t(xmx_ranks_off_);
        const size_t slt_off = use_compact_pinned ? c_slots_off : size_t(xmx_slots_off_);

        auto* bases = reinterpret_cast<int*>(host_base);
        auto* tokens = reinterpret_cast<int*>(host_base + tok_off);
        auto* ranks = reinterpret_cast<int*>(host_base + rnk_off);
        auto* slots = reinterpret_cast<ops::MoeExpertSlotDev*>(host_base + slt_off);

        int packed = 0;
        if (xmx_route_bucketed_) {
            for (int b = 0; b < b_count; ++b) {
                const auto& m = xmx_members_[chunk_begin + b];
                bases[b] = packed;
                slots[b] = adaptive_prefill_slots_[m.expert];
                const int src_off = expert_offsets_host_[m.expert] + m.offset;
                std::memcpy(tokens + packed, expert_map_token_host_ + src_off, size_t(m.rows) * sizeof(int));
                std::memcpy(ranks + packed, expert_map_rank_host_ + src_off, size_t(m.rows) * sizeof(int));
                packed += m.rows;
            }
            bases[b_count] = packed;
        } else {
            std::fill_n(expert_offsets_host_, cfg_.num_experts, -1);
            for (int b = 0; b < b_count; ++b) {
                const auto& m = xmx_members_[chunk_begin + b];
                bases[b] = packed;
                slots[b] = adaptive_prefill_slots_[m.expert];
                expert_offsets_host_[m.expert] = b;
                expert_curr_pos_host_[m.expert] = 0;
                packed += m.rows;
            }
            bases[b_count] = packed;
            for (int i = 0; i < routed_rows; ++i) {
                const int e = router_host_ids_[i];
                const int b = expert_offsets_host_[e];
                if (b < 0) continue;
                const auto& m = xmx_members_[chunk_begin + b];
                const int k = expert_curr_pos_host_[e]++;
                if (k < m.offset || k >= m.offset + m.rows) continue;
                const int pos = bases[b] + (k - m.offset);
                tokens[pos] = i / top_k;
                ranks[pos] = i % top_k;
            }
        }

        moe_sync(ctx, "moe_c5_plan", layer);
        static const bool s_xmx_trace = aila::env::read_flag("AILA_Q4E_MOE_TRACE", false);
        if (s_xmx_trace) {
            AILA_LOG_INFO("[XmxTrace] b=%d packed=%d compact=%d host_base=%p bases=%p tok=%p rnk=%p slt=%p dev=%p",
                          b_count, packed, int(use_compact_pinned), (void*)host_base, (void*)bases,
                          (void*)tokens, (void*)ranks, (void*)slots, (void*)dev_base);
        }
        if (use_compact_pinned) {
            ctx.queue().memcpy(dev_base, host_base, c_slots_off + c_slots_bytes);
            xmx_plan_cursor_ += int(c_total_bytes);
        } else {
            ctx.queue().memcpy(dev_base, bases, size_t(b_count + 1) * sizeof(int));
            ctx.queue().memcpy(dev_base + tok_off, tokens, size_t(packed) * sizeof(int));
            ctx.queue().memcpy(dev_base + rnk_off, ranks, size_t(packed) * sizeof(int));
            ctx.queue().memcpy(dev_base + slt_off, slots,
                               size_t(b_count) * sizeof(ops::MoeExpertSlotDev));
        }

        moe_sync(ctx, "moe_c6_copies", layer);
        if (s_xmx_trace) { ctx.queue().wait_and_throw(); AILA_LOG_INFO("[XmxTrace] copies ok"); }
        ops::MoeExpertXmxChunk chunk{};
        chunk.num_experts = b_count;
        chunk.top_k = top_k;
        chunk.rows_per_band = rows_per_band;
        chunk.total_rows = use_compact ? total_chunk_rows : 0;
        chunk.member_row_base = reinterpret_cast<const int*>(dev_base);
        chunk.member_token_ids = reinterpret_cast<const int*>(dev_base + tok_off);
        chunk.member_ranks = reinterpret_cast<const int*>(dev_base + rnk_off);
        chunk.slots = reinterpret_cast<const ops::MoeExpertSlotDev*>(dev_base + slt_off);
        moe_mark("moe_kern_begin", layer);
        last = ops::moe_expert_xmx_prefill_chunk(ctx, xmx_scratch_, chunk, bank, x_dev, down_dev,
                                                 hidden, intermediate, 64, &ready, &last_dequant);
        static const bool s_prof_moe = aila::env::read_flag("AILA_Q4E_PROFILE_MOE", false);
        if (s_prof_moe) {
            // Diagnostic only: serialise dequant then GEMM so the split is visible.
            const auto t_dq0 = std::chrono::steady_clock::now();
            last_dequant.wait_and_throw();
            const auto t_dq1 = std::chrono::steady_clock::now();
            last.wait_and_throw();
            const auto t_gm1 = std::chrono::steady_clock::now();
            static std::atomic<long long> acc_dq_us{0}, acc_gm_us{0}, acc_chunks{0};
            acc_dq_us += std::chrono::duration_cast<std::chrono::microseconds>(t_dq1 - t_dq0).count();
            acc_gm_us += std::chrono::duration_cast<std::chrono::microseconds>(t_gm1 - t_dq1).count();
            const long long n = ++acc_chunks;
            if (FILE* pf = nullptr; fopen_s(&pf, "C:\\Aila\\tmp\\moe_prof.txt", "a") == 0 && pf != nullptr) {
                std::fprintf(pf, "shard=%d layer=%d b=%d rows=%d dq_ms=%.2f gm_ms=%.2f\n",
                             active_shard_, layer, b_count, packed,
                             std::chrono::duration<double, std::milli>(t_dq1 - t_dq0).count(),
                             std::chrono::duration<double, std::milli>(t_gm1 - t_dq1).count());
                std::fclose(pf);
            }
            if ((n % 500) == 0) {
                AILA_LOG_INFO("[MoeProf] chunks=%lld dequant=%.1fs gemm=%.1fs dq_share=%.1f%%",
                              n, double(acc_dq_us.load()) / 1e6, double(acc_gm_us.load()) / 1e6,
                              100.0 * double(acc_dq_us.load()) /
                                  double(acc_dq_us.load() + acc_gm_us.load() + 1));
            }
        }
        if (aila::env::read_flag("AILA_Q4E_LS_STAGE_SYNC", false)) { last.wait_and_throw(); moe_mark("moe_kern_sync_ok", layer); }
        xmx_bank_ ^= 1;
    }
    if (staging_consumer_out != nullptr) *staging_consumer_out = last_dequant;
    actStart += total_rows;
    return last;
}

void Qwen4ExpBnb4Backend::RunPendingAdaptiveSwap(Context& ctx) {
    if (!pending_adaptive_swap_) return;
    pending_adaptive_swap_ = false;
    const int max_swaps = pending_adaptive_max_swaps_;
    pending_adaptive_max_swaps_ = 0;
    static const int s_max_per_layer = std::max(1, aila::env::read_int_raw("AILA_Q4E_MAX_SWAPS_PER_LAYER", 2));
    auto swap_plans = expert_cache().PlanSwaps(s_max_per_layer, max_swaps);
    if (!swap_plans.empty()) {
        sycl::queue& dma_q = copy_q_ ? staging_copy_queue() : ctx.queue();
        if (copy_q_) {
            expert_cache().BeginSwapsAsync(host_arena_, dma_q, swap_plans, direct_arena_stage_);
        } else {
            expert_cache().ExecuteSwapsAsync(host_arena_, dma_q, swap_plans, direct_arena_stage_);
        }
    }
    static const bool s_adaptive_swap_decay =
        aila::env::read_flag("AILA_Q4E_ADAPTIVE_SWAP_DECAY", true);
    static const int s_adaptive_swap_freq = aila::env::read_int_raw("AILA_Q4E_ADAPTIVE_SWAP_FREQ", 8);
    if (s_adaptive_swap_decay) {
        expert_cache().Decay(s_adaptive_swap_freq <= 8 ? 0.92f : 0.85f);
    }
}
