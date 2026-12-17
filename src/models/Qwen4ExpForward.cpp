#include "../core/TpGroup.hpp"
#include "Qwen4ExpBnb4Backend.hpp"
#include "Qwen4ExpBackendInternal.hpp"
#include "../core/AurexBridge.hpp"
#include "../ops/CpuTilePool.hpp"
#include "../memory/SessionMemory.hpp"
#include "../ops/QsaIndexerOps.hpp"
#include "../ops/DFlash2Ops.hpp"
#include "../ops/Qwen4ExpAttentionPair.hpp"
#include "models/Qwen4ExpHotsetPolicy.hpp"
#include "models/Qwen4ExpMoeCopyQueue.hpp"
#include "../utils/EnvUtils.hpp"
#include "../utils/DxgiMemory.hpp"
#include "../profile/Profiling.hpp"
#include <sycl/sycl.hpp>
#include <algorithm>
#include <array>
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
#include <io.h>
#endif

namespace fs = std::filesystem;
using bf16 = sycl::ext::oneapi::bfloat16;

using namespace aila::q4e_detail;

namespace {

#ifdef _WIN32
// The threaded pipeline can take the peer down with a hard access violation,
// which leaves no C++ exception and therefore no log line. This handler runs
// before SEH unwinding and records the faulting module+offset so the crash can
// be attributed to our code or to the driver.
static LONG WINAPI ls_peer_veh(EXCEPTION_POINTERS* ep) {
    static const bool on = aila::env::read_int_raw("AILA_Q4E_LS_PEER_VEH", 1) != 0;
    if (!on) return EXCEPTION_CONTINUE_SEARCH;
    if (ep == nullptr || ep->ExceptionRecord == nullptr) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if (ep->ExceptionRecord->ExceptionCode == 0xE06D7363u) {  // MSVC C++ throw
        return EXCEPTION_CONTINUE_SEARCH;
    }
    void* addr = ep->ExceptionRecord->ExceptionAddress;
    HMODULE mod = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                           GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       reinterpret_cast<LPCWSTR>(addr), &mod);
    char name[MAX_PATH] = {};
    if (mod != nullptr) GetModuleFileNameA(mod, name, MAX_PATH);
    const unsigned long long off = mod != nullptr
        ? static_cast<unsigned long long>(static_cast<char*>(addr) -
                                          reinterpret_cast<char*>(mod))
        : 0ull;
    void* bad = ep->ExceptionRecord->NumberParameters > 1
        ? reinterpret_cast<void*>(ep->ExceptionRecord->ExceptionInformation[1])
        : nullptr;
    FILE* f = nullptr;
    if (fopen_s(&f, "C:\\Aila\\tmp\\ls_crash.txt", "a") == 0 && f != nullptr) {
        std::fprintf(f, "EX code=%08lx thread=%lu at=%p module=%s+0x%llx bad=%p\n",
                     ep->ExceptionRecord->ExceptionCode, GetCurrentThreadId(), addr, name, off, bad);
        std::fflush(f);
        if (int fd = _fileno(f); fd >= 0) _commit(fd);
        std::fclose(f);
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

static void ls_peer_veh_install() {
    static bool installed = false;
    if (installed) return;
    installed = true;
    AddVectoredExceptionHandler(1, ls_peer_veh);
}
#endif

// Intra-layer segment timer. Each call drains the shard queue and writes the
// segment length (delta since the previous call for this layer) to a side file,
// so the numbers are honest wall time rather than queue backlog estimates.
void ls_seg_wait(Context& c, int L, const char* tag,
                 const std::chrono::steady_clock::time_point& t0) {
    static const bool on = aila::env::read_flag("AILA_Q4E_LS_SEG_TIME", false);
    if (!on) return;
    static thread_local double last_ms = 0.0;
    static thread_local int last_L = -1;
    if (last_L != L) { last_ms = 0.0; last_L = L; }
    c.synchronize();
    const double total_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    FILE* f = nullptr;
    if (fopen_s(&f, "C:\\Aila\\tmp\\ls_seg.txt", "a") == 0 && f != nullptr) {
        std::fprintf(f, "L=%d %s=%.1f total=%.1f\n", L, tag, total_ms - last_ms, total_ms);
        std::fflush(f);
        std::fclose(f);
    }
    last_ms = total_ms;
}

// Last stage marker seen on this thread. The peer worker runs its own pass, so a
// thread_local copy pinpoints the stage (and layer) that actually faulted instead
// of the last mark any thread happened to write.
inline thread_local char ls_last_mark[64] = "none";

void ls_mark_file(const char* tag, int L) {    static const bool on = aila::env::read_flag("AILA_Q4E_LS_STAGE_SYNC", false);
    std::snprintf(ls_last_mark, sizeof(ls_last_mark), "%s L=%d", tag, L);
    if (!on) return;
    FILE* f = nullptr;
    if (fopen_s(&f, "C:\\Aila\\tmp\\lsmark.txt", "a") == 0 && f != nullptr) {
        std::fprintf(f, "%s L=%d\n", tag, L);
        std::fflush(f);
        // A hard GPU freeze never returns to user space, so the OS page cache
        // would swallow the last marks. Force them to disk before closing.
        if (int fd = _fileno(f); fd >= 0) _commit(fd);
        std::fclose(f);
    }
}

void ls_mark_fmt(int L, const char* tag, const void* a, const void* b, int v) {
    static const bool on = aila::env::read_flag("AILA_Q4E_LS_STAGE_SYNC", false);
    if (!on) return;
    FILE* f = nullptr;
    if (fopen_s(&f, "C:\\Aila\\tmp\\lsmark.txt", "a") == 0 && f != nullptr) {
        std::fprintf(f, "%s L=%d a=%p b=%p v=%d\n", tag, L, a, b, v);
        std::fflush(f);
        if (int fd = _fileno(f); fd >= 0) _commit(fd);
        std::fclose(f);
    }
}

// Per-layer verbose tracing of the layer-split path. Off by default: it floods the
// log at INFO level for every layer of every chunk and costs measurably at 512K.
bool ls_verbose() {
    static const bool on = aila::env::read_flag("AILA_Q4E_LS_VERBOSE", false);
    return on;
}

void ls_sync_pt(Context& c, const char* tag, int L) {
    static const bool on = aila::env::read_flag("AILA_Q4E_LS_STAGE_SYNC", false);
    if (!on) return;
    ls_mark_file((std::string(tag) + "_begin").c_str(), L);
    c.synchronize();
    ls_mark_file((std::string(tag) + "_ok").c_str(), L);
}

void apply_silu_div4(Context& ctx, Tensor& buf, size_t count) {
    if ((count % 8) == 0) {
        using vec8 = sycl::vec<bf16, 8>;
        vec8* ptr8 = reinterpret_cast<vec8*>(buf.data());
        size_t count8 = count / 8;
        ctx.queue().submit([&](sycl::handler& cgh) {
            cgh.parallel_for(sycl::range<1>(count8), [=](sycl::id<1> idx) {
                vec8 v_in = ptr8[idx];
                vec8 v_out;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float v = static_cast<float>(v_in[k]) * 0.25f;
                    float s = 1.0f / (1.0f + sycl::native::exp(-v));
                    v_out[k] = bf16(v * s);
                }
                ptr8[idx] = v_out;
            });
        });
        return;
    }
    bf16* ptr = static_cast<bf16*>(buf.data());
    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(count), [=](sycl::id<1> idx) {
            float v = static_cast<float>(ptr[idx]) * 0.25f;
            float s = 1.0f / (1.0f + sycl::native::exp(-v));
            ptr[idx] = bf16(v * s);
        });
    });
}

void apply_sigmoid(Context& ctx, Tensor& buf, size_t count) {
    if ((count % 8) == 0) {
        using vec8 = sycl::vec<bf16, 8>;
        vec8* ptr8 = reinterpret_cast<vec8*>(buf.data());
        size_t count8 = count / 8;
        ctx.queue().submit([&](sycl::handler& cgh) {
            cgh.parallel_for(sycl::range<1>(count8), [=](sycl::id<1> idx) {
                vec8 v_in = ptr8[idx];
                vec8 v_out;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float v = static_cast<float>(v_in[k]);
                    float s = 1.0f / (1.0f + sycl::native::exp(-v));
                    v_out[k] = bf16(s);
                }
                ptr8[idx] = v_out;
            });
        });
        return;
    }
    bf16* ptr = static_cast<bf16*>(buf.data());
    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(count), [=](sycl::id<1> idx) {
            float v = static_cast<float>(ptr[idx]);
            float s = 1.0f / (1.0f + sycl::native::exp(-v));
            ptr[idx] = bf16(s);
        });
    });
}

void apply_two_sigmoid_div4(Context& ctx, Tensor& in_buf, Tensor& out_f32, size_t count) {
    const bf16* in_ptr = static_cast<const bf16*>(in_buf.data());
    float* out_ptr = static_cast<float*>(out_f32.data());
    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(count), [=](sycl::id<1> idx) {
            float v = static_cast<float>(in_ptr[idx]) * 0.25f;
            float s = 1.0f / (1.0f + sycl::native::exp(-v));
            out_ptr[idx] = 2.0f * s;
        });
    });
}

void add_shared_expert_to_y(Context& ctx, Tensor& y, Tensor& shared_out, Tensor& shared_gate, int rows, int hidden_size) {
    bf16* y_ptr = static_cast<bf16*>(y.data());
    const bf16* s_ptr = static_cast<const bf16*>(shared_out.data());
    const bf16* g_ptr = static_cast<const bf16*>(shared_gate.data());

    if ((hidden_size % 8) == 0) {
        using vec8 = sycl::vec<bf16, 8>;
        const int dim8 = hidden_size / 8;
        constexpr int wg = 64;
        const size_t num_wgs_per_row = (dim8 + wg - 1) / wg;

        if (rows == 1) {
            ctx.queue().submit([&](sycl::handler& cgh) {
                cgh.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(num_wgs_per_row * wg), sycl::range<1>(wg)),
                    [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                        const size_t d8 = item.get_global_id(0);
                        if (d8 < static_cast<size_t>(dim8)) {
                            const float g_val = static_cast<float>(g_ptr[0]);
                            const float gate_act = 1.0f / (1.0f + sycl::native::exp(-g_val));
                            const size_t elem_offset = d8 * 8;
                            const vec8 s_vec = *reinterpret_cast<const vec8*>(s_ptr + elem_offset);
                            vec8 y_vec = *reinterpret_cast<const vec8*>(y_ptr + elem_offset);
#pragma unroll
                            for (int v = 0; v < 8; ++v) {
                                float s_val = static_cast<float>(s_vec[v]);
                                float y_val = static_cast<float>(y_vec[v]);
                                y_vec[v] = bf16(y_val + gate_act * s_val);
                            }
                            *reinterpret_cast<vec8*>(y_ptr + elem_offset) = y_vec;
                        }
                    });
            });
            return;
        }

        ctx.queue().submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(rows), num_wgs_per_row * wg),
                                  sycl::range<2>(1, wg)),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                    const size_t r = item.get_group(0);
                    const size_t d8 = item.get_global_id(1);
                    if (d8 < static_cast<size_t>(dim8)) {
                        const float g_val = static_cast<float>(g_ptr[r]);
                        const float gate_act = 1.0f / (1.0f + sycl::native::exp(-g_val));
                        const size_t elem_offset = r * hidden_size + d8 * 8;
                        const vec8 s_vec = *reinterpret_cast<const vec8*>(s_ptr + elem_offset);
                        vec8 y_vec = *reinterpret_cast<const vec8*>(y_ptr + elem_offset);
#pragma unroll
                        for (int v = 0; v < 8; ++v) {
                            float s_val = static_cast<float>(s_vec[v]);
                            float y_val = static_cast<float>(y_vec[v]);
                            y_vec[v] = bf16(y_val + gate_act * s_val);
                        }
                        *reinterpret_cast<vec8*>(y_ptr + elem_offset) = y_vec;
                    }
                });
        });
        return;
    }

    const size_t total = static_cast<size_t>(rows) * hidden_size;
    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
            size_t r = idx[0] / hidden_size;
            float g_val = static_cast<float>(g_ptr[r]);
            float gate_act = 1.0f / (1.0f + sycl::native::exp(-g_val));
            float s_val = static_cast<float>(s_ptr[idx[0]]);
            float y_val = static_cast<float>(y_ptr[idx[0]]);
            y_ptr[idx[0]] = bf16(y_val + gate_act * s_val);
        });
    });
}

void dump_hidden_row(Context& ctx, const std::string& path, const Tensor& hidden4, int row_idx, int hidden_dim = 10240) {
    std::vector<bf16> host_buf(hidden_dim);
    const bf16* src = static_cast<const bf16*>(hidden4.data()) + static_cast<size_t>(row_idx) * hidden_dim;
    ctx.memcpy_d2h(host_buf.data(), src, hidden_dim * sizeof(bf16));
    std::ofstream os(path, std::ios::binary);
    if (os) {
        os.write(reinterpret_cast<const char*>(host_buf.data()), hidden_dim * sizeof(bf16));
    }
}

} // namespace

// ============================================================================
// Forward Implementation
// ============================================================================

void Qwen4ExpBnb4Backend::EmbedTokens(
    Context& ctx, const int* tokenIdsDevice, int count,
    const int* tokenIdsHost, const Session* session, int start_pos) {
    const bool has_overrides =
        session != nullptr &&
        !session->embeddingOverridePositions_.empty() &&
        session->embeddingOverrideHiddenSize_ == hidden_size_;
    const size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(bf16);

    if (!embed_host_.valid()) {
        if (tokenIdsHost) {
            // The resident lookup kernel still reads packed device ids, so a
            // host-id caller gets its ids uploaded asynchronously instead of
            // synchronously; waiting on the previous upload keeps this pinned
            // block safe to rewrite without draining the compute queue.
            if (embed_h2d_event_ != sycl::event{}) embed_h2d_event_.wait_and_throw();
            std::copy_n(tokenIdsHost, count, embed_host_ids_);
            embed_h2d_event_ = ctx.memcpy_h2d_async(
                const_cast<int*>(tokenIdsDevice), embed_host_ids_,
                static_cast<size_t>(count) * sizeof(int));
        }
        ops::embedding_lookup(ctx, *embed_weight_, tokenIdsDevice, count, buf().x, hidden_size_);
        if (has_overrides) {
            bf16* hidden_ptr = static_cast<bf16*>(buf().x.data());
            const auto& positions = session->embeddingOverridePositions_;
            const auto& values = session->embeddingOverrideValues_;
            size_t i = 0;
            while (i < positions.size()) {
                const int pos = positions[i];
                if (pos < start_pos || pos >= start_pos + count) {
                    ++i;
                    continue;
                }
                size_t run_end = i + 1;
                while (run_end < positions.size() &&
                       positions[run_end] == positions[run_end - 1] + 1 &&
                       positions[run_end] < start_pos + count) {
                    ++run_end;
                }
                const int local_row = pos - start_pos;
                const size_t run_rows = run_end - i;
                const bf16* src = values.data() + i * static_cast<size_t>(hidden_size_);
                bf16* dst = hidden_ptr + static_cast<size_t>(local_row) * static_cast<size_t>(hidden_size_);
                ctx.memcpy_h2d(dst, src, run_rows * row_bytes);
                i = run_end;
            }
        }
        return;
    }
    if (tokenIdsHost) {
        // Host ids reach the gather directly. The previous forward's row upload
        // may still be reading the pinned rows, and waiting on that copy is a
        // fraction of the queue drain a blocking readback would cost.
        if (embed_h2d_event_ != sycl::event{}) embed_h2d_event_.wait_and_throw();
        std::copy_n(tokenIdsHost, count, embed_host_ids_);
    } else {
        // The blocking readback also drains the previous h2d, so the pinned
        // rows can be reused.
        ctx.memcpy_d2h(
            embed_host_ids_, tokenIdsDevice,
            static_cast<size_t>(count) * sizeof(int));
    }
    const int64_t rows = embed_host_.shape[0];
    for (int t = 0; t < count; ++t) {
        const int id = embed_host_ids_[t];
        if (id < 0 || id >= rows) {
            throw std::runtime_error("Qwen4ExpBnb4Backend: token id " + std::to_string(id) + " outside the embedding table");
        }
        std::memcpy(embed_host_rows_ + static_cast<size_t>(t) * row_bytes,
                    embed_host_.ptr + static_cast<size_t>(id) * row_bytes, row_bytes);
    }
    if (has_overrides) {
        const auto& positions = session->embeddingOverridePositions_;
        const auto& values = session->embeddingOverrideValues_;
        for (size_t i = 0; i < positions.size(); ++i) {
            const int pos = positions[i];
            if (pos < start_pos || pos >= start_pos + count) continue;
            const int local_row = pos - start_pos;
            const bf16* src = values.data() + i * static_cast<size_t>(hidden_size_);
            std::memcpy(embed_host_rows_ + static_cast<size_t>(local_row) * row_bytes,
                        src, row_bytes);
        }
    }
    embed_h2d_event_ = ctx.memcpy_h2d_async(buf().x.data(), embed_host_rows_,
                                            static_cast<size_t>(count) * row_bytes);
}

sycl::event Qwen4ExpBnb4Backend::ForwardLmHead(
    Context& ctx, Tensor& input, Tensor& output, int rows) {
    if (lmHeadNf4Enabled_) {
        const auto w_v = aurex::TensorView::make_2d(
            lm_head_nf4_weight_.data(), cfg_.vocab_size, hidden_size_ / 2, aurex::DType::U8);
        const auto s_v = aurex::TensorView::make_2d(
            lm_head_nf4_absmax_.data(), cfg_.vocab_size, hidden_size_ / 64,
            lm_head_nf4_absmax_.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
        const auto x_v = (rows == 1)
            ? aurex::TensorView::make_1d(input.data(), hidden_size_, aurex::DType::BF16)
            : aurex::TensorView::make_2d(input.data(), rows, hidden_size_, aurex::DType::BF16);
        const auto y_v = (rows == 1)
            ? aurex::TensorView::make_1d(output.data(), cfg_.vocab_size, aurex::DType::BF16)
            : aurex::TensorView::make_2d(output.data(), rows, cfg_.vocab_size, aurex::DType::BF16);
        if (rows <= 4) {
            aurex::gemv_nf4_bf16(ctx.aurex(), w_v, s_v, x_v, y_v, 64, nullptr);
        } else if (rows <= 16) {
            for (int off = 0; off < rows; off += 4) {
                const int chunk = std::min(4, rows - off);
                const auto xc = (chunk == 1)
                    ? aurex::TensorView::make_1d(input.data_as<bf16>() + static_cast<size_t>(off) * hidden_size_, hidden_size_, aurex::DType::BF16)
                    : aurex::TensorView::make_2d(input.data_as<bf16>() + static_cast<size_t>(off) * hidden_size_, chunk, hidden_size_, aurex::DType::BF16);
                const auto yc = (chunk == 1)
                    ? aurex::TensorView::make_1d(output.data_as<bf16>() + static_cast<size_t>(off) * cfg_.vocab_size, cfg_.vocab_size, aurex::DType::BF16)
                    : aurex::TensorView::make_2d(output.data_as<bf16>() + static_cast<size_t>(off) * cfg_.vocab_size, chunk, cfg_.vocab_size, aurex::DType::BF16);
                aurex::gemv_nf4_bf16(ctx.aurex(), w_v, s_v, xc, yc, 64, nullptr);
            }
        } else {
            aurex::gemm_nf4_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, 64, nullptr);
        }
        ++lmHeadQ8ForwardCount_;
        lmHeadQ8RowCount_ += static_cast<uint64_t>(rows);
        return sycl::event{};
    }
    if (lmHeadQ8Enabled_) {
        const auto w_v = aurex::TensorView::make_2d(
            lm_head_q8_weight_.data(), cfg_.vocab_size, hidden_size_, aurex::DType::I8);
        const auto s_v = aurex::TensorView::make_2d(
            lm_head_q8_scale_.data(), cfg_.vocab_size, hidden_size_ / 64,
            lm_head_q8_scale_.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
        const auto x_v = aurex::TensorView::make_2d(
            input.data(), rows, hidden_size_, aurex::DType::BF16);
        const auto y_v = aurex::TensorView::make_2d(
            output.data(), rows, cfg_.vocab_size, aurex::DType::BF16);
        if (rows <= 4) {
            aurex::gemv_w8a16_bf16(ctx.aurex(), w_v, s_v, x_v, y_v, 64);
        } else if (rows <= 16) {
            for (int off = 0; off < rows; off += 4) {
                const int chunk = std::min(4, rows - off);
                const auto xc = aurex::TensorView::make_2d(
                    input.data_as<bf16>() + static_cast<size_t>(off) * hidden_size_,
                    chunk, hidden_size_, aurex::DType::BF16);
                const auto yc = aurex::TensorView::make_2d(
                    output.data_as<bf16>() + static_cast<size_t>(off) * cfg_.vocab_size,
                    chunk, cfg_.vocab_size, aurex::DType::BF16);
                aurex::gemv_w8a16_bf16(ctx.aurex(), w_v, s_v, xc, yc, 64);
            }
        } else {
            aurex::gemm_w8a16_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, 64);
        }
        ++lmHeadQ8ForwardCount_;
        lmHeadQ8RowCount_ += static_cast<uint64_t>(rows);
        if (lmHeadQ8ForwardCount_ == 1)
            AILA_LOG_DEBUG("[Q4E LM Head Q8] actual_enabled=1 backend=aurex_w8a16 rows=%d hidden=%d vocab=%d weight_block=64",
                rows, hidden_size_, cfg_.vocab_size);
        return sycl::event{};
    }
    if (verify_rows_alignment_ && rows > 1) {
        // Verify-path alignment: one head GEMV per row so the window matches
        // sequential B1 logits exactly.
        for (int r = 0; r < rows; ++r) {
            auto x_row = Tensor::view(ctx, input.data_as<bf16>() + size_t(r) * hidden_size_,
                                      {1, hidden_size_});
            auto y_row = Tensor::view(ctx, output.data_as<bf16>() + size_t(r) * cfg_.vocab_size,
                                      {1, cfg_.vocab_size});
            lm_head_.forward(ctx, x_row, y_row, 1);
        }
        return sycl::event{};
    }
    lm_head_.forward(ctx, input, output, rows);
    return sycl::event{};
}

void Qwen4ExpBnb4Backend::DenseLinear(
    Context& ctx, Linear& linear, Tensor* raw_weight,
    Tensor& input, Tensor& output, int count, int out_features, int in_features) {
    static const bool s_native_gemv = aila::env::read_flag("AILA_Q4E_DENSE_GEMV", true);
    if ((count == 1 || ((verify_decode_kernels_ || verify_rows_alignment_) && count >= 2 && count <= 4)) &&
        s_native_gemv && raw_weight && !component_profile_active_for_test_) {
        ops::bf16_gemv_bf16(ctx, *raw_weight, input.data_as<bf16>(), output.data_as<bf16>(),
                            out_features, in_features, count);
        return;
    }
    const int component = component_profile_active_for_test_ && count == 2 && in_features == hidden_size_
        ? (out_features == cfg_.num_experts ? 3 : out_features == 1 ? 4 : -1) : -1;
    if (component >= 0) ctx.synchronize();
    const auto begin = component >= 0 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    linear.forward(ctx, input, output, count);
    if (component >= 0) {
        ctx.synchronize();
        component_profile_ms_for_test_[component] += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
    }
}

Qwen4ExpBnb4Backend::DecodePendingMlpResidual::~DecodePendingMlpResidual() noexcept {
    // On a host exception, enqueue the residual while its buffers still exist.
    // A failed device queue cannot promise materialization, just as on the old path.
    try { Materialize(); } catch (...) {}
}

void Qwen4ExpBnb4Backend::DecodePendingMlpResidual::Defer() {
    if (pending) throw std::logic_error("MLP residual already pending");
    pending = true;
    ++deferred;
}

void Qwen4ExpBnb4Backend::DecodePendingMlpResidual::Materialize() {
    if (!pending) return;
    ops::hc_inject_add(ctx, hidden, y, inject, rows, hiddenSize, 4);
    pending = false;
    ++materialized;
}

void Qwen4ExpBnb4Backend::DecodePendingMlpResidual::ConsumeNorm(
    const float* normWeight, float eps, bf16* normalized) {
    if (!pending) throw std::logic_error("No pending MLP residual to normalize");
    if (!ops::try_hc_decode_inject_add_and_grouped_rms_norm(ctx, hidden, y, inject,
        normWeight, eps, normalized, hiddenSize, true, rows)) {
        // Clear residual ownership after its submit, before the norm submit can
        // throw. The non-vec path keeps both original kernels unchanged.
        Materialize();
        ops::grouped_rms_norm(ctx, hidden, normWeight, eps, normalized, rows, 4, hiddenSize, true);
        return;
    }
    // Clear immediately after norm submission, before subsequent HC submissions
    // can throw. Unwinding must never inject a successfully consumed residual twice.
    pending = false;
    ++consumedNorm;
}

void Qwen4ExpBnb4Backend::DecodePendingMlpResidual::MarkConsumed() {
    if (!pending) throw std::logic_error("No pending MLP residual to mark consumed");
    // Same discipline as ConsumeNorm: clear immediately after the fused
    // submission that consumed the residual (the relocated in-place update is
    // part of that submission's dependency chain, not of this host call).
    pending = false;
    ++consumedNorm;
}

std::optional<sycl::event> Qwen4ExpBnb4Backend::RunHyperConnectionCombined(
    Context& ctx, Qwen4ExpHyperConnectionLayer& hc, int count, bool with_inject,
    const bf16* pending_y, const float* pending_inj, DecodePendingMlpResidual* pending_mlp) {
    const int hc_dim = 4 * hidden_size_;
    const int lowrank = cfg_.hc_lowrank;
    static const bool s_fused_hc = aila::env::read_flag("AILA_Q4E_HC_FUSED", true);

    static const bool s_small_rows_hc = aila::env::read_flag("AILA_Q4E_SMALL_ROWS_HC", false);
    static const int s_hc_down_wg = [] {
        const int value = aila::env::read_int_raw("AILA_Q4E_HC_DECODE_DOWN_WG", 256);
        return value == 64 || value == 128 ? value : 256;
    }();
    static const bool s_hc_up_streams = aila::env::read_flag("AILA_Q4E_HC_DECODE_UP_STREAMS", false);
    const int hc_down_wg = decodeHcReferenceForTest_ ? 256 : s_hc_down_wg;
    const bool hc_up_streams = !decodeHcReferenceForTest_ && s_hc_up_streams;
    const bool hc_weights_ready = hc.w8a16
        ? (hc.mix_down_q8_w.valid() && hc.mix_down_q8_s.valid() &&
           hc.mix_up_q8_w.valid() && hc.mix_up_q8_s.valid())
        : (hc.mix_down_w != nullptr && hc.mix_up_w != nullptr);
    const bool decode_hc_shape_ok =
        (count == 1 || ((s_small_rows_hc || verify_rows_alignment_ || verify_decode_kernels_) && count >= 2 && count <= 4)) &&
        s_fused_hc && hc_weights_ready && (!with_inject || hc.inject_w);

    const bool hc_esimd_dims_ok =
        (hidden_size_ == 2560 && lowrank == 320) ||
        (hidden_size_ == 2048 && lowrank == 256);
    if (!decodeHcReferenceForTest_ && decode_hc_shape_ok &&
        hc_esimd_dims_ok && hc_down_wg == 256 && !hc_up_streams) {
        if (pending_mlp && pending_mlp->pending) {
            aurex::hc_inject_add_grouped_rms_norm_bf16(
                ctx.aurex(), pending_mlp->hidden, pending_mlp->y, pending_mlp->inject,
                hc.hc_norm_weight->data_as<float>(), buf().hc_N.data_as<bf16>(),
                cfg_.rms_norm_eps, count, 4, hidden_size_, true);
            pending_mlp->MarkConsumed();
        } else if (pending_y && pending_inj) {
            aurex::hc_inject_add_grouped_rms_norm_bf16(
                ctx.aurex(), static_cast<bf16*>(buf().hidden4.data()), pending_y, pending_inj,
                hc.hc_norm_weight->data_as<float>(), buf().hc_N.data_as<bf16>(),
                cfg_.rms_norm_eps, count, 4, hidden_size_, true);
        } else {
            aurex::hc_inject_add_grouped_rms_norm_bf16(
                ctx.aurex(), static_cast<bf16*>(buf().hidden4.data()), nullptr, nullptr,
                hc.hc_norm_weight->data_as<float>(), buf().hc_N.data_as<bf16>(),
                cfg_.rms_norm_eps, count, 4, hidden_size_, true);
        }
        if (hc.w8a16) {
            const aurex::DType sd_dt = (hc.mix_down_q8_s.dtype() == aila::DType::bf16)
                ? aurex::DType::BF16 : aurex::DType::F32;
            const aurex::DType su_dt = (hc.mix_up_q8_s.dtype() == aila::DType::bf16)
                ? aurex::DType::BF16 : aurex::DType::F32;
            aurex::hc_decode_down_inject_w8a16_bf16(
                ctx.aurex(), static_cast<const bf16*>(buf().hc_N.data()),
                hc.mix_down_q8_w.data_as<int8_t>(), hc.mix_down_q8_s.data(), sd_dt,
                with_inject ? hc.inject_w->data_as<bf16>() : nullptr,
                static_cast<bf16*>(buf().hc_mix_down.data()),
                with_inject ? static_cast<float*>(buf().hc_inject_f32.data()) : nullptr,
                lowrank, hidden_size_, 4, count);
            auto hc_up_ev = aurex::hc_decode_up_mix_w8a16_bf16(
                ctx.aurex(), static_cast<const bf16*>(buf().hc_mix_down.data()),
                hc.mix_up_q8_w.data_as<int8_t>(), hc.mix_up_q8_s.data(), su_dt,
                static_cast<const bf16*>(buf().hc_N.data()),
                static_cast<bf16*>(buf().x.data()),
                lowrank, hidden_size_, 4, count);
            if (count == 1) return hc_up_ev;
            return std::nullopt;
        }
        aurex::hc_decode_down_inject_bf16(
            ctx.aurex(), static_cast<const bf16*>(buf().hc_N.data()),
            hc.mix_down_w->data_as<bf16>(),
            with_inject ? hc.inject_w->data_as<bf16>() : nullptr,
            static_cast<bf16*>(buf().hc_mix_down.data()),
            with_inject ? static_cast<float*>(buf().hc_inject_f32.data()) : nullptr,
            lowrank, hidden_size_, 4, count);
        auto hc_up_ev = aurex::hc_decode_up_mix_bf16(
            ctx.aurex(), static_cast<const bf16*>(buf().hc_mix_down.data()),
            hc.mix_up_w->data_as<bf16>(),
            static_cast<const bf16*>(buf().hc_N.data()),
            static_cast<bf16*>(buf().x.data()),
            lowrank, hidden_size_, 4, count);
        if (count == 1) return hc_up_ev;
        return std::nullopt;
    }

    if (pending_mlp && pending_mlp->pending) {
        pending_mlp->ConsumeNorm(hc.hc_norm_weight->data_as<float>(), cfg_.rms_norm_eps,
            buf().hc_N.data_as<bf16>());
    } else if (pending_y && pending_inj) {
        // The vec8 decode form is the same inject-add plus grouped RMSNorm in
        // one submission, and it keeps the updated row in private storage
        // instead of re-reading H for the output pass. A rejected shape falls
        // back to the reference op below, unchanged.
        const bool vec_done = (count >= 1 && count <= 4) &&
            ops::try_hc_decode_inject_add_and_grouped_rms_norm(
                ctx, static_cast<bf16*>(buf().hidden4.data()),
                pending_y, pending_inj,
                static_cast<const float*>(hc.hc_norm_weight->data()),
                cfg_.rms_norm_eps, static_cast<bf16*>(buf().hc_N.data()),
                hidden_size_, true, count);
        if (!vec_done) {
            ops::hc_inject_add_and_grouped_rms_norm(
                ctx, static_cast<bf16*>(buf().hidden4.data()),
                pending_y, pending_inj,
                static_cast<const float*>(hc.hc_norm_weight->data()),
                cfg_.rms_norm_eps, static_cast<bf16*>(buf().hc_N.data()),
                count, 4, hidden_size_, true);
        }
    } else {
        ops::grouped_rms_norm(
            ctx, static_cast<const bf16*>(buf().hidden4.data()),
            static_cast<const float*>(hc.hc_norm_weight->data()),
            cfg_.rms_norm_eps, static_cast<bf16*>(buf().hc_N.data()),
            count, 4, hidden_size_, true);
    }

    if ((s_small_rows_hc || verify_rows_alignment_ || verify_decode_kernels_) && s_fused_hc &&
        count >= 2 && count <= 4 &&
        hc.mix_down_w && hc.mix_up_w && (!with_inject || hc.inject_w)) {
        ops::hc_decode_down_inject_rows(ctx, buf().hc_N.data_as<bf16>(),
            hc.mix_down_w->data_as<bf16>(), with_inject ? hc.inject_w->data_as<bf16>() : nullptr,
            buf().hc_mix_down.data_as<bf16>(), buf().hc_inject_f32.data_as<float>(),
            lowrank, hidden_size_, 4, count, hc_down_wg);
        ops::hc_decode_up_mix_rows(ctx, buf().hc_mix_down.data_as<bf16>(), hc.mix_up_w->data_as<bf16>(),
            buf().hc_N.data_as<bf16>(), buf().x.data_as<bf16>(), lowrank, hidden_size_, 4, count, hc_up_streams);
        return std::nullopt;
    }
    if (count == 1 && s_fused_hc && hc.mix_down_w && hc.mix_up_w && (!with_inject || hc.inject_w)) {
        ops::hc_decode_down_inject(ctx, static_cast<const bf16*>(buf().hc_N.data()),
                                   hc.mix_down_w->data_as<bf16>(),
                                   with_inject ? hc.inject_w->data_as<bf16>() : nullptr,
                                   static_cast<bf16*>(buf().hc_mix_down.data()),
                                   static_cast<float*>(buf().hc_inject_f32.data()),
                                   lowrank, hidden_size_, 4, hc_down_wg);
        // The up-mix is the last submission and writes buf().x (the activation
        // the decode CPU complement copies out); hand its event back so the
        // copy queue can depend on the kernel directly instead of a barrier.
        auto hc_up_event =
            ops::hc_decode_up_mix(ctx, static_cast<const bf16*>(buf().hc_mix_down.data()),
                                     hc.mix_up_w->data_as<bf16>(),
                                     static_cast<const bf16*>(buf().hc_N.data()),
                                     static_cast<bf16*>(buf().x.data()),
                                     lowrank, hidden_size_, 4, hc_up_streams);
        return hc_up_event;
    }

    if (hc.w8a16) {
        const auto n_v = aurex::TensorView::make_2d(buf().hc_N.data(), count, hc_dim, aurex::DType::BF16);
        const auto md_v = aurex::TensorView::make_2d(buf().hc_mix_down.data(), count, lowrank, aurex::DType::BF16);
        const auto mu_v = aurex::TensorView::make_2d(buf().hc_mix_up.data(), count, hc_dim, aurex::DType::BF16);
        const auto wd_v = aurex::TensorView::make_2d(hc.mix_down_q8_w.data(), lowrank, hc_dim, aurex::DType::I8);
        const auto sd_v = aurex::TensorView::make_2d(
            hc.mix_down_q8_s.data(), lowrank, hc_dim / 64,
            hc.mix_down_q8_s.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
        const auto wu_v = aurex::TensorView::make_2d(hc.mix_up_q8_w.data(), hc_dim, lowrank, aurex::DType::I8);
        const auto su_v = aurex::TensorView::make_2d(
            hc.mix_up_q8_s.data(), hc_dim, lowrank / 64,
            hc.mix_up_q8_s.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
        if (count <= 4) {
            aurex::gemv_w8a16_bf16(ctx.aurex(), wd_v, sd_v, n_v, md_v, 64);
        } else {
            aurex::gemm_w8a16_bf16(ctx.aurex(), n_v, wd_v, sd_v, md_v, 64);
        }
        apply_silu_div4(ctx, buf().hc_mix_down, static_cast<size_t>(count) * lowrank);
        if (count <= 4) {
            aurex::gemv_w8a16_bf16(ctx.aurex(), wu_v, su_v, md_v, mu_v, 64);
        } else {
            aurex::gemm_w8a16_bf16(ctx.aurex(), md_v, wu_v, su_v, mu_v, 64);
        }
    } else {
        DenseLinear(ctx, hc.input_mix_weight_down, hc.mix_down_w, buf().hc_N, buf().hc_mix_down,
                    count, lowrank, hc_dim);
        apply_silu_div4(ctx, buf().hc_mix_down, static_cast<size_t>(count) * lowrank);

        DenseLinear(ctx, hc.input_mix_weight_up, hc.mix_up_w, buf().hc_mix_down, buf().hc_mix_up,
                    count, hc_dim, lowrank);
    }
    static const bool s_hc_fused_sigmoid =
        aila::env::read_flag("AILA_Q4E_HC_FUSED_SIGMOID", true);
    if (!s_hc_fused_sigmoid) {
        apply_sigmoid(ctx, buf().hc_mix_up, static_cast<size_t>(count) * hc_dim);
    }

    ops::hc_mix_reduce(ctx, static_cast<const bf16*>(buf().hc_N.data()),
                       static_cast<const bf16*>(buf().hc_mix_up.data()),
                       static_cast<bf16*>(buf().x.data()),
                       count, hidden_size_, 4, s_hc_fused_sigmoid);

    if (with_inject) {
        DenseLinear(ctx, hc.block_inject_weight, hc.inject_w, buf().hc_N, buf().hc_inject_buf,
                    count, 4, hc_dim);
        apply_two_sigmoid_div4(ctx, buf().hc_inject_buf, buf().hc_inject_f32, static_cast<size_t>(count) * 4);
    }
    return std::nullopt;
}

std::optional<sycl::event> Qwen4ExpBnb4Backend::RunHyperConnection(
    Context& ctx, Qwen4ExpHyperConnectionLayer& hc, int count, bool with_inject) {
    return RunHyperConnectionCombined(ctx, hc, count, with_inject, nullptr, nullptr);
}

void Qwen4ExpBnb4Backend::MaybeGrowKvStreamAfterPrefill(
    Context& ctx, Session& session, bool trim_first, bool bypass_ctx_gate) {
    static const int s_kv_grow_tokens =
        aila::env::read_int_raw("AILA_Q4E_KV_GROW_TOKENS", 0);
    if (s_kv_grow_tokens > 0) {
        AILA_LOG_INFO("[Q4E KvGrowProbe] target=%d peerctx=%d cap=%d cur=%d role=%d at=%d mb=%d",
                      s_kv_grow_tokens, session.tp_peer_ctx_ != nullptr ? 1 : 0,
                      session.Capacity(), session.CurrentLength(), ls_peer_role_ ? 1 : 0,
                      layer_split_at_, ls_mailbox_ != nullptr ? 1 : 0);
    }
    if (s_kv_grow_tokens <= 0 || session.tp_peer_ctx_ != nullptr) return;
    if (session.Capacity() < s_kv_grow_tokens) return;
    if (!bypass_ctx_gate && session.CurrentLength() < s_kv_grow_tokens) return;
    if (trim_first) TrimDecodeRuntimeBuffers(ctx);
    int lb = 0, le = cfg_.num_hidden_layers;
    if (ls_mailbox_ != nullptr && layer_split_at_ > 0) {
        if (ls_peer_role_) lb = layer_split_at_;
        else le = layer_split_at_;
    }
    ctx.queue().wait_and_throw();
    int grown = 0;
    int old_tokens = 0;
    for (int L = lb; L < le; ++L) {
        auto& cache = session.layerCaches_[L];
        if (!cache.kv_stream_enabled || !cache.k.valid()) continue;
        const auto dt = cache.k.dtype();
        if (dt != aila::DType::s8 && dt != aila::DType::bf16) continue;
        const int cur_tokens = static_cast<int>(cache.k.shape(1));
        if (cur_tokens >= s_kv_grow_tokens) continue;
        if (old_tokens == 0) old_tokens = cur_tokens;
        cache.k = Tensor::allocate(ctx, {2, s_kv_grow_tokens, 256}, dt);
        cache.v = Tensor::allocate(ctx, {2, s_kv_grow_tokens, 256}, dt);
        if (dt == aila::DType::s8) {
            cache.k_scale = Tensor::allocate(ctx, {2, s_kv_grow_tokens}, aila::DType::f32);
            cache.v_scale = Tensor::allocate(ctx, {2, s_kv_grow_tokens}, aila::DType::f32);
        }
        ops::qsa_kv_stream_init_map(ctx, cache.kv_stream_map,
                                    session.Capacity(), s_kv_grow_tokens / 4);
        ++grown;
    }
    if (grown > 0) {
        session.kv_stream_resident_tokens_ = s_kv_grow_tokens;
        ++session.generation_;
        ctx.queue().wait_and_throw();
        AILA_LOG_INFO("[Q4E KvGrow] resident_tokens %d->%d layers=%d ctx=%d",
                      old_tokens, s_kv_grow_tokens, grown, session.CurrentLength());
    } else {
        AILA_LOG_INFO("[Q4E KvGrowNone] lb=%d le=%d old_shape=%d", lb, le, old_tokens);
    }
}

Tensor& Qwen4ExpBnb4Backend::ForwardImpl(
    Context& ctx, Session& session,
    const int* tokenIdsDevice, int count, bool lastTokenOnly,
    const ForwardOptions& options) {
    ValidateSession(session);
    static const bool s_dec_diag_entry = aila::env::read_flag("AILA_Q4E_DECODE_DIAG", false);
    const auto dec_diag_t0 = std::chrono::steady_clock::now();
    last_l0_argmax_rows_ = 0;
    if (count <= 0) return buf().logits;
    // Pipeline stages: stage 2 is a peer-only slice for a chunk the primary
    // already opened, so it must not grow the KV host mirror (the primary did)
    // and it must not advance the session length.
    const int ls_phase = options.ls_phase;
    static const bool s_ls_trace = aila::env::read_flag("AILA_Q4E_LS_TRACE", false);
    auto ls_trace = [&](const char* tag) {
        if (!s_ls_trace) return;
        if (FILE* f = nullptr; fopen_s(&f, "C:\\Aila\\tmp\\ls_diag.txt", "a") == 0 && f) {
            std::fprintf(f, "trace %s phase=%d count=%d\n", tag, ls_phase, count);
            std::fclose(f);
        }
    };
    ls_trace("entry");
    if (count > 1024) MaybeGrowKvStreamAfterPrefill(ctx, session, false, true);
    if (ls_phase != 2) session.EnsureKvHostCapacity(ctx, session.CurrentLength() + count);
    ls_trace("after_kv");
    ValidateGdnHeadPath(session, count);
    ls_trace("after_gdn");
    if (count == 1 && session.graph_gdn_state_enabled_) {
        int linear_rows = 0;
        int device_authority_rows = 0;
        bool any_host_authority_unsynced = false;
        for (const auto& cache : session.layerCaches_) {
            if (cache.linear_conv_head_dev == nullptr) continue;
            ++linear_rows;
            device_authority_rows += cache.linear_conv_head_device_authority ? 1 : 0;
            any_host_authority_unsynced |=
                !cache.linear_conv_head_device_authority &&
                !cache.linear_conv_head_device_synced;
        }
        if (device_authority_rows == 0 && any_host_authority_unsynced) {
            PrepareGdnGraphState(ctx, session);
        }
    }
    static const int s_cold_split_num =
        std::clamp(aila::env::read_int_raw("AILA_Q4E_COLD_SPLIT_NUM", 0), 0, 256);
    static const bool s_direct_arena_stage =
        aila::env::read_flag("AILA_Q4E_STAGE_DIRECT_ARENA", true);
    // The split is a token-level share, not a per-layer floor. Reset it once
    // per forward; prefill and multi-row verify never consume it.
    cold_split_credit_ = 0;
    cold_split_num_ = s_cold_split_num;
    direct_arena_stage_ = s_direct_arena_stage;
    cold_split_this_forward_ = false;
    static const bool profile_components = aila::env::read_flag("AILA_Q4E_PROFILE_COMPONENTS", false);
    component_profile_active_for_test_ = profile_components && options.decode_verification && count == 2;
    component_profile_ms_for_test_.fill(0);
    if (options.decode_verification && options.prefill_remaining >= 0)
        throw std::invalid_argument("Decode verification cannot be a prefill slice");

    int start_pos = session.currentLength_;
    // Pipeline stage 2 runs the peer half for a chunk the primary already
    // staged: it trusts the caller's position instead of the session length.
    if (ls_phase == 2 && options.ls_pos >= 0) start_pos = options.ls_pos;
    int cached_len = start_pos + count;
    auto dec_diag_log = [&](const char* path) {
        if (!s_dec_diag_entry) return;
        unsigned long long kv_miss = 0, kv_look = 0, kv_calls = 0;
        for (const auto& lc : session.layerCaches_) {
            if (!lc.kv_stream_map.valid()) continue;
            const auto kc = ops::qsa_kv_stream_counters(ctx, lc.kv_stream_map);
            kv_miss += kc.misses; kv_look += kc.lookups; kv_calls += kc.calls;
        }
        const double wall = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - dec_diag_t0).count();
        AILA_LOG_INFO("[Q4E DecDiag] path=%s role=%d pos=%d count=%d wall=%.2f kv_miss=%llu kv_look=%llu kv_calls=%llu",
                      path, ls_peer_role_ ? 1 : 0, start_pos, count, wall,
                      kv_miss, kv_look, kv_calls);
    };
    // Per-shard scratch is thread_local; the buffers were allocated by the thread
    // that ran load(), so the first call on this thread must bind the canonical
    // copy carried in primary_scratch_. bind_shard() is a swap, so it is only
    // taken while the canonical still holds a value; after that the members on
    // this thread own them.
    bind_primary_scratch();
    ls_trace("after_bind");
    AuditNullScratch("forward-entry");
    if (count > 4) saw_large_prefill_chunk_ = true;
    if (ls_peer_role_ && ls_phase == 2 && !kv_post_prefill_done_ &&
        saw_large_prefill_chunk_ && count <= 4) {
        const int grow_target = aila::env::read_int_raw("AILA_Q4E_KV_GROW_TOKENS", 0);
        if (grow_target > 0 && session.CurrentLength() >= grow_target) {
            MaybeGrowKvStreamAfterPrefill(ctx, session, true);
            kv_post_prefill_done_ = true;
        }
    }
    // Two-stage pipeline accounting. ls_primary_ms is the wall time this chunk
    // needed for the primary half plus the handoff copy; everything after it on
    // the same chunk is the peer half. If the pipeline overlaps, the per-chunk
    // total approaches the slower half instead of their sum.
    static const bool s_ls_pipe_stats = aila::env::read_flag("AILA_Q4E_LS_PIPE_STATS", false);
    const auto ls_pipe_t0 = std::chrono::steady_clock::now();
    double ls_primary_ms = -1.0;
    if (cached_len > max_seq_len_) {
        throw std::runtime_error("Qwen4ExpBnb4Backend: context length " +
                                 std::to_string(cached_len) + " exceeds max_seq_len " +
                                 std::to_string(max_seq_len_));
    }

    const int checkpoint_after = options.snapshot_policy == SnapshotPolicy::ReusablePrefix
        ? options.checkpoint_after : 0;
    if (checkpoint_after < 0 || (checkpoint_after > 0 &&
        !CanCaptureInteriorCheckpoint(session, count, checkpoint_after))) {
        throw std::invalid_argument("Qwen4ExpBnb4Backend: interior checkpoint requires short dense prefill, two multi-token sides and two slots");
    }
    if (count == 1 && lastTokenOnly && !dflash2_capture_.aux_hidden_concat_dev && TryForwardL0Decode(ctx, session, tokenIdsDevice, options, 1)) {
        ++consecutive_b1_decode_steps_;
        dec_diag_log("l0b1");
        return lastTokenLogits_;
    }
    if (count >= 2 && count <= 4 && !lastTokenOnly && options.decode_verification &&
        TryForwardL0Decode(ctx, session, tokenIdsDevice, options, count)) {
        consecutive_b1_decode_steps_ = 0;
        dec_diag_log("l0verify");
        return lastTokenLogits_;
    }
    last_forward_was_l0_ = false;
    if (count == 1 && !options.decode_verification && options.prefill_remaining < 0 && options.need_logits) {
        ++consecutive_b1_decode_steps_;
    } else {
        consecutive_b1_decode_steps_ = 0;
    }
    ensure_runtime_buffers(ctx, count);
    ls_trace("after_bufs");
    if (moe_compact_tile_ && count > 4) ctx.queue().memset(buf().moe_compact_invalid.data(),0,sizeof(int));
    StateSnapshot* interior = checkpoint_after > 0
        ? &ReserveSnapshot(session, start_pos + checkpoint_after) : nullptr;
    Bnb4BitLinear::PrefillDispatchStats prefill_stats_t0{};
    if (count > 1) {
        prefill_stats_t0 = Bnb4BitLinear::get_prefill_dispatch_stats();
    }

    if (count > 1 || start_pos == 0) {
        session.consecutive_no_miss_layers_ = 0;
    }

    // 1. Embedding lookup + optional vision embedding override
    // Phase 2 starts from the activation the primary staged into bufs_[1].hidden4,
    // so it must not re-run the lookup (it has no token ids) nor touch PLE.
    const int* ple_ids_ptr = embed_host_ids_;
    if (ls_phase != 2) EmbedTokens(ctx, tokenIdsDevice, count, options.host_token_ids, &session, start_pos);
    ls_trace("after_embed");

    // P0: Early PLE prepare pipeline (pure prepare + async DMA to double-buffered staging)
    if (!embed_host_.valid() && ls_phase != 2) {
        // The host ids were already copied into the pinned block by EmbedTokens;
        // only a device-id caller has to read them back.
        if (options.host_token_ids) {
            std::copy_n(options.host_token_ids, count, embed_host_ids_);
        } else {
            ctx.memcpy_d2h(embed_host_ids_, tokenIdsDevice, static_cast<size_t>(count) * sizeof(int));
        }
    }
    static const bool ple_lookahead = aila::env::read_flag("AILA_Q4E_PLE_ASYNC", true);
    const bool reuse_ple = ls_phase != 2 && ple_lookahead && options.prefill_remaining >= 0 &&
        PleTicketEpochMatches(session, ple_next_ticket_) &&
        ple_next_ticket_.start_pos == start_pos && ple_next_ticket_.prev_tokens_in == session.ple_state_.prev_tokens &&
        ple_.MatchesInput(ple_next_ticket_, ple_ids_ptr, count);
    if (ls_phase != 2) {
    if (reuse_ple) ple_ticket_ = ple_next_ticket_;
    else ple_ticket_ = ple_.prepare(ctx, session.ple_state_, ple_ids_ptr, count,
                                    &session, session.generation(), start_pos,
                                    session.ple_ticket_epoch());
    ple_next_ticket_.valid = false;
    if (ple_lookahead && options.prefill_remaining > 0 && options.next_prefill_count > 0) {
        if (!options.next_prefill_tokens || options.next_prefill_count > options.prefill_remaining ||
            options.next_prefill_count > max_seq_len_ - cached_len)
            throw std::invalid_argument("Invalid Qwen4Exp PLE lookahead chunk");
        // N-gram lookup depends only on the known tokens and two-token history.
        // The existing worker and other staging slot prepare it while this
        // chunk runs; recurrent state is committed only by the actual forward.
        Qwen4ExpPleState future;
        future.prev_tokens = ple_ticket_.prev_tokens_next;
        ple_next_ticket_ = ple_.prepare(ctx, future, options.next_prefill_tokens,
            options.next_prefill_count, &session, session.generation(), cached_len,
            session.ple_ticket_epoch());
    }
    }  // ls_phase != 2 (PLE prepare)

    // Vision embedding overrides (if any) were already merged into buf().x inside EmbedTokens.
    ls_trace("after_ple");

    // Repeat embedding 4x into hidden4: [count, 4 * hidden_size_]
    const bf16* embed_ptr = static_cast<const bf16*>(buf().x.data());
    bf16* hidden4_ptr = static_cast<bf16*>(buf().hidden4.data());
    const int h_size = hidden_size_;
    const size_t hc_hidden_stride = static_cast<size_t>(4) * static_cast<size_t>(h_size);

    if (ls_phase == 2) {
        // hidden4 already holds the activation staged by the primary half.
    } else
    if (count == 1 && (h_size % 8 == 0)) {
        using vec8 = sycl::vec<bf16, 8>;
        const int dim8 = h_size / 8;
        constexpr int wg = 256;
        const size_t num_wgs = (dim8 + wg - 1) / wg;
        ctx.queue().submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_wgs * wg), sycl::range<1>(wg)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const int i = static_cast<int>(item.get_global_id(0));
                    if (i < dim8) {
                        const vec8 val = *reinterpret_cast<const vec8*>(embed_ptr + i * 8);
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            *reinterpret_cast<vec8*>(hidden4_ptr + s * h_size + i * 8) = val;
                        }
                    }
                });
        });
    } else if (h_size % 8 == 0) {
        using vec8 = sycl::vec<bf16, 8>;
        const int dim8 = h_size / 8;
        constexpr int wg = 256;
        ctx.queue().submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(count, wg), sycl::range<2>(1, wg)),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                    const size_t t = item.get_group(0);
                    const int lid = static_cast<int>(item.get_local_id(1));
                    const size_t t_embed_base = t * h_size;
                    const size_t t_hidden_base = t * hc_hidden_stride;
                    for (int i = lid; i < dim8; i += wg) {
                        const vec8 val = *reinterpret_cast<const vec8*>(embed_ptr + t_embed_base + i * 8);
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            *reinterpret_cast<vec8*>(hidden4_ptr + t_hidden_base + s * h_size + i * 8) = val;
                        }
                    }
                });
        });
    } else {
        ctx.queue().submit([&](sycl::handler& cgh) {
            cgh.parallel_for(sycl::range<1>(static_cast<size_t>(count) * h_size), [=](sycl::id<1> idx) {
                size_t t = idx[0] / h_size;
                size_t d = idx[0] % h_size;
                bf16 val = embed_ptr[idx[0]];
                for (int s = 0; s < 4; ++s) {
                    hidden4_ptr[t * hc_hidden_stride + s * h_size + d] = val;
                }
            });
        });
    }

    constexpr int kMaxTopK = 16; // moe_decode_* kernels capture at most 16 slots
    ls_trace("after_h4");
    const int top_k = cfg_.num_experts_per_tok;
    if (top_k > kMaxTopK) {
        throw std::runtime_error("Qwen4ExpBnb4Backend: num_experts_per_tok exceeds 16");
    }
    // Experimental tiny-prefill/verification route. Keep it opt-in until full
    // model numerics and state semantics are accepted for each supported shape.
    static const bool s_small_rows_decode = aila::env::read_flag("AILA_Q4E_SMALL_ROWS_DECODE", false);
    static const bool s_verify_small_rows = aila::env::read_flag("AILA_Q4E_VERIFY_SMALL_ROWS", false);
    static const bool s_verify_decode_kernels =
        aila::env::read_flag("AILA_Q4E_VERIFY_DECODE_KERNELS", true);
    const bool verify_rows_alignment = s_verify_small_rows && options.decode_verification &&
        count >= 2 && count <= 4;
    // AILA_Q4E_VERIFY_DECODE_KERNELS keeps verify_rows_alignment_ off on purpose:
    // the window then runs the multi-row decode-row projections and the fused
    // two-launch hyper-connection while the LM head keeps its single-launch
    // multi-row kernel instead of one GEMV per row.
    const bool verify_decode_kernels = options.decode_verification && s_verify_decode_kernels &&
        count >= 2 && count <= 4 && !verify_rows_alignment;
    const bool small_rows_decode =
        (s_small_rows_decode || verify_rows_alignment || verify_decode_kernels) &&
        count >= 2 && count <= 4;
    // Scope the verify-path alignment to this forward; the in-order submission
    // means the flag only affects kernels queued here.
    struct VerifyRowsAlignScope {
        Qwen4ExpBnb4Backend& self;
        bool prev;
        VerifyRowsAlignScope(Qwen4ExpBnb4Backend& s, bool v, bool decode)
            : self(s), prev(s.verify_rows_alignment_) {
            self.verify_rows_alignment_ = v;
            self.verify_decode_kernels_ = decode;
            self.ple_.set_rows_decode(v || decode);
        }
        ~VerifyRowsAlignScope() {
            self.verify_rows_alignment_ = prev;
            self.verify_decode_kernels_ = false;
            self.ple_.set_rows_decode(prev);
        }
    } verifyRowsAlignScope{*this, verify_rows_alignment, verify_decode_kernels};
    // Layer split: every dense projection below has to run on the shard that owns
    // the layer; dense_ctx is repointed at lctx right after the shard is selected.
    Context* dense_ctx = &ctx;
    auto project_prefill = [&](Bnb4BitLinear& projection, Tensor& input, Tensor& output,
                               Context& pctx) {
        if (small_rows_decode) projection.ForwardDecodeRows(pctx, linear_scratch_for(pctx), input, output, count);
        else projection.forward(pctx, linear_scratch_for(pctx), input, output, count);
    };
    auto project_prefill_default = [&](Bnb4BitLinear& projection, Tensor& input, Tensor& output) {
        project_prefill(projection, input, output, *dense_ctx);
    };
    // Verify-path alignment: a raw-weight BF16 GEMV per row so router/shared
    // gate projections in a 2..4 row window match sequential B1 decode. Inert
    // (single GEMM) unless AILA_Q4E_VERIFY_SMALL_ROWS is on.
    auto dense_rows = [&](Linear& linear, Tensor* raw_weight, Tensor& input, Tensor& output,
                          int out_features, int in_features) {
        if (!verify_rows_alignment_) {
            DenseLinear(*dense_ctx, linear, raw_weight, input, output, count, out_features, in_features);
            return;
        }
        for (int r = 0; r < count; ++r) {
            auto in_row = Tensor::view(*dense_ctx, input.data_as<bf16>() + size_t(r) * in_features, {1, in_features});
            auto out_row = Tensor::view(ctx, output.data_as<bf16>() + size_t(r) * out_features, {1, out_features});
            DenseLinear(*dense_ctx, linear, raw_weight, in_row, out_row, 1, out_features, in_features);
        }
    };
    static const std::string s_dump_dir = aila::env::read_string("AILA_DEBUG_Q4E_DUMP_DIR", "");
    static const bool s_profile = aila::env::read_flag("AILA_PROFILE_Q4E_DECODE", false);
    static const bool s_work_summary = aila::env::read_flag("AILA_Q4E_WORK_SUMMARY", false);
    using prof_clock = std::chrono::steady_clock;
    auto prof_ms = [](prof_clock::time_point a, prof_clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto prof_t0 = prof_clock::now();
    static const bool s_trace_markers = aila::env::read_flag("AILA_Q4E_TRACE_MARKERS", false);
    double prof_router_sync_ms = 0.0;
    double prof_acquire_ms = 0.0;
    // P7 route-replay probe: counters only, env-gated, default off. Measures
    // how much of a token's cold set equals the previous token's route for the
    // same layer (input to a speculative CPU precompute design).
    static const bool s_route_replay_count = aila::env::read_flag("AILA_Q4E_ROUTE_REPLAY_COUNT", false);
    static std::array<std::array<int, 16>, 64> s_route_prev{};
    static std::array<uint8_t, 64> s_route_prev_valid{};
    uint64_t rr_slots = 0, rr_overlap = 0, rr_cold = 0, rr_cold_prev = 0;
    const auto adaptive_stats0 = expert_cache().Stats();
    aila::HeteroExecutionStats cold_stats0 = expert_executor().stats();

    // AILA_PROFILE_Q4E_STAGES serializes after every stage; use for relative cost only.
    static const bool s_stages = aila::env::read_flag("AILA_PROFILE_Q4E_STAGES", false);
    enum { kStagePle, kStageHc, kStageLinearAttn, kStageFullAttn, kStageRouter,
           kStageExperts, kStageShared, kStageHead, kStageCount };
    double stage_ms[kStageCount] = {};
    auto stage_t = prof_clock::now();
    const bool is_prefill = !options.decode_verification && (options.prefill_remaining >= 0 || count > 1);
    if (!is_prefill && expert_executor().cpu_overlap_enabled() &&
        ops::cpu::TilePoolPinningEnabled() && ops::cpu::PhysicalCoreCount() >= 6) {
        static thread_local bool s_host_pinned = false;
        if (!s_host_pinned) {
            ops::cpu::PinCurrentThreadToNonWorkerCores();
            s_host_pinned = true;
            AILA_LOG_DEBUG("[Q4E HostThreadPin] pinned_non_worker_cores=1 worker_threads=%d physical_cores=%d",
                          ops::cpu::ConfiguredTilePoolThreads(), ops::cpu::PhysicalCoreCount());
        }
    }
    cold_split_this_forward_ = cold_split_num_ > 0 && direct_arena_stage_ &&
        count == 1 && !is_prefill && copy_q_ != nullptr;
    static const bool s_decode_pending_mlp = aila::env::read_flag("AILA_Q4E_DECODE_PENDING_MLP_RESIDUAL", true);
    // Layer split: the deferred residual is bound to one Context and one buffer
    // set for the whole forward, so on the peer shard it would inject a primary
    // pointer from a peer kernel (DEVICE_LOST). Keep the residual inline there.
    const bool decode_pending_mlp = !decodeHcReferenceForTest_ && s_decode_pending_mlp &&
        layer_split_at_ == 0 &&
        (count == 1 || (options.decode_verification && count >= 2 && count <= 4)) &&
        !is_prefill && !interior;
    DecodePendingMlpResidual pending_mlp(ctx, buf().hidden4.data_as<bf16>(),
        buf().y.data_as<bf16>(), buf().hc_inject_f32.data_as<float>(), hidden_size_, count);
    static const bool s_moe_front_fused = aila::env::read_flag("AILA_Q4E_MOE_FRONT_FUSED", true);
    static const bool s_front_native_gemv = aila::env::read_flag("AILA_Q4E_DENSE_GEMV", true);
    // D1 layer-boundary decode pipeline defaults.
    static const bool s_cpu_route_early = aila::env::read_flag("AILA_Q4E_CPU_ROUTE_EARLY", true);
    static const bool s_stagein_hoist = aila::env::read_flag("AILA_Q4E_STAGEIN_HOIST", true);
    static const bool s_stagein_after_route =
        aila::env::read_flag("AILA_Q4E_STAGEIN_AFTER_ROUTE", false);
    // Decode-only: read back the route launch's execution status before the
    // shared expert is submitted, so the two submissions do not share the
    // route kernel's in-flight release point.
    static const bool s_join_release = aila::env::read_flag("AILA_Q4E_JOIN_RELEASE", true);
    static const bool s_fuse_shared = aila::env::read_flag("AILA_Q4E_MOE_SHARED_FUSED", true);
    auto stage = [&](int s) {
        if (!s_stages && !s_work_summary) return;
        if (s_stages) ctx.synchronize();
        const auto now = prof_clock::now();
        stage_ms[s] += prof_ms(stage_t, now);
        stage_t = now;
    };

    // --- R1 instrumentation (B6) ------------------------------------------------
    // (a) Host-side submit intervals for the sub-steps that previously only
    //     existed inside the unprinted "MoE-front/shared" residual. Pure
    //     steady_clock deltas around submission blocks; no queue interaction.
    const bool host_split = s_work_summary;
    double host_moe_front_ms = 0.0;
    double host_topk_submit_ms = 0.0;
    double host_shared_submit_ms = 0.0;
    double host_shared_add_ms = 0.0;
    double host_hc_inject_ms = 0.0;
    auto hsplit_begin = [&]() { return host_split ? prof_clock::now() : prof_clock::time_point{}; };
    auto hsplit_add = [&](double& acc, prof_clock::time_point t0) {
        if (host_split) acc += prof_ms(t0, prof_clock::now());
    };
    // (b) Optional queue-span device timing. The gate adds one in-order barrier
    //     per phase boundary and a single wait at the end of Forward, so it must
    //     stay off (default) for any throughput receipt. It is only usable when
    //     the queue was created with sycl::property::queue::enable_profiling
    //     (Context.hpp:32-35, engine gate AILA_PROFILE_Q4E_COLD_DEVICE); the
    //     shared-model worker owns a non-profiling Context (inference/Model.cpp
    //     DeviceState), so there the fields print 0 after a one-time warning.
    static const bool s_decode_stage_events = aila::env::read_flag("AILA_Q4E_DECODE_STAGE_EVENTS", false);
    const bool dev_trace_wanted = s_decode_stage_events && s_work_summary;
    bool dev_trace = false;
    if (dev_trace_wanted) {
        dev_trace = ctx.queue().has_property<sycl::property::queue::enable_profiling>();
        if (!dev_trace) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                AILA_LOG_WARN("[Q4E DecodeStageEvents] gate on but queue profiling is off; "
                              "dev_*_ms stay 0 (queue property fixed in Context.hpp:32-35)");
            }
        }
    }
    // Round 2 (R1 C2): kDevMisc is kept as the "unclassified" slot but no
    // marker credits it anymore; the former misc markers now land in
    // kDevInter (layer boundary), kDevPle (PLE block) and kDevPreRouter
    // (post StageResidentInput flag tail). kDevStageIn splits the
    // MLP-HC -> pre-router window at the resident-input handoff.
    // misc_dev_ms must print ~0: non-zero means a marker lost its bucket.
    enum { kDevMisc, kDevHc, kDevLinear, kDevFull, kDevRouter, kDevShared,
           kDevExperts, kDevResid, kDevHead,
           kDevInter, kDevPle, kDevStageIn, kDevPreRouter, kDevCount };
    double dev_ms[kDevCount] = {};
    struct DevMark { sycl::event ev; int bucket; };
    std::vector<DevMark> dev_marks;
    auto dev_mark = [&](int bucket) {
        if (!dev_trace) return;
        dev_marks.push_back(DevMark{ctx.queue().ext_oneapi_submit_barrier(), bucket});
    };
    dev_mark(kDevMisc);  // pre-loop anchor (mark[0] is never credited)
    // ----------------------------------------------------------------------------

    // D1: a stash from a previous forward call is never valid.
    d1_stash_valid = false;
    d1_stash_layer = -1;
    d1_stash_cpu_count = -1;
    deferred_cpu_join_pending_ = false;
    deferred_cpu_merge_event_ = sycl::event{};
    auto complete_deferred_cpu_join = [&]() {
        if (!deferred_cpu_join_pending_) return;
        const auto t_join0 = (s_stages || s_work_summary) ? prof_clock::now() : prof_clock::time_point{};
        if (expert_executor().HasPendingArenaColdRows()) {
            expert_executor().JoinDeferredArenaColdRows(deferred_cpu_merge_event_);
        } else {
            (void)expert_executor().JoinResidentCold(resident_down_.data_as<float>(), nullptr);
            expert_executor().FinishResidentCpuRead(deferred_cpu_merge_event_);
        }
        deferred_cpu_join_pending_ = false;
        deferred_cpu_merge_event_ = sycl::event{};
        if (s_stages || s_work_summary) {
            const auto now = prof_clock::now();
            stage_ms[kStageRouter] += prof_ms(stage_t, t_join0);
            stage_ms[kStageExperts] += prof_ms(t_join0, now);
            stage_t = now;
        }
    };
    struct DeferredCpuJoinGuard {
        Qwen4ExpBnb4Backend& self;
        ~DeferredCpuJoinGuard() noexcept {
            if (self.deferred_cpu_join_pending_) {
                self.expert_executor().AbortResidentCold();
                self.deferred_cpu_join_pending_ = false;
                self.deferred_cpu_merge_event_ = sycl::event{};
            }
        }
    } deferredJoinGuard{*this};

    // Block-native QSA decode attends 512 selected blocks plus the 4-token
    // tail, so a single token past the 2,051-token dense budget no longer needs
    // the deferred CPU join drained at every full-attention layer boundary.
    static const bool s_qsa_block_native = aila::env::read_flag("AILA_QSA_BLOCK_NATIVE", true);
    ls_trace("pre_loop");

    // 2. 48 Transformer Layers
    static const bool s_peer_exec = aila::env::read_int_raw("AILA_Q4E_PEER_EXEC", 1) != 0;
    // In the cross-process peer role the local device is the only device, so the
    // in-line handoff and the shard switching must stay off: the process is fed
    // activations through the mailbox and runs its layer range on one device.
    const bool layer_split_live =
        layer_split_at_ > 0 && peer_ctx_ != nullptr && s_peer_exec && !ls_peer_role_;
    AuditNullScratch("pre-layer");
    const int ls_layer_begin = options.layer_begin;
    const int ls_layer_end =
        options.layer_end > 0 ? options.layer_end : cfg_.num_hidden_layers;
    for (int L = ls_layer_begin; L < ls_layer_end; ++L) {
        const auto ls_layer_t0 = std::chrono::steady_clock::now();
        auto& layer = layers_[L];
        auto& cache = session.layerCaches_[L];
        ls_trace("loop_iter");
        // Layer split: hand the running activation to the peer device once.
        // Pipeline stages do the handoff outside the loop (stage 1) or inherit an
        // already staged activation (stage 2), so the in-line path stays default.
        if (layer_split_live && ls_phase == 0 && L == layer_split_at_) {
            ls_mark_file("handoff_begin", L);
            complete_deferred_cpu_join();
            pending_mlp.Materialize();
            ctx.synchronize();
            ls_mark_file("handoff_primary_sync", L);
            const size_t hc_bytes = size_t(count) * hc_hidden_stride * sizeof(bf16);
            if (ls_verbose()) AILA_LOG_INFO("[LSHand] L=%d src=%p dst=%p bytes=%zu peer_bufs x=%p y=%p hidden4=%p",
                          L, bufs_[0].hidden4.data(), bufs_[1].hidden4.data(), hc_bytes,
                          bufs_[1].x.data(), bufs_[1].y.data(), bufs_[1].hidden4.data());
            // 双缓冲异步 handoff：目标侧拷贝不排空就返回，swap 与下一块的
            // L0-19 只在卡 A 上发生，卡 B 的拷贝+层继续吃上一块，两卡才真重叠。
            TpGroup::active()->begin_primary_to_peer(bufs_[0].hidden4.data(), bufs_[1].hidden4.data(), hc_bytes);
            if (s_ls_pipe_stats) {
                ls_primary_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - ls_pipe_t0).count();
            }
            ls_mark_file("handoff_copy", L);
            active_shard_ = 1;
            active_cache_ = 1;
            swap_shard_scratch();
            ls_mark_file("handoff_swap", L);
            hidden4_ptr = static_cast<bf16*>(buf().hidden4.data());
            if (ls_verbose()) AILA_LOG_INFO("[LayerSplit] prefill handed to peer at L=%d bytes=%zu active x=%p y=%p hidden4=%p hc_f32=%p",
                          L, hc_bytes, buf().x.data(), buf().y.data(), buf().hidden4.data(),
                          buf().hc_inject_f32.data());
        }
        // Layer split: layers owned by the peer shard must launch their kernels
        // on the peer device queue; every buffer they touch lives on that device.
        Context& lctx = (layer_split_live && L >= layer_split_at_) ? *peer_ctx_ : ctx;
        dense_ctx = &lctx;
        ls_mark_file("loop_head", L);
        if (ls_verbose()) AILA_LOG_INFO("[LayerSplit] enter L=%d shard=%d count=%d", L, active_shard_, count);
        // Stage probes cover L0/L1 (primary shard head) and the first peer layer,
        // which is where every layer-split defect so far has surfaced.
        const bool ls_probe_layer = layer_split_at_ > 0 &&
            (aila::env::read_flag("AILA_Q4E_LS_PTR_ALL", false) ||
             L == 0 || L == 1 || L == layer_split_at_ ||
             (L >= 18 && aila::env::read_flag("AILA_Q4E_GDN_TRACE", false)));
        if (!s_dump_dir.empty() || s_stages || dev_trace ||
            (!layer.is_linear && (start_pos + count) > 2051 &&
             (!s_qsa_block_native || count > 4 || verify_rows_alignment_))) {
            complete_deferred_cpu_join();
        }
        // Round 2: layer boundary = queue idle from the previous layer's last
        // marker through this loop header (dump checks, host bookkeeping).
        dev_mark(kDevInter);

        // 2.0. PLE on Layer 1 (Epilogue Residual Fused via P0 PleTicket)
        if (L == 1) {
            const bool lsdbg = layer_split_at_ > 0 &&
                aila::env::read_flag("AILA_Q4E_GDN_TRACE", false);
            if (lsdbg) AILA_LOG_INFO("[LSDBG] L1 ple begin");
            try {
            // PLE reads the residual stack before this layer's HC norm.
            if (lsdbg) AILA_LOG_INFO("[LSDBG] L1 mat begin pending=%d", (int)pending_mlp.pending);
            pending_mlp.Materialize();
            if (lsdbg) AILA_LOG_INFO("[LSDBG] L1 mat ok");
            if (!PleTicketEpochMatches(session, ple_ticket_) ||
                ple_ticket_.start_pos != start_pos) {
                if (lsdbg) AILA_LOG_INFO("[LSDBG] L1 prepare begin");
                ple_ticket_ = ple_.prepare(lctx, session.ple_state_, ple_ids_ptr, count,
                                           &session, session.generation(), start_pos,
                                           session.ple_ticket_epoch());
                if (lsdbg) AILA_LOG_INFO("[LSDBG] L1 prepare ok");
            } else if (lsdbg) {
                AILA_LOG_INFO("[LSDBG] L1 prepare skipped ticket hit");
            }
            if (lsdbg) AILA_LOG_INFO("[LSDBG] L1 consume begin");
            ple_.consume(lctx, ple_ticket_, session.ple_state_,
                         hidden4_ptr, nullptr, hidden4_ptr, checkpoint_after,
                         interior ? &interior->ple_snapshot : nullptr,
                         buf().phase_scratch.valid() ? buf().phase_scratch.data() : nullptr,
                         buf().phase_scratch.valid() ? buf().phase_scratch.size_bytes() : 0);
            if (lsdbg) AILA_LOG_INFO("[LSDBG] L1 consume ok");
            ple_.commit(ple_ticket_, session.ple_state_);
            } catch (const std::exception& ex) {
                AILA_LOG_INFO("[LSDBG] L1 ple threw: %s", ex.what());
                throw;
            }
            if (lsdbg) {
                lctx.synchronize();
                AILA_LOG_INFO("[LSDBG] L1 ple ok");
            }
        }

        stage(kStagePle);
        // Round 2: PLE-only window (pending_mlp.Materialize + ple prepare/
        // consume at L==1; ~empty on the other 47 layers).
        dev_mark(kDevPle);
        ls_mark_file("m_devple", L);

        // 2.1. Attn Hyper-Connection
        if (verification_hidden_in_for_test_ &&
            count <= verification_stage_rows_for_test_) {
            pending_mlp.Materialize();
            lctx.queue().memcpy(
                verification_hidden_in_for_test_ + size_t(L) * verification_stage_rows_for_test_ * hc_hidden_stride,
                buf().hidden4.data(), size_t(count) * hc_hidden_stride * sizeof(bf16));
        }
        if (pending_mlp.pending)
            RunHyperConnectionCombined(lctx, layer.attn_hc, count, true, nullptr, nullptr, &pending_mlp);
        else
            RunHyperConnection(lctx, layer.attn_hc, count, true);
        ls_mark_file("m_attnhc", L);
        if (dflash2_capture_.aux_hidden_concat_dev &&
            dflash2_capture_.capture_layer_indices &&
            dflash2_capture_.aux_row_offset >= 0 &&
            dflash2_capture_.aux_row_offset < count &&
            (count - dflash2_capture_.aux_row_offset) <= dflash2_capture_.aux_max_rows) {
            const int cap_off = dflash2_capture_.aux_row_offset;
            const int cap_rows = count - cap_off;
            const auto& caps = *dflash2_capture_.capture_layer_indices;
            for (int tap_idx = 0; tap_idx < static_cast<int>(caps.size()); ++tap_idx) {
                if (caps[static_cast<size_t>(tap_idx)] == L) {
                    ::ops::dflash2_scatter_tap_bf16(
                        lctx, buf().x.data_as<bf16>() + static_cast<size_t>(cap_off) * static_cast<size_t>(hidden_size_),
                        dflash2_capture_.aux_hidden_concat_dev,
                        cap_rows, hidden_size_,
                        static_cast<int>(caps.size()), tap_idx);
                    break;
                }
            }
        }
        if (verification_attn_in_for_test_ && count <= verification_stage_rows_for_test_) {
            lctx.queue().memcpy(
                verification_attn_in_for_test_ + size_t(L) * verification_stage_rows_for_test_ * hidden_size_,
                buf().x.data(), size_t(count) * hidden_size_ * sizeof(bf16));
        }
        stage(kStageHc);
        dev_mark(kDevHc);
        ls_mark_file("m_hc", L);
        if (ls_probe_layer) {
            lctx.synchronize();
            const char* peer_state = "n/a";
            if (peer_ctx_ != nullptr) {
                try {
                    peer_ctx_->synchronize();
                    peer_state = "alive";
                } catch (const std::exception&) {
                    peer_state = "dead";
                }
            }
            if (ls_verbose()) AILA_LOG_INFO("[LayerSplit] L=%d attn-hc ok peer=%s", L, peer_state);
        }

        // Attention tiles advance this layer's state before routing the whole window.
        if (ls_verbose()) AILA_LOG_INFO("[LSB3] L=%d pre-attn", L);
        RunAttentionWindow(lctx, session, L, count, start_pos, interior, checkpoint_after, !is_prefill);
        ls_seg_wait(lctx, L, "attn", ls_layer_t0);
        if (ls_verbose()) AILA_LOG_INFO("[LSB3] L=%d post-attn", L);
        ls_mark_file("m_attn", L);
        if (ls_probe_layer) {
            lctx.synchronize();
            AILA_LOG_INFO("[LayerSplit] L=%d attn ok", L);
        }
        if (verification_attn_raw_for_test_ && count <= verification_stage_rows_for_test_) {
            lctx.queue().memcpy(
                verification_attn_raw_for_test_ + size_t(L) * verification_stage_rows_for_test_ * static_cast<size_t>(full_q_dim_),
                buf().attn_out.data(), size_t(count) * static_cast<size_t>(full_q_dim_) * sizeof(bf16));
        }
        if (verification_attn_out_for_test_ && count <= verification_stage_rows_for_test_) {
            lctx.queue().memcpy(
                verification_attn_out_for_test_ + size_t(L) * verification_stage_rows_for_test_ * hidden_size_,
                buf().y.data(), size_t(count) * hidden_size_ * sizeof(bf16));
        }

        stage(layer.is_linear ? kStageLinearAttn : kStageFullAttn);
        dev_mark(layer.is_linear ? kDevLinear : kDevFull);

        // 2.3. Attn Residual Add & 2.4. MLP Hyper-Connection (P1 Fused)
        static const bool s_fuse_attn_mlp_gr = aila::env::read_flag("AILA_Q4E_FUSE_ATTN_MLP_GR", true);
        std::optional<sycl::event> mlp_hc_ev;
        if (s_fuse_attn_mlp_gr) {
            mlp_hc_ev = RunHyperConnectionCombined(lctx, layer.mlp_hc, count, true,
                                                   static_cast<const bf16*>(buf().y.data()),
                                                   static_cast<const float*>(buf().hc_inject_f32.data()));
        } else {
            ops::hc_inject_add(lctx, static_cast<bf16*>(buf().hidden4.data()),
                               static_cast<const bf16*>(buf().y.data()),
                               static_cast<const float*>(buf().hc_inject_f32.data()),
                               count, hidden_size_, 4);
            mlp_hc_ev = RunHyperConnection(lctx, layer.mlp_hc, count, true);
        }
        stage(kStageHc);
        dev_mark(kDevHc);
        if (ls_verbose()) AILA_LOG_INFO("[LSB4] L=%d mlp-hc done", L);
        ls_mark_file("m_mlphc", L);
        ls_sync_pt(lctx, "s_mlphc", L);
        if (ls_verbose() && layer_split_at_ > 0) {
            auto ownp = [&](const void* p) -> int {
                if (p == nullptr) return -1;
                try {
                    auto& q = lctx.queue();
                    return sycl::get_pointer_device(const_cast<void*>(p), q.get_context()) == q.get_device() ? 1 : 0;
                } catch (...) { return 0; }
            };
            const int p_emap = ownp(expert_map_token_dev_);
            const int p_tiles = ownp(expert_tiles_dev_.data());
            const int p_bw = ownp(batch_weights_dev_);
            const int p_xmx = ownp(xmx_plan_dev_[0]);
            const int p_ps = ownp(buf().phase_scratch.data());
            AILA_LOG_INFO("[PtrL] L=%d shard=%d emap=%d tiles=%d bw=%d xmx=%d ps=%d",
                          L, active_shard_, p_emap, p_tiles, p_bw, p_xmx, p_ps);
            if (aila::env::read_flag("AILA_Q4E_LS_PTR_ALL", false)) {
                AILA_LOG_INFO("[PtrAddr] L=%d shard=%d emap=%p tiles=%p bw=%p xmx=%p ps=%p h4=%p x=%p",
                              L, active_shard_, (void*)expert_map_token_dev_,
                              (void*)expert_tiles_dev_.data(), (void*)batch_weights_dev_,
                              (void*)xmx_plan_dev_[0], (void*)buf().phase_scratch.data(),
                              (void*)buf().hidden4.data(), (void*)buf().x.data());
            }
        }

        const bool moe_front_fused = s_moe_front_fused && s_front_native_gemv && moeFrontFusedGpu_ &&
            !decodeHcReferenceForTest_ && !gpuNf4Q8ReferenceForTest_ &&
            (count == 1 || (options.decode_verification && count >= 2 && count <= 4)) && !is_prefill &&
            (hidden_size_ % 64) == 0 && (cfg_.num_experts == 512 || cfg_.num_experts == 256) &&
            layer.router_w && layer.shared_expert_gate_w &&
            layer.router_w->dtype() == aila::DType::bf16 &&
            layer.shared_expert_gate_w->dtype() == aila::DType::bf16 &&
            layer.router_w->numel() == int64_t(cfg_.num_experts) * hidden_size_ && layer.shared_expert_gate_w->numel() == hidden_size_;
        const bool fused_x_stagein = moe_front_fused && expert_executor().cpu_overlap_enabled() &&
            expert_executor().x_host_ptr() != nullptr && count <= expert_executor().max_cpu_tokens();
        const bool stagein_hoisted = !fused_x_stagein && s_stagein_hoist &&
            (count == 1 || (options.decode_verification && count >= 2 && count <= 4)) &&
            count <= expert_executor().max_cpu_tokens() &&
            expert_executor().cpu_overlap_enabled();
        verify_x_already_staged_ = fused_x_stagein || stagein_hoisted;
        const bool stagein_after_route = !fused_x_stagein && s_stagein_after_route && !s_stagein_hoist &&
            count == 1 && !is_prefill &&
            expert_executor().cpu_overlap_enabled() && copy_q_ &&
            aila::q4e::moe_copy_via_copyq();
        static bool stagein_after_route_logged = false;
        if (stagein_after_route && !stagein_after_route_logged) {
            AILA_LOG_DEBUG("[Q4E StageInAfterRoute] enabled=1 count=1 copy_q_gate=1");
            stagein_after_route_logged = true;
        }
        if (stagein_hoisted) {
            complete_deferred_cpu_join();
            expert_executor().StageResidentInput(buf().x.data_as<bf16>(), count,
                mlp_hc_ev ? &*mlp_hc_ev : nullptr);
        }

        // 2.5. MoE Computation
        if (!fused_x_stagein && !stagein_after_route && !stagein_hoisted && count == 1 && expert_executor().cpu_overlap_enabled()) {
            complete_deferred_cpu_join();
            expert_executor().StageResidentInput(buf().x.data_as<bf16>(), count,
                mlp_hc_ev ? &*mlp_hc_ev : nullptr);
        }
        ls_mark_file("m_stagein_done", L);
        dev_mark(kDevStageIn);
        dev_mark(kDevPreRouter);
        ls_mark_file("m_prerouter", L);
        const auto t_moe_front = hsplit_begin();
        if (moe_front_fused) {
            aurex::moe_front_fused_bf16(
                lctx.aurex(), layer.router_w->data_as<bf16>(), layer.shared_expert_gate_w->data_as<bf16>(),
                buf().x.data_as<bf16>(), buf().router_scores.data_as<bf16>(), buf().shared_gate_buf.data_as<bf16>(),
                fused_x_stagein ? expert_executor().x_host_ptr() : nullptr,
                hidden_size_, cfg_.num_experts, count);
            if (!moeFrontFusedLogged_) {
                AILA_LOG_DEBUG("[Q4E MoE Front Fused] actual_enabled=1 hidden=%d experts=%d shared_gate=1 q8_input=0 launches_saved_per_layer=1",
                    hidden_size_, cfg_.num_experts);
                moeFrontFusedLogged_ = true;
            }
        } else {
            ls_mark_file("m_router_proj_begin", L);
            dense_rows(layer.router_gate, layer.router_w, buf().x, buf().router_scores,
                       cfg_.num_experts, hidden_size_);
        }
        hsplit_add(host_moe_front_ms, t_moe_front);
        ls_mark_file("m_router_front", L);
        ls_sync_pt(lctx, "s_dense", L);
        if (verification_router_inputs_for_test_ && options.decode_verification && count == 2)
            lctx.queue().memcpy(verification_router_inputs_for_test_ + size_t(L) * 2 * hidden_size_,
                buf().x.data(), size_t(2) * hidden_size_ * sizeof(bf16));
        if (verification_router_x_for_test_ && count <= verification_stage_rows_for_test_) {
            lctx.queue().memcpy(
                verification_router_x_for_test_ + size_t(L) * verification_stage_rows_for_test_ * hidden_size_,
                buf().x.data(), size_t(count) * hidden_size_ * sizeof(bf16));
        }
        // Top-k writes straight into pinned host memory; the event wait is the only readback.
        const auto t_topk = hsplit_begin();
        std::chrono::steady_clock::time_point t_route_split{};
        if (s_profile && L == 0) t_route_split = std::chrono::steady_clock::now();
        // Layer split: host-visible routing readback must live in the context of
        // the device that runs the kernel; the primary shard set belongs to ctx.
        int* route_ids_out = router_host_ids_;
        float* route_wts_out = router_host_weights_;
        if (active_shard_ == 1 && peer_ctx_ != nullptr) {
            static int* s_peer_ids = nullptr;
            static float* s_peer_wts = nullptr;
            static size_t s_peer_cap = 0;
            const size_t need = static_cast<size_t>(count) * static_cast<size_t>(top_k);
            if (s_peer_ids == nullptr || need > s_peer_cap) {
                if (s_peer_ids) peer_ctx_->free_host(s_peer_ids);
                if (s_peer_wts) peer_ctx_->free_host(s_peer_wts);
                s_peer_cap = need;
                s_peer_ids = static_cast<int*>(peer_ctx_->alloc_host(need * sizeof(int)));
                s_peer_wts = static_cast<float*>(peer_ctx_->alloc_host(need * sizeof(float)));
                if (ls_verbose()) AILA_LOG_INFO("[LSHand] peer router host ids=%p wts=%p slots=%zu", s_peer_ids, s_peer_wts, need);
            }
            route_ids_out = s_peer_ids;
            route_wts_out = s_peer_wts;
        }
        // Layer split: both shards must take the fused ESIMD router. The generic
        // ops::router_softmax_topk_device fallback costs ~100 ms/layer on the peer
        // (1648 ms per 8192-token chunk vs 0.87 ms fused), which is the entire
        // per-layer gap. The aurex context is created lazily per Context, so it
        // binds to whichever device the shard runs on.
        sycl::event actual_route_event =
            (!decodeHcReferenceForTest_ && !gpuNf4Q8ReferenceForTest_ &&
             cfg_.num_experts == 512 && top_k >= 1 && top_k <= 16)
            ? aurex::router_softmax_topk512_bf16(
                  lctx.aurex(), static_cast<const bf16*>(buf().router_scores.data()),
                  route_ids_out, route_wts_out, count, top_k, true)
            : ((!decodeHcReferenceForTest_ && !gpuNf4Q8ReferenceForTest_ &&
                cfg_.num_experts == 256 && top_k >= 1 && top_k <= 16)
               ? aurex::router_softmax_topk256_bf16(
                     lctx.aurex(), static_cast<const bf16*>(buf().router_scores.data()),
                     route_ids_out, route_wts_out, count, top_k, true)
               : ops::router_softmax_topk_device(
                     lctx, static_cast<const bf16*>(buf().router_scores.data()), nullptr,
                     route_ids_out, route_wts_out,
                     count, cfg_.num_experts, top_k, true));
        if (s_profile && L == 0) {
            const auto t_after_topk = std::chrono::steady_clock::now();
            AILA_LOG_DEBUG(
                "[Q4E RouteSplit] count=%d topk_submit_us=%.1f classify_submit_us=0 (no epoch)",
                count,
                std::chrono::duration<double, std::micro>(t_after_topk - t_route_split).count());
        }
        hsplit_add(host_topk_submit_ms, t_topk);
        ls_sync_pt(lctx, "s_topk", L);
        // Layer split: the peer top-k kernel writes the shard-local host mirror
        // chosen above. Every consumer below (miss classification, expert map,
        // decoders) reads router_host_ids_/weights_, so publish it here once the
        // queue is drained instead of leaving the primary's stale rows in place.
        if (active_shard_ == 1 && peer_ctx_ != nullptr &&
            route_ids_out != router_host_ids_) {
            std::memcpy(router_host_ids_, route_ids_out, size_t(count) * top_k * sizeof(int));
            std::memcpy(router_host_weights_, route_wts_out, size_t(count) * top_k * sizeof(float));
        }
        dev_mark(kDevRouter);
        auto bind_actual_route = [&] {
            if (s_route_replay_count && count == 1 && L >= 0 && L < 64 &&
                expert_cache().IsAllocated()) {
                int cold = 0, cold_prev = 0, overlap = 0;
                for (int k = 0; k < top_k; ++k) {
                    const int e = router_host_ids_[k];
                    const bool is_cold = expert_cache().GetSlot(L, e) < 0;
                    bool in_prev = false;
                    if (s_route_prev_valid[L]) {
                        for (int j = 0; j < top_k; ++j) {
                            if (s_route_prev[L][j] == e) { in_prev = true; break; }
                        }
                    }
                    if (is_cold) ++cold;
                    if (in_prev) { ++overlap; if (is_cold) ++cold_prev; }
                }
                rr_slots += static_cast<uint64_t>(top_k);
                rr_cold += static_cast<uint64_t>(cold);
                rr_cold_prev += static_cast<uint64_t>(cold_prev);
                rr_overlap += static_cast<uint64_t>(overlap);
                for (int k = 0; k < top_k; ++k) s_route_prev[L][k] = router_host_ids_[k];
                s_route_prev_valid[L] = 1;
            }
        };
        auto wait_actual_route = [&] {
            const auto begin = prof_clock::now();
            if (L == 0 && expert_cache().HasPendingSwaps()) {
                expert_cache().CompletePendingSwaps();
            }
            static const bool s_peer_sync = aila::env::read_flag("AILA_Q4E_LS_PEER_SYNC", false);
            if (s_peer_sync && active_shard_ == 1) {
                AILA_LOG_INFO("[LSPeer] L=%d route submitted, draining", L);
                lctx.queue().wait_and_throw();
                AILA_LOG_INFO("[LSPeer] L=%d route drained ok", L);
            }
            actual_route_event.wait_and_throw();
            if (s_peer_sync && active_shard_ == 1) {
                AILA_LOG_INFO("[LSPeer] L=%d route event ok", L);
            }
            if (fused_x_stagein) {
                expert_executor().MarkComputeQueueSyncedAfterRoute();
            }
            bind_actual_route();
            const auto end = prof_clock::now();
            prof_router_sync_ms += prof_ms(begin, end);
        };

        // Shared expert only depends on x: submit it before waiting on route_event so the GPU runs it
        // concurrently while the host fills missed routed experts and sets up dispatch.
        static const bool s_route_before_shared = aila::env::read_flag("AILA_Q4E_ROUTE_BEFORE_SHARED", false);
        const bool route_early_cold =
            s_route_before_shared && s_cpu_route_early && count == 1 && !is_prefill &&
            !options.decode_verification && !decodeHcReferenceForTest_ &&
            cfg_.num_experts_per_tok <= 16 && expert_executor().cpu_overlap_enabled() &&
            expert_cache().IsAllocated() && host_arena_.NumLayers() > 0;
        auto after_route = [&] {
            wait_actual_route();
            if (stagein_after_route)
                expert_executor().StageResidentInput(buf().x.data_as<bf16>(), count,
                    mlp_hc_ev ? &*mlp_hc_ev : nullptr);
            if (!(s_cpu_route_early && count == 1 && !is_prefill &&
                  !options.decode_verification && !decodeHcReferenceForTest_ &&
                  cfg_.num_experts_per_tok <= 16 && expert_executor().cpu_overlap_enabled() &&
                  expert_cache().IsAllocated() && host_arena_.NumLayers() > 0)) return;
            int miss_n = 0;
            std::array<int, 16> miss_ids{}, miss_ranks{};
            for (int k = 0; k < top_k; ++k) {
                const int e = router_host_ids_[k];
                if (expert_cache().GetSlot(L, e) < 0) {
                    miss_ids[miss_n] = e;
                    miss_ranks[miss_n] = k;
                    ++miss_n;
                }
            }
            int cpu_n = 0;
            if (miss_n > 0)
                cpu_n = expert_executor().StartArenaCold(host_arena_, L, miss_ids.data(),
                    miss_ranks.data(), miss_n, fused_x_stagein ? nullptr : buf().x.data_as<bf16>());
            d1_stash_layer = L;
            d1_stash_cpu_count = cpu_n;
            for (int c = 0; c < cpu_n; ++c) {
                d1_stash_ids[c] = miss_ids[c];
                d1_stash_ranks[c] = miss_ranks[c];
            }
            d1_stash_valid = true;
        };
        if (route_early_cold) {
            complete_deferred_cpu_join();
            after_route();
        }

        const auto t_shared = hsplit_begin();
        ls_mark_file("m_shared_begin", L);
        try {
        if (!moe_front_fused)
            dense_rows(layer.shared_expert_gate, layer.shared_expert_gate_w, buf().x, buf().shared_gate_buf,
                       1, hidden_size_);
        ls_sync_pt(lctx, "s_sh_gate", L);
        if (count == 1 || ((verify_decode_kernels_ || verify_rows_alignment_) && count >= 2 && count <= 4)) {
            bool fused_ok = Bnb4BitLinear::try_forward_decode_gate_up_swiglu(
                lctx, layer.shared_gate_up_proj, buf().x, buf().shared_inter_buf, cfg_.shared_expert_intermediate_size, count);
            if (!fused_ok) {
                layer.shared_gate_up_proj.ForwardDecodeRows(lctx, linear_scratch_for(lctx), buf().x, buf().shared_gate_up_buf, count);
                ops::moe_silu_gate_up_mul_flat(lctx, static_cast<const bf16*>(buf().shared_gate_up_buf.data()),
                                               static_cast<bf16*>(buf().shared_inter_buf.data()), count, cfg_.shared_expert_intermediate_size);
            }
            layer.shared_down_proj.ForwardDecodeRows(lctx, linear_scratch_for(lctx), buf().shared_inter_buf, buf().shared_out_buf, count);
        } else if (verify_rows_alignment_) {
            for (int r = 0; r < count; ++r) {
                auto x_row = Tensor::view(lctx, buf().x.data_as<bf16>() + size_t(r) * hidden_size_, {1, hidden_size_});
                auto gu_row = Tensor::view(lctx, buf().shared_gate_up_buf.data_as<bf16>() + size_t(r) * cfg_.shared_expert_intermediate_size,
                                           {1, cfg_.shared_expert_intermediate_size});
                auto si_row = Tensor::view(lctx, buf().shared_inter_buf.data_as<bf16>() + size_t(r) * cfg_.shared_expert_intermediate_size,
                                           {1, cfg_.shared_expert_intermediate_size});
                auto so_row = Tensor::view(lctx, buf().shared_out_buf.data_as<bf16>() + size_t(r) * hidden_size_, {1, hidden_size_});
                bool fused_ok = Bnb4BitLinear::try_forward_decode_gate_up_swiglu(
                    lctx, layer.shared_gate_up_proj, x_row, si_row, cfg_.shared_expert_intermediate_size);
                if (!fused_ok) {
                    layer.shared_gate_up_proj.ForwardDecodeRows(lctx, linear_scratch_for(lctx), x_row, gu_row, 1);
                    ops::moe_silu_gate_up_mul_flat(lctx, static_cast<const bf16*>(gu_row.data()),
                                                   static_cast<bf16*>(si_row.data()), 1, cfg_.shared_expert_intermediate_size);
                }
                layer.shared_down_proj.ForwardDecodeRows(lctx, linear_scratch_for(lctx), si_row, so_row, 1);
            }
        } else {
            ls_mark_file("m_sh_gate_in", L);
            ls_mark_fmt(L, "shstate", (const void*)&lctx, (const void*)buf().x.data(), active_shard_);
            static const bool s_peer_sync_sh = aila::env::read_flag("AILA_Q4E_LS_PEER_SYNC", false);
            const bool peer_sync_sh = s_peer_sync_sh && active_shard_ == 1;
            project_prefill(layer.shared_gate_up_proj, buf().x, buf().shared_gate_up_buf, lctx);
            ls_sync_pt(lctx, "s_sh_gateUP", L);
            if (peer_sync_sh) { lctx.queue().wait_and_throw(); AILA_LOG_INFO("[LSPeer] L=%d shared gate/up ok", L); }
            ops::moe_silu_gate_up_mul_flat(lctx, static_cast<const bf16*>(buf().shared_gate_up_buf.data()),
                                           static_cast<bf16*>(buf().shared_inter_buf.data()), count, cfg_.shared_expert_intermediate_size);
            ls_sync_pt(lctx, "s_sh_silu", L);
            if (peer_sync_sh) { lctx.queue().wait_and_throw(); AILA_LOG_INFO("[LSPeer] L=%d shared silu ok", L); }
            project_prefill(layer.shared_down_proj, buf().shared_inter_buf, buf().shared_out_buf, lctx);
            ls_sync_pt(lctx, "s_sh_down", L);
            if (peer_sync_sh) { lctx.queue().wait_and_throw(); AILA_LOG_INFO("[LSPeer] L=%d shared down ok", L); }
        }
        } catch (const std::exception& ls_ex) {
            ls_mark_file((std::string("EXC_shared:") + ls_ex.what()).c_str(), L);
            throw;
        }
        hsplit_add(host_shared_submit_ms, t_shared);
        ls_mark_file("m_shared_end", L);
        ls_sync_pt(lctx, "s_shared", L);
        dev_mark(kDevShared);

        if (!route_early_cold) {
            complete_deferred_cpu_join();
            after_route();
            ls_mark_file("m_after_route", L);
        }
        if (ls_probe_layer && aila::env::read_flag("AILA_Q4E_GDN_TRACE", false)) {
            lctx.queue().wait_and_throw();
            AILA_LOG_INFO("[L0Trace] L=%d pre-route sync ok", L);
        }
        if (ls_probe_layer && aila::env::read_flag("AILA_Q4E_GDN_TRACE", false)) {
            AILA_LOG_INFO("[L0Trace] L=%d route ok", L);
        }
        if (layer_split_at_ > 0 && count <= 1 && L == layer_split_at_ &&
            aila::env::read_flag("AILA_Q4E_LS_STAGE_SYNC", false)) {
            auto own2 = [&](const void* p) -> int {
                if (p == nullptr) return -1;
                try {
                    auto& q0 = ctx.queue();
                    auto d = sycl::get_pointer_device(const_cast<void*>(p), q0.get_context());
                    if (d == q0.get_device()) return 1;
                    if (peer_ctx_ != nullptr) {
                        auto& q1 = peer_ctx_->queue();
                        if (d == q1.get_device()) return 2;
                    }
                    return 0;
                } catch (...) { return 0; }
            };
            FILE* f = nullptr;
            if (fopen_s(&f, "C:\\Aila\\tmp\\lsmark.txt", "a") == 0 && f != nullptr) {
                std::fprintf(f,
                    "DecOwn t=%d x=%d y=%d h4=%d mh=%d mda=%d sho=%d shg=%d rs=%d | rd=%d rw=%d vd=%d vw=%d | emap=%d erank=%d eslot=%d tiles=%d bw=%d xp=%d | conv=%d\n",
                    count, own2(buf().x.data()), own2(buf().y.data()), own2(buf().hidden4.data()),
                    own2(buf().moe_h.data()), own2(buf().moe_down_acc.data()),
                    own2(buf().shared_out_buf.data()), own2(buf().shared_gate_buf.data()),
                    own2(buf().router_scores.data()),
                    own2(resident_down_.data()), own2(resident_weights_.data()),
                    own2(verify_down_.valid() ? verify_down_.data() : nullptr),
                    own2(verify_weights_.valid() ? verify_weights_.data() : nullptr),
                    own2(expert_map_token_dev_), own2(expert_map_rank_dev_), own2(expert_map_slot_dev_),
                    own2(expert_tiles_dev_.data()), own2(batch_weights_dev_),
                    own2(xmx_plan_dev_[0]),
                    own2(cache.linear_conv_state.valid() ? cache.linear_conv_state.data() : nullptr));
                std::fflush(f);
                if (int fd = _fileno(f); fd >= 0) _commit(fd);
                std::fclose(f);
            }
        }
        ls_mark_file("pre_ls_drain", L);
        if (layer_split_at_ > 0) {
            static const bool s_ls_stage_sync =
                aila::env::read_flag("AILA_Q4E_LS_STAGE_SYNC", false);
            if (s_ls_stage_sync) {
                lctx.queue().wait_and_throw();
                AILA_LOG_INFO("[LSSync] L=%d attn+router done", L);
                ls_mark_file("post_ls_drain", L);
            }
        }
        stage(kStageRouter);
        ls_seg_wait(lctx, L, "route", ls_layer_t0);
        if (expert_cache().IsAllocated()) {
            const uint64_t misses_before_moe = static_cast<uint64_t>(expert_cache().Stats().cache_misses);
            if (count > 4) {
                ls_mark_file("m_exp_begin", L);
                if (aila::env::read_flag("AILA_Q4E_LS_STAGE_SYNC", false)) {
                    auto own = [&](const void* p) -> int {
                        if (p == nullptr) return -1;
                        try {
                            auto& q = lctx.queue();
                            return sycl::get_pointer_device(const_cast<void*>(p), q.get_context()) == q.get_device() ? 1 : 0;
                        } catch (...) { return 0; }
                    };
                    FILE* f = nullptr;
                    if (fopen_s(&f, "C:\\Aila\\tmp\\lsmark.txt", "a") == 0 && f != nullptr) {
                        std::fprintf(f, "ExPtr emap=%d tiles=%d bw=%d plan0=%d x=%d y=%d h4=%d\\n",
                                     own(expert_map_token_dev_), own(expert_tiles_dev_.data()),
                                     own(batch_weights_dev_), own(xmx_plan_dev_[0]),
                                     own(buf().x.data()), own(buf().y.data()), own(buf().hidden4.data()));
                        std::fflush(f);
                        std::fclose(f);
                    }
                }
                RunAdaptivePrefill(lctx, L, s_fuse_shared, count);
                ls_mark_file("m_exp_end", L);
                ls_seg_wait(lctx, L, "exp", ls_layer_t0);
            } else {
                ls_mark_file("m_resident_begin", L);
                RunResidentDecode(lctx, L, s_fuse_shared, count, options.decode_verification);
                ls_mark_file("m_resident_end", L);
            }
            if (ls_probe_layer && aila::env::read_flag("AILA_Q4E_GDN_TRACE", false)) {
                AILA_LOG_INFO("[L0Trace] L=%d experts ok misses=%llu slots=%d", L,
                              static_cast<unsigned long long>(
                                  expert_cache().Stats().cache_misses),
                              expert_cache().NumGpuSlots());
            }
            const uint64_t misses_after_moe = static_cast<uint64_t>(expert_cache().Stats().cache_misses);
            if (misses_after_moe > misses_before_moe) {
                session.consecutive_no_miss_layers_ = 0;
            } else {
                session.consecutive_no_miss_layers_++;
            }
        } else {
            throw std::runtime_error("Qwen4Exp: adaptive expert cache is not allocated.");
        }
        stage(kStageExperts);
        dev_mark(kDevExperts);
        ls_sync_pt(lctx, "s_experts", L);
        if (layer_split_at_ > 0) {
            static const bool s_ls_stage_sync2 =
                aila::env::read_flag("AILA_Q4E_LS_STAGE_SYNC", false);
            if (s_ls_stage_sync2) {
                lctx.queue().wait_and_throw();
                AILA_LOG_INFO("[LSSync] L=%d experts done", L);
            }
        }
        if (ls_verbose()) AILA_LOG_INFO("[LSB4] L=%d experts done", L);
        ls_mark_file("post_experts", L);

        const auto t_shared_add = hsplit_begin();
        if (!s_fuse_shared) {
            add_shared_expert_to_y(lctx, buf().y, buf().shared_out_buf, buf().shared_gate_buf,
                                   count, hidden_size_);
        }
        ls_mark_file("post_shared_add", L);
        hsplit_add(host_shared_add_ms, t_shared_add);

        // 2.6. MLP Residual Add
        const auto t_hc_inject = hsplit_begin();
        if (decode_pending_mlp) {
            pending_mlp.Defer();
            // Per-layer observers and serial stage profiling require a complete
            // hidden stack here. Ordinary decode consumes it in the next norm.
            if (!s_dump_dir.empty() || s_stages) pending_mlp.Materialize();
        } else {
            ops::hc_inject_add(lctx, static_cast<bf16*>(buf().hidden4.data()),
                               static_cast<const bf16*>(buf().y.data()),
                               static_cast<const float*>(buf().hc_inject_f32.data()),
                               count, hidden_size_, 4);
        }
        ls_mark_file("post_hc_inject", L);
        hsplit_add(host_hc_inject_ms, t_hc_inject);
        stage(kStageShared);
        dev_mark(kDevResid);
        ls_mark_file("post_devmark", L);

        if (!s_dump_dir.empty()) {
            std::string dump_path = s_dump_dir + "/layer_" + std::to_string(L) + ".bin";
            dump_hidden_row(lctx, dump_path, buf().hidden4, count - 1, 4 * hidden_size_);
        }
        if (layer_split_live) {
            // Bring-up probe: per-layer device drains keep the peer queue at most
            // one layer ahead, which serializes the two shards. Off by default so
            // chunk k's L20-39 can still be running while chunk k+1's L0-19 is
            // submitted (the two-stage pipeline).
            static const bool s_ls_layer_sync =
                aila::env::read_flag("AILA_Q4E_LS_LAYER_SYNC", false);
            if (s_ls_layer_sync) {
                ls_mark_file("pre_layer_sync", L);
                lctx.synchronize();
                ls_seg_wait(lctx, L, "tail", ls_layer_t0);
                // Honest per-layer wall: sync at every layer boundary means the
                // delta is this layer's own cost, not queue backlog.
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - ls_layer_t0).count();
                FILE* lf = nullptr;
                if (fopen_s(&lf, "C:\\Aila\\tmp\\ls_layer.txt", "a") == 0 && lf != nullptr) {
                    std::fprintf(lf, "count=%d start=%d shard=%d L=%d ms=%.1f\n",
                                 count, start_pos, active_shard_, L, ms);
                    std::fflush(lf);
                    std::fclose(lf);
                }
                ls_mark_file("post_layer_sync", L);
                if (ls_verbose()) AILA_LOG_INFO("[LayerSplit] L=%d shard=%d count=%d ok", L, active_shard_, count);
            }
        }
        // Layer-by-layer equivalence dump (opt-in via AILA_Q4E_LS_STAGE_SYNC):
        // dump the last row of every multi-token pass; later chunks overwrite earlier
        // ones, so the files hold the final prefill positions for single-card and
        // layer-split runs and can be diffed to the first divergent layer.
        static int s_row_dump_layers = 0;
        if (count > 1 && aila::env::read_flag("AILA_Q4E_LS_STAGE_SYNC", false)) {
            ++s_row_dump_layers;
            const int row = count - 1;
            try {
                lctx.queue().wait_and_throw();
                char path[96];
                std::snprintf(path, sizeof(path), "C:\\Aila\\tmp\\hd_L%02d.bin", L);
                dump_hidden_row(lctx, path, buf().hidden4, row, hc_hidden_stride);
                std::snprintf(path, sizeof(path), "C:\\Aila\\tmp\\xr_L%02d.bin", L);
                dump_hidden_row(lctx, path, buf().x, row, hidden_size_);
                std::snprintf(path, sizeof(path), "C:\\Aila\\tmp\\yr_L%02d.bin", L);
                dump_hidden_row(lctx, path, buf().y, row, hidden_size_);
                if (L == 20) {
                    auto& lc = session.layerCaches_[static_cast<size_t>(L)];                    auto dump_raw = [&](const char* name, const void* src, size_t bytes) {
                        std::vector<char> hb(bytes);
                        lctx.memcpy_d2h(hb.data(), src, bytes);
                        std::ofstream os(std::string("C:\\Aila\\tmp\\") + name + ".bin", std::ios::binary);
                        if (os) os.write(hb.data(), static_cast<std::streamsize>(bytes));
                    };
                    if (lc.linear_state.valid()) dump_raw("st20", lc.linear_state.data(), lc.linear_state.size_bytes());
                    if (lc.linear_conv_state.valid()) dump_raw("cv20", lc.linear_conv_state.data(), lc.linear_conv_state.size_bytes());
                    std::snprintf(path, sizeof(path), "C:\\Aila\\tmp\\ao_L%02d.bin", L);
                    dump_hidden_row(lctx, path, buf().attn_out, row, linear_kv_dim_);
                }
                if (L == cfg_.num_hidden_layers - 1) {
                    AILA_LOG_INFO("[RowDump] count=%d start=%d shard=%d layers=%d", count, start_pos, active_shard_, s_row_dump_layers);
                }
            } catch (...) {}
        }
    }

    if (layer_split_live && active_shard_ == 1 && !ls_peer_role_) {
        // Only the last chunk of a prefill consumes the peer's activation. A
        // chunk that still has tokens behind it leaves its hidden state on the
        // peer device on purpose: L0-19 of the next chunk never reads it, so the
        // peer queue can keep crunching chunk k while the primary starts k+1.
        // Draining here would put the two shards back in lockstep and cost the
        // whole overlap (measured: 366s vs 302s single-card at 512K).
        const bool need_peer_hidden = options.need_logits || options.prefill_remaining <= 0;
        if (need_peer_hidden) {
            ctx.synchronize();
            const size_t hc_bytes = size_t(count) * hc_hidden_stride * sizeof(bf16);
            TpGroup::active()->peer_to_primary(bufs_[1].hidden4.data(), bufs_[0].hidden4.data(), hc_bytes);
        }
        if (ls_phase != 2) {
            active_shard_ = 0;
            active_cache_ = 0;
            swap_shard_scratch();
            hidden4_ptr = static_cast<bf16*>(buf().hidden4.data());
        }
        if (ls_verbose()) AILA_LOG_INFO("[LayerSplit] prefill returned to primary copied=%d bytes=%zu",
                      need_peer_hidden ? 1 : 0, size_t(count) * hc_hidden_stride * sizeof(bf16));
    }
    if (ls_phase == 1) {
        // Pipeline stage 1: the primary half stops at the split and publishes its
        // activation into the peer slot. Everything downstream (LM head, snapshot,
        // adaptive swap of the last chunk) belongs to the in-line final chunk.
        complete_deferred_cpu_join();
        pending_mlp.Materialize();
        ctx.synchronize();
        // Single-slot handoff: the peer slot may only be overwritten once the
        // previous chunk's peer half has consumed it. Waiting here (not before
        // the layers) is what keeps the two halves concurrent: the peer had the
        // whole primary half to finish.
        const size_t hc_half_bytes = size_t(count) * hc_hidden_stride * sizeof(bf16);
        if (ls_mailbox_ && !ls_peer_role_) {
            // Cross-process: publish into the shared section. The next process
            // runs its own layers there, so nothing is copied into a peer device.
            if (!ls_mb_post_block(ctx, bufs_[0].hidden4.data(), count, start_pos,
                                  options.ls_mb_reply)) {
                throw std::runtime_error("layer-split mailbox post failed");
            }
        } else {
            peer_thread_wait_idle();
            TpGroup::active()->begin_primary_to_peer(
                bufs_[0].hidden4.data(), bufs_[1].hidden4.data(), hc_half_bytes);
        }
        if (s_ls_pipe_stats) {
            ls_primary_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - ls_pipe_t0).count();
        }
        AILA_LOG_INFO("[LSPipe] stage1 pos=%d count=%d bytes=%zu", start_pos, count, hc_half_bytes);
    }
    if (s_route_replay_count && count > 1) s_route_prev_valid.fill(0);
    if (s_route_replay_count && count == 1 && rr_slots > 0) {
        AILA_LOG_INFO("[Q4E RouteReplay] pos=%d slots=%llu overlap=%llu cold=%llu cold_from_prev=%llu overlap_rate=%.3f cold_cover=%.3f",
            start_pos, (unsigned long long)rr_slots, (unsigned long long)rr_overlap,
            (unsigned long long)rr_cold, (unsigned long long)rr_cold_prev,
            rr_slots ? double(rr_overlap) / double(rr_slots) : 0.0,
            rr_cold ? double(rr_cold_prev) / double(rr_cold) : 0.0);
    }

    bool run_adaptive_swap_now = false;
    int adaptive_max_swaps = 4;
    const bool end_of_prefill = is_prefill && (options.need_logits || (options.prefill_remaining == 1 && options.next_prefill_count == 1)) && count > 4;
    if (expert_cache().IsAllocated() && cold_epoch_enabled_) {
        static const int s_adaptive_swap_freq = aila::env::read_int_raw("AILA_Q4E_ADAPTIVE_SWAP_FREQ", 8);
        static const int s_max_swaps = aila::env::read_int_raw("AILA_Q4E_MAX_SWAPS", 4);
        static const int s_swap_min_pos = aila::env::read_int_raw("AILA_Q4E_ADAPTIVE_SWAP_MIN_POS", 48);
        adaptive_max_swaps = s_max_swaps;
        if (end_of_prefill) {
            run_adaptive_swap_now = true;
            adaptive_max_swaps = std::min(16, std::max(s_max_swaps, 16));
        } else if (!interior && (count == 1 || options.decode_verification) &&
                   s_adaptive_swap_freq > 0 && cached_len >= s_swap_min_pos) {
            if (count == 1) {
                if (cached_len % s_adaptive_swap_freq == 0) {
                    run_adaptive_swap_now = true;
                }
            } else {
                static int s_last_swap_bucket = -1;
                const int prev_bucket = start_pos / s_adaptive_swap_freq;
                const int curr_bucket = cached_len / s_adaptive_swap_freq;
                if (curr_bucket < s_last_swap_bucket) {
                    s_last_swap_bucket = -1;
                }
                if (curr_bucket > prev_bucket && curr_bucket != s_last_swap_bucket) {
                    s_last_swap_bucket = curr_bucket;
                    run_adaptive_swap_now = true;
                }
            }
        }
    }
    if ((run_adaptive_swap_now && !defer_adaptive_swap_to_caller_) || !options.need_logits || !s_dump_dir.empty()) {
        complete_deferred_cpu_join();
    }
    if (run_adaptive_swap_now) {
        if (defer_adaptive_swap_to_caller_) {
            pending_adaptive_swap_ = true;
            pending_adaptive_max_swaps_ = adaptive_max_swaps;
        } else {
            static const int s_max_per_layer = std::max(1, aila::env::read_int_raw("AILA_Q4E_MAX_SWAPS_PER_LAYER", 2));
            auto swap_plans = expert_cache().PlanSwaps(s_max_per_layer, adaptive_max_swaps);
            if (!swap_plans.empty()) {
                sycl::queue& dma_q = copy_q_ ? *copy_q_ : ctx.queue();
                if (copy_q_) {
                    expert_cache().BeginSwapsAsync(host_arena_, dma_q, swap_plans, direct_arena_stage_);
                    if (!s_dump_dir.empty()) expert_cache().CompletePendingSwaps();
                } else {
                    expert_cache().ExecuteSwapsAsync(host_arena_, dma_q, swap_plans, direct_arena_stage_);
                }
            }
            static const bool s_adaptive_swap_decay =
                aila::env::read_flag("AILA_Q4E_ADAPTIVE_SWAP_DECAY", true);
            if (s_adaptive_swap_decay) {
                expert_cache().Decay(end_of_prefill ? 0.50f : 0.85f);
            }
        }
    }

    if (options.need_logits) {
        // 3. Final Hyper-Connection Mixer
        if (pending_mlp.pending)
            RunHyperConnectionCombined(ctx, mixer_, count, false, nullptr, nullptr, &pending_mlp);
        else
            RunHyperConnection(ctx, mixer_, count, false);

        if (!s_dump_dir.empty()) {
            std::string mixer_path = s_dump_dir + "/mixer.bin";
            dump_hidden_row(ctx, mixer_path, buf().x, count - 1, hidden_size_);
        }
        if (aila::env::read_flag("AILA_Q4E_LS_STAGE_SYNC", false) && count > 1) {
            try {
                ctx.queue().wait_and_throw();
                dump_hidden_row(ctx, "C:\\Aila\\tmp\\mx_last.bin", buf().x, count - 1, hidden_size_);
            } catch (...) {}
        }

        // 4. LM Head (Compute for last token)
        if (lastTokenOnly) {
            const bf16* last_x = static_cast<const bf16*>(buf().x.data()) + static_cast<size_t>(count - 1) * hidden_size_;
            Tensor x_last_view = Tensor::view(ctx, const_cast<bf16*>(last_x), {1, hidden_size_});
            (void)ForwardLmHead(ctx, x_last_view, buf().logits, 1);
            lastTokenLogits_ = Tensor::view(ctx, buf().logits.data(), {1, static_cast<int64_t>(cfg_.vocab_size)}, buf().logits.dtype());
        } else {
            if (buf().logits.shape(0) < count) {
                buf().logits = Tensor::allocate(ctx, {count, cfg_.vocab_size}, aila::DType::bf16);
            }
            (void)ForwardLmHead(ctx, buf().x, buf().logits, count);
            lastTokenLogits_ = Tensor::view(ctx, buf().logits.data(), {count, static_cast<int64_t>(cfg_.vocab_size)}, buf().logits.dtype());
        }

        complete_deferred_cpu_join();
        stage(kStageHead);
        dev_mark(kDevHead);

        if (!s_dump_dir.empty()) {
            std::string logits_path = s_dump_dir + "/logits.bin";
            dump_hidden_row(ctx, logits_path, buf().logits, 0, cfg_.vocab_size);
        }
        if (aila::env::read_flag("AILA_Q4E_LS_STAGE_SYNC", false) && count > 1) {
            try {
                ctx.queue().wait_and_throw();
                const int row = lastTokenOnly ? 0 : (count - 1);
                dump_hidden_row(ctx, "C:\\Aila\\tmp\\lg_last.bin", buf().logits, row, cfg_.vocab_size);
            } catch (...) {}
        }
    }
    complete_deferred_cpu_join();

    // No-logits forwards must also leave a materialized stack before snapshot,
    // state publication or return. This is a no-op after the final mixer.
    pending_mlp.Materialize();
    if (!options.decode_verification && !is_prefill && count > 1 && count <= 4) {
        CommitStreamedIndexerTail(ctx, session, start_pos, start_pos + count);
    }
    if (moe_compact_tile_ && count > 4 && ls_phase != 2) {
        int invalid=0;ctx.memcpy_d2h(&invalid,buf().moe_compact_invalid.data(),sizeof(invalid));
        if(invalid)throw std::runtime_error("Compact MoE Q36 contribution is nonfinite or exceeds 2^20; window not committed");
    }
    if (interior) {
        const int position = start_pos + checkpoint_after;
        const int ratio = std::max(1, cfg_.indexer_compress_ratio);
        for (size_t i = 0; i < layers_.size(); ++i) {
            if (!layers_[i].is_linear) {
                interior->layers[i].num_compressed_blocks =
                    std::min(session.layerCaches_[i].num_compressed_blocks, position / ratio);
            }
        }
        ctx.synchronize();
        interior->length = position;
    }
    if (options.snapshot_policy == SnapshotPolicy::ReusablePrefix) {
        static const bool s_skip_redundant_end_snapshot =
            aila::env::read_flag("AILA_Q4E_SKIP_REDUNDANT_END_SNAPSHOT", true);
        static const bool s_decode_stride_snapshot =
            aila::env::read_flag("AILA_Q4E_DECODE_STRIDE_SNAPSHOT", false);
        const bool is_unforced_decode_step =
            (count == 1 && !options.capture_snapshot && options.prefill_remaining < 0);
        if ((!is_unforced_decode_step || s_decode_stride_snapshot) &&
            !(s_skip_redundant_end_snapshot && interior != nullptr && count > 64 && !options.capture_snapshot)) {
            CaptureSnapshot(ctx, session, cached_len, count, options.capture_snapshot);
        }
    }
    if (ls_phase != 2) session.currentLength_ = cached_len;
    ls_mark_file("epi_after_len", count > 0 ? cfg_.num_hidden_layers - 1 : -1);
    if (s_ls_pipe_stats && layer_split_at_ > 0) {
        const double ls_total_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - ls_pipe_t0).count();
        // The server's log pump drops lines under load, so pipeline timings go to
        // their own file where every chunk is guaranteed to land.
        if (FILE* f = nullptr; fopen_s(&f, "C:\\Aila\\tmp\\ls_pipe.txt", "a") == 0 && f) {
            std::fprintf(f, "pos=%d count=%d primary_ms=%.1f peer_ms=%.1f total_ms=%.1f\n",
                         start_pos, count, ls_primary_ms,
                         ls_primary_ms >= 0.0 ? ls_total_ms - ls_primary_ms : -1.0, ls_total_ms);
            std::fflush(f);
            if (int fd = _fileno(f); fd >= 0) _commit(fd);
            std::fclose(f);
        }
    }
    if (options.prefill_remaining == 0 && !options.defer_decode_trim) {
        TrimDecodeRuntimeBuffers(ctx);
        MaybeGrowKvStreamAfterPrefill(ctx, session, false);
        kv_post_prefill_done_ = true;
    }

    if (expert_histogram_enabled_ && count > 1) {
        for (int b = 0; b < 6; ++b) {
            const auto& bin = expert_histogram_[b];
            AILA_LOG_INFO("[Q4E ExpertHistogram] cumulative bucket=%d requests=%llu acts=%llu hits=%llu misses=%llu",
                b, static_cast<unsigned long long>(bin[0]), static_cast<unsigned long long>(bin[1]),
                static_cast<unsigned long long>(bin[2]), static_cast<unsigned long long>(bin[3]));
        }
        AILA_LOG_INFO("[Q4E GroupedXMX] cumulative tiles=%llu acts=%llu",
            static_cast<unsigned long long>(grouped_xmx_tiles_), static_cast<unsigned long long>(grouped_xmx_acts_));
    }
    if (dev_trace && !dev_marks.empty()) {
        dev_marks.back().ev.wait_and_throw();
        for (size_t i = 1; i < dev_marks.size(); ++i) {
            const auto t_prev = dev_marks[i - 1].ev.get_profiling_info<sycl::info::event_profiling::command_end>();
            const auto t_cur = dev_marks[i].ev.get_profiling_info<sycl::info::event_profiling::command_start>();
            if (t_cur > t_prev) dev_ms[dev_marks[i].bucket] += static_cast<double>(t_cur - t_prev) * 1e-6;
        }
    }
    if (s_work_summary) {
        const auto& a = expert_cache().Stats();
        const auto& c = expert_executor().stats();
        // These are coordinator/CPU intervals, never an additive GPU profile.
        // This summary itself adds no queue wait; the dev_events arm above is
        // the only gated synchronization.
        const double submitted_ms_now = prof_ms(prof_t0, prof_clock::now());
        const double stage_sum_ms = stage_ms[kStagePle] + stage_ms[kStageHc] + stage_ms[kStageLinearAttn] +
            stage_ms[kStageFullAttn] + stage_ms[kStageRouter] + stage_ms[kStageExperts] +
            stage_ms[kStageShared] + stage_ms[kStageHead];
        const double router_other_ms = std::max(0.0, stage_ms[kStageRouter] - prof_router_sync_ms -
            host_moe_front_ms - host_topk_submit_ms - host_shared_submit_ms);
        const double shared_other_ms = std::max(0.0, stage_ms[kStageShared] - host_shared_add_ms - host_hc_inject_ms);
        // HC submit split (AILA_Q4E_HC_SUBMIT_TIMING): steady_clock deltas
        // around the HC decode submit calls, windowed to this forward. All
        // zeros when the gate is off (the ops never read a clock then).
        const ops::HcSubmitTiming hc_submit = ops::HcSubmitTimingTakeWindow();
        auto hc_sub_us = [](const ops::HcSubmitTimingStage& s) {
            return static_cast<double>(s.total_ns) * 1e-3;
        };
        auto hc_sub_min_us = [](const ops::HcSubmitTimingStage& s) {
            return static_cast<double>(s.min_ns) * 1e-3;
        };
        auto hc_sub_max_us = [](const ops::HcSubmitTimingStage& s) {
            return static_cast<double>(s.max_ns) * 1e-3;
        };
        // Per-gap-bucket mean HC submit cost: the mean of the submits whose
        // preceding inter-submit gap fell into the bucket (0 with no samples).
        auto hc_gap_mean_us = [](const ops::HcGapBucket& b) {
            return b.count ? static_cast<double>(b.submit_total_ns) /
                                 static_cast<double>(b.count) * 1e-3
                           : 0.0;
        };
        // Staging DMA shape for this forward. `copies` is the number of H2D calls
        // the direct-arena path actually issued after collapsing runs of adjacent
        // arena slots, so staged/copies is the average experts per transfer.
        if (aila::env::read_flag("AILA_Q4E_PREFILL_EXPERT_TIMING", false)) {
            const uint64_t staged_now = a.cold_experts_staged - adaptive_stats0.cold_experts_staged;
            const uint64_t copies_now = a.staging_copies_merged - adaptive_stats0.staging_copies_merged;
            AILA_LOG_INFO("[Q4E StageShape] pos=%d count=%d staged=%llu copies=%llu "
                          "experts_per_copy=%.2f mb=%.1f banks=%d slots=%d",
                          start_pos, count, (unsigned long long)staged_now,
                          (unsigned long long)copies_now,
                          copies_now ? static_cast<double>(staged_now) /
                                           static_cast<double>(copies_now)
                                     : 0.0,
                          (a.cold_bytes_transferred - adaptive_stats0.cold_bytes_transferred) /
                              1048576.0,
                          expert_cache().StagingBanks(),
                          expert_cache().StagingSlotsPerBuffer());
        }
        // The HC submit/gap block leads the message: the line is truncated at
        // ~1025 chars, and hc_submit_down/up n/min/max must survive the cut.
        AILA_LOG_INFO("[Q4E AdaptiveWork] pos=%d count=%d ple_reused=%d "
            "hc_submit_norm_us=%.3f hc_submit_norm_n=%llu hc_submit_norm_min_us=%.3f hc_submit_norm_max_us=%.3f "
            "hc_submit_normfb_us=%.3f hc_submit_normfb_n=%llu hc_submit_normfb_min_us=%.3f hc_submit_normfb_max_us=%.3f "
            "hc_submit_down_us=%.3f hc_submit_down_n=%llu hc_submit_down_min_us=%.3f hc_submit_down_max_us=%.3f "
            "hc_submit_up_us=%.3f hc_submit_up_n=%llu hc_submit_up_min_us=%.3f hc_submit_up_max_us=%.3f "
            "hc_gap_b0_n=%llu hc_gap_b0_us=%.3f hc_gap_b1_n=%llu hc_gap_b1_us=%.3f "
            "hc_gap_b2_n=%llu hc_gap_b2_us=%.3f hc_gap_b3_n=%llu hc_gap_b3_us=%.3f hc_gap_max_us=%.3f "
            "submitted_ms=%.3f router_wait_ms=%.3f "
            "ple_host_ms=%.3f hc_host_ms=%.3f linear_host_ms=%.3f full_host_ms=%.3f "
            "experts_host_ms=%.3f head_host_ms=%.3f fill_ms=%.3f bank_wait_ms=%.3f swap_ms=%.3f "
            "cpu_compute_ms=%.3f cpu_join_ms=%.3f cpu_tasks=%llu hits=%llu misses=%llu staged=%llu h2d_mb=%.3f "
            "moe_front_ms=%.3f topk_submit_ms=%.3f shared_submit_ms=%.3f shared_add_ms=%.3f hc_inject_ms=%.3f "
            "router_other_ms=%.3f shared_other_ms=%.3f tail_ms=%.3f dev_events=%d "
            "misc_dev_ms=%.3f hc_dev_ms=%.3f linear_dev_ms=%.3f full_dev_ms=%.3f router_dev_ms=%.3f "
            "shared_dev_ms=%.3f experts_dev_ms=%.3f resid_dev_ms=%.3f head_dev_ms=%.3f "
            "inter_dev_ms=%.3f ple_dev_ms=%.3f stagein_dev_ms=%.3f prerouter_dev_ms=%.3f",
            start_pos,count,int(reuse_ple),
            hc_sub_us(hc_submit.norm_pending), (unsigned long long)hc_submit.norm_pending.count,
            hc_sub_min_us(hc_submit.norm_pending), hc_sub_max_us(hc_submit.norm_pending),
            hc_sub_us(hc_submit.norm_fallback), (unsigned long long)hc_submit.norm_fallback.count,
            hc_sub_min_us(hc_submit.norm_fallback), hc_sub_max_us(hc_submit.norm_fallback),
            hc_sub_us(hc_submit.down), (unsigned long long)hc_submit.down.count,
            hc_sub_min_us(hc_submit.down), hc_sub_max_us(hc_submit.down),
            hc_sub_us(hc_submit.up), (unsigned long long)hc_submit.up.count,
            hc_sub_min_us(hc_submit.up), hc_sub_max_us(hc_submit.up),
            (unsigned long long)hc_submit.gap_b0.count, hc_gap_mean_us(hc_submit.gap_b0),
            (unsigned long long)hc_submit.gap_b1.count, hc_gap_mean_us(hc_submit.gap_b1),
            (unsigned long long)hc_submit.gap_b2.count, hc_gap_mean_us(hc_submit.gap_b2),
            (unsigned long long)hc_submit.gap_b3.count, hc_gap_mean_us(hc_submit.gap_b3),
            static_cast<double>(hc_submit.gap_max_ns) * 1e-3,
            submitted_ms_now,prof_router_sync_ms,
            stage_ms[kStagePle],stage_ms[kStageHc],stage_ms[kStageLinearAttn],stage_ms[kStageFullAttn],
            stage_ms[kStageExperts],stage_ms[kStageHead],
            (a.staging_fill_ns-adaptive_stats0.staging_fill_ns)*1e-6,
            (a.staging_wait_ns-adaptive_stats0.staging_wait_ns)*1e-6,
            (a.swap_host_ns-adaptive_stats0.swap_host_ns)*1e-6,
            (c.cpu_compute_ns-cold_stats0.cpu_compute_ns)*1e-6,
            (c.cpu_join_wait_ns-cold_stats0.cpu_join_wait_ns)*1e-6,
            (unsigned long long)(c.cpu_tasks_completed-cold_stats0.cpu_tasks_completed),
            (unsigned long long)(a.cache_hits-adaptive_stats0.cache_hits),
            (unsigned long long)(a.cache_misses-adaptive_stats0.cache_misses),
            (unsigned long long)(a.cold_experts_staged-adaptive_stats0.cold_experts_staged),
            (a.cold_bytes_transferred-adaptive_stats0.cold_bytes_transferred)/1048576.0,
            host_moe_front_ms, host_topk_submit_ms, host_shared_submit_ms, host_shared_add_ms, host_hc_inject_ms,
            router_other_ms, shared_other_ms, submitted_ms_now - stage_sum_ms, int(dev_trace),
            dev_ms[kDevMisc], dev_ms[kDevHc], dev_ms[kDevLinear], dev_ms[kDevFull], dev_ms[kDevRouter],
            dev_ms[kDevShared], dev_ms[kDevExperts], dev_ms[kDevResid], dev_ms[kDevHead],
            dev_ms[kDevInter], dev_ms[kDevPle], dev_ms[kDevStageIn], dev_ms[kDevPreRouter]);
        // The [Q4E AdaptiveWork] line overflows the logger's ~1025-char cap and
        // gets dropped. Mirror the fields that matter for the shard pipeline
        // into a compact side file so layer-split CPU/GPU split is measurable.
        if (FILE* f = nullptr; fopen_s(&f, "C:\\Aila\\tmp\\ls_work.txt", "a") == 0 && f != nullptr) {
            std::fprintf(f,
                "pos=%d count=%d shard=%d submitted_ms=%.3f stage_sum_ms=%.3f "
                "moe_front=%.3f topk=%.3f shared=%.3f shared_add=%.3f hc_inject=%.3f "
                "router_other=%.3f shared_other=%.3f "
                "staging_fill=%.3f staging_wait=%.3f cpu_compute=%.3f cpu_join=%.3f "
                "stage[ple=%.1f hc=%.1f lin=%.1f full=%.1f router=%.1f experts=%.1f shared=%.1f head=%.1f]\n",
                start_pos, count, active_shard_, submitted_ms_now, stage_sum_ms,
                host_moe_front_ms, host_topk_submit_ms, host_shared_submit_ms,
                host_shared_add_ms, host_hc_inject_ms,
                router_other_ms, shared_other_ms,
                (a.staging_fill_ns - adaptive_stats0.staging_fill_ns) * 1e-6,
                (a.staging_wait_ns - adaptive_stats0.staging_wait_ns) * 1e-6,
                (c.cpu_compute_ns - cold_stats0.cpu_compute_ns) * 1e-6,
                (c.cpu_join_wait_ns - cold_stats0.cpu_join_wait_ns) * 1e-6,
                stage_ms[kStagePle], stage_ms[kStageHc], stage_ms[kStageLinearAttn],
                stage_ms[kStageFullAttn], stage_ms[kStageRouter], stage_ms[kStageExperts],
                stage_ms[kStageShared], stage_ms[kStageHead]);
            std::fflush(f);
            std::fclose(f);
        }
        // Dedicated HC submit/gap line, printed only with
        // AILA_Q4E_HC_SUBMIT_TIMING=1. It is short enough that none of its
        // fields can be cut by the logger's ~1025 char cap; the same values
        // also lead the [Q4E AdaptiveWork] line above.
        static const bool s_hc_submit_line =
            aila::env::read_int_raw("AILA_Q4E_HC_SUBMIT_TIMING", 0) != 0;
        if (s_hc_submit_line) {
            AILA_LOG_INFO("[Q4E HcSubmit] pos=%d count=%d hc_host_ms=%.3f "
                "hc_submit_norm_us=%.3f hc_submit_norm_n=%llu hc_submit_norm_min_us=%.3f hc_submit_norm_max_us=%.3f "
                "hc_submit_normfb_us=%.3f hc_submit_normfb_n=%llu hc_submit_normfb_min_us=%.3f hc_submit_normfb_max_us=%.3f "
                "hc_submit_down_us=%.3f hc_submit_down_n=%llu hc_submit_down_min_us=%.3f hc_submit_down_max_us=%.3f "
                "hc_submit_up_us=%.3f hc_submit_up_n=%llu hc_submit_up_min_us=%.3f hc_submit_up_max_us=%.3f "
                "hc_gap_b0_n=%llu hc_gap_b0_us=%.3f hc_gap_b1_n=%llu hc_gap_b1_us=%.3f "
                "hc_gap_b2_n=%llu hc_gap_b2_us=%.3f hc_gap_b3_n=%llu hc_gap_b3_us=%.3f hc_gap_max_us=%.3f",
                start_pos, count, stage_ms[kStageHc],
                hc_sub_us(hc_submit.norm_pending), (unsigned long long)hc_submit.norm_pending.count,
                hc_sub_min_us(hc_submit.norm_pending), hc_sub_max_us(hc_submit.norm_pending),
                hc_sub_us(hc_submit.norm_fallback), (unsigned long long)hc_submit.norm_fallback.count,
                hc_sub_min_us(hc_submit.norm_fallback), hc_sub_max_us(hc_submit.norm_fallback),
                hc_sub_us(hc_submit.down), (unsigned long long)hc_submit.down.count,
                hc_sub_min_us(hc_submit.down), hc_sub_max_us(hc_submit.down),
                hc_sub_us(hc_submit.up), (unsigned long long)hc_submit.up.count,
                hc_sub_min_us(hc_submit.up), hc_sub_max_us(hc_submit.up),
                (unsigned long long)hc_submit.gap_b0.count, hc_gap_mean_us(hc_submit.gap_b0),
                (unsigned long long)hc_submit.gap_b1.count, hc_gap_mean_us(hc_submit.gap_b1),
                (unsigned long long)hc_submit.gap_b2.count, hc_gap_mean_us(hc_submit.gap_b2),
                (unsigned long long)hc_submit.gap_b3.count, hc_gap_mean_us(hc_submit.gap_b3),
                static_cast<double>(hc_submit.gap_max_ns) * 1e-3);
        }
    }
    if (component_profile_active_for_test_) {
        const auto& p = component_profile_ms_for_test_;
        AILA_LOG_INFO("[Q4E Components] pos=%d count=%d linear_in=%.4f gdn=%.4f linear_out=%.4f router=%.4f shared_gate=%.4f ms serialized=1",
            start_pos,count,p[0],p[1],p[2],p[3],p[4]);
        component_profile_active_for_test_=false;
    }
    if (s_profile) {
        ctx.synchronize();
        const auto& as = expert_cache().Stats();
        AILA_LOG_INFO("[Q4E Adaptive Profile] pos=%d count=%d total=%.2fms router_sync=%.2fms hits=%llu misses=%llu staged=%llu DMA=%.1fMB logits=%d",
                      start_pos, count, prof_ms(prof_t0, prof_clock::now()),
                      prof_router_sync_ms,
                      (unsigned long long)as.cache_hits,
                      (unsigned long long)as.cache_misses,
                      (unsigned long long)as.cold_experts_staged,
                      (as.warm_bytes_transferred + as.cold_bytes_transferred + as.swap_bytes_transferred) / (1024.0 * 1024.0),
                      options.need_logits ? 1 : 0);
        if (count > 1) {
            auto dstats = Bnb4BitLinear::get_prefill_dispatch_stats();
            AILA_LOG_INFO("[Q4E Prefill Dispatch] linear calls: fused_gemm=%llu on_demand=%llu sync_waits=%llu direct_io=%llu",
                          static_cast<unsigned long long>(dstats.fused_gemm),
                          static_cast<unsigned long long>(dstats.on_demand_dequant),
                          static_cast<unsigned long long>(dstats.sync_wait),
                          static_cast<unsigned long long>(dstats.direct_io));
        }
        if (s_stages) {
            AILA_LOG_INFO("[Q4E Stages] ple=%.2f hc=%.2f linear_attn=%.2f full_attn=%.2f router=%.2f "
                          "experts=%.2f (acquire=%.2f) shared=%.2f head=%.2f ms",
                          stage_ms[kStagePle], stage_ms[kStageHc], stage_ms[kStageLinearAttn],
                          stage_ms[kStageFullAttn], stage_ms[kStageRouter], stage_ms[kStageExperts],
                          prof_acquire_ms, stage_ms[kStageShared], stage_ms[kStageHead]);
        }
    }
    static const bool s_log_dispatch = aila::env::read_flag("AILA_Q4E_LOG_DISPATCH", false);
    if (s_log_dispatch && count > 1) {
        const auto prefill_stats_t1 = Bnb4BitLinear::get_prefill_dispatch_stats();
        const uint64_t d_fused = prefill_stats_t1.fused_gemm - prefill_stats_t0.fused_gemm;
        const uint64_t d_dequant = prefill_stats_t1.on_demand_dequant - prefill_stats_t0.on_demand_dequant;
        const uint64_t d_sync = prefill_stats_t1.sync_wait - prefill_stats_t0.sync_wait;
        AILA_LOG_INFO("[Q4E Prefill] dispatch delta: fused_gemm=+%llu, on_demand_dequant=+%llu, sync_wait=+%llu",
                      static_cast<unsigned long long>(d_fused),
                      static_cast<unsigned long long>(d_dequant),
                      static_cast<unsigned long long>(d_sync));
    }
    static const bool s_dec_diag = aila::env::read_flag("AILA_Q4E_DECODE_DIAG", false);
    if (s_dec_diag && count <= 4 && !is_prefill) {
        unsigned long long kv_miss = 0, kv_look = 0, kv_calls = 0;
        for (const auto& lc : session.layerCaches_) {
            if (!lc.kv_stream_map.valid()) continue;
            const auto kc = ops::qsa_kv_stream_counters(ctx, lc.kv_stream_map);
            kv_miss += kc.misses; kv_look += kc.lookups; kv_calls += kc.calls;
        }
        AILA_LOG_INFO("[Q4E DecDiag] role=%d pos=%d count=%d wall=%.2f kv_miss=%llu kv_look=%llu kv_calls=%llu",
                      ls_peer_role_ ? 1 : 0, start_pos, count, prof_ms(prof_t0, prof_clock::now()),
                      kv_miss, kv_look, kv_calls);
    }
    return options.need_logits ? lastTokenLogits_ : unusedLogits_;
}

Tensor& Qwen4ExpBnb4Backend::Forward(
    Context& ctx, Session& session, const int* tokenIdsDevice, int count,
    const ForwardOptions& options) {
    return ForwardImpl(ctx, session, tokenIdsDevice, count, true, options);
}

Tensor& Qwen4ExpBnb4Backend::ForwardLegacyLogits(
    Context& ctx, Session& session, const int* tokenIdsDevice, int count) {
    return ForwardImpl(ctx, session, tokenIdsDevice, count, false, {});
}

Tensor& Qwen4ExpBnb4Backend::forward(
    Context& ctx, const int* token_ids_device, int seq_len) {
    return Forward(ctx, DefaultSession(ctx), token_ids_device, seq_len);
}

Tensor& Qwen4ExpBnb4Backend::forward(
    Context& ctx, const int* token_ids_device, int seq_len, const ForwardOptions& options) {
    return Forward(ctx, DefaultSession(ctx), token_ids_device, seq_len, options);
}

// ============================================================================
// Cross-process layer split (AILA_Q4E_LS_PIPE=4 + AILA_Q4E_LS_MAILBOX)
// ============================================================================
void Qwen4ExpBnb4Backend::StartLsMailboxThreadIfConfigured() {
    const std::string name = aila::env::read_string("AILA_Q4E_LS_MAILBOX", "");
    if (name.empty()) return;
    // Two blocks in flight; each slot has to hold one full prefill chunk of the
    // 4x-hyper-connection staging buffer.
    const size_t hc = size_t(4) * size_t(hidden_size_);
    const size_t slot_tokens = 65536;
    const size_t slot_bytes = slot_tokens * hc * sizeof(bf16);
    ls_mailbox_.reset(new aila::LsMailbox());
    if (ls_peer_role_) {
        // The primary creates the section at the end of its own load; whichever
        // process finishes loading first must wait for the other. The peer is
        // normally started first so that the primary's warmup has a server.
        const int open_sec = aila::env::read_int_raw("AILA_Q4E_LS_MB_OPEN_SEC", 1800);
        if (!ls_mailbox_->open_wait(name, slot_bytes, open_sec)) {
            AILA_LOG_WARN("[LSMb] cannot open mailbox '%s' within %ds", name.c_str(), open_sec);
            ls_mailbox_.reset();
            return;
        }
        AILA_LOG_INFO("[LSMb] peer attached to '%s' (%.1f MiB x %d)", name.c_str(),
                      double(slot_bytes) / (1024.0 * 1024.0), aila::LsMailbox::kSlots);
        ls_mailbox_thread_ = std::thread([this] { ls_mailbox_serve_loop(); });
    } else {
        if (!ls_mailbox_->create(name, slot_bytes)) {
            AILA_LOG_WARN("[LSMb] cannot create mailbox '%s'", name.c_str());
            ls_mailbox_.reset();
            return;
        }
        AILA_LOG_INFO("[LSMb] primary created '%s' (%.1f MiB x %d)", name.c_str(),
                      double(slot_bytes) / (1024.0 * 1024.0), aila::LsMailbox::kSlots);
        // The model warmup runs a forward pass, so the primary must not start
        // using the split before a peer is actually serving its half.
        const int attach_sec = aila::env::read_int_raw("AILA_Q4E_LS_MB_ATTACH_SEC", 1800);
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(std::max(1, attach_sec));
        int waited = 0;
        while (ls_mailbox_->attached() <= 0 &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            if ((++waited % 20) == 0) {
                AILA_LOG_INFO("[LSMb] waiting for peer to attach (%ds)", waited / 2);
            }
        }
        if (ls_mailbox_->attached() <= 0) {
            AILA_LOG_WARN("[LSMb] no peer attached after %ds; layer split will fail fast",
                          attach_sec);
        } else {
            AILA_LOG_INFO("[LSMb] peer attached, cross-process layer split armed");
        }
    }
}

bool Qwen4ExpBnb4Backend::ls_mb_prepare_stage(Context& ctx, int count) {
    const size_t bytes = size_t(count) * size_t(4) * size_t(hidden_size_) * sizeof(bf16);
    if (ls_mb_stage_host_ != nullptr && ls_mb_stage_host_bytes_ < bytes) {
        try {
            ctx.queue().wait_and_throw();
            sycl::free(ls_mb_stage_host_, ctx.queue());
        } catch (...) {
        }
        ls_mb_stage_host_ = nullptr;
        ls_mb_stage_host_bytes_ = 0;
    }
    if (ls_mb_stage_host_ == nullptr) {
        try {
            ls_mb_stage_host_ = sycl::malloc_host(bytes, ctx.queue());
            ls_mb_stage_host_bytes_ = bytes;
        } catch (...) {
            ls_mb_stage_host_ = nullptr;
            ls_mb_stage_host_bytes_ = 0;
        }
    }
    return ls_mb_stage_host_ != nullptr && ls_mb_stage_host_bytes_ >= bytes;
}

bool Qwen4ExpBnb4Backend::ls_mb_post_block(
    Context& ctx, const void* dev_src, int count, int pos, int reply, bool already_staged) {
    if (!ls_mailbox_) return false;
    if (ls_mailbox_->attached() <= 0) {
        AILA_LOG_WARN("[LSMb] no peer attached; refusing to post pos=%d count=%d", pos, count);
        return false;
    }
    static const int s_wait_ms =
        aila::env::read_int_raw("AILA_Q4E_LS_MB_WAIT_SEC", 600) * 1000;
    const size_t bytes = size_t(count) * size_t(4) * size_t(hidden_size_) * sizeof(bf16);
    const int slot = ls_mb_next_slot_;
    const auto t_post0 = std::chrono::steady_clock::now();
    double slot_wait_ms = 0.0;
    if (ls_mb_inflight_[slot]) {
        if (!ls_mailbox_->wait_done(slot, s_wait_ms)) {
            AILA_LOG_WARN("[LSMb] slot %d never completed (pos=%d count=%d)", slot, pos, count);
            return false;
        }
        slot_wait_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_post0).count();
        ls_mb_inflight_[slot] = 0;
        ls_mailbox_->release_slot(slot);
    }
    // Normal path: the primary queue is drained by the caller before this point,
    // so the D2H is the only work here and it has to finish before the peer is
    // told to read. already_staged: the native L0 shard plan already copied
    // hidden4 into ls_mb_stage_host_ inside its own command list.
    const auto t_d2h0 = std::chrono::steady_clock::now();
    if (already_staged && ls_mb_stage_host_ != nullptr && ls_mb_stage_host_bytes_ >= bytes) {
        std::memcpy(ls_mailbox_->slot_host(slot), ls_mb_stage_host_, bytes);
    } else if (ls_mb_prepare_stage(ctx, count)) {
        ctx.memcpy_d2h(ls_mb_stage_host_, dev_src, bytes);
        ctx.queue().wait_and_throw();
        std::memcpy(ls_mailbox_->slot_host(slot), ls_mb_stage_host_, bytes);
    } else {
        ctx.memcpy_d2h(ls_mailbox_->slot_host(slot), dev_src, bytes);
        ctx.queue().wait_and_throw();
    }
    if (!ls_mailbox_->post(slot, bytes, count, pos, reply)) return false;
    if (aila::env::read_flag("AILA_Q4E_LS_MB_TIMING", false)) {
        FILE* f = std::fopen("C:\\Aila\\tmp\\lsmb_primary_timing.txt", "a");
        if (f != nullptr) {
            std::fprintf(f, "post pos=%d count=%d slot_wait=%.1f d2h=%.1f\n", pos, count,
                         slot_wait_ms,
                         std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t_d2h0).count());
            std::fclose(f);
        }
    }
    ls_mb_inflight_[slot] = 1;
    ls_mb_last_slot_ = slot;
    ls_mb_next_slot_ = (slot + 1) % aila::LsMailbox::kSlots;
    return true;
}

bool Qwen4ExpBnb4Backend::ls_mb_collect_block(
    Context& ctx, void* dev_dst, int count, int* argmax_out, int* argmax_nonfinite_out) {
    if (!ls_mailbox_) return false;
    static const int s_wait_ms =
        aila::env::read_int_raw("AILA_Q4E_LS_MB_WAIT_SEC", 600) * 1000;
    const int slot = ls_mb_last_slot_;
    if (slot < 0) return false;
    const auto t_c0 = std::chrono::steady_clock::now();
    if (!ls_mailbox_->wait_done(slot, s_wait_ms)) {
        AILA_LOG_WARN("[LSMb] collect timed out on slot %d", slot);
        return false;
    }
    const double wait_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_c0).count();
    const int status = ls_mailbox_->slot_status(slot);
    const int reply_mode = ls_mailbox_->slot_reply(slot);
    ls_mb_inflight_[slot] = 0;
    ls_mb_last_slot_ = -1;
    if (status != 0) {
        ls_mailbox_->release_slot(slot);
        AILA_LOG_WARN("[LSMb] peer reported status %d", status);
        return false;
    }
    if (reply_mode == 2) {
        // Greedy fast path: the peer already ran the mixer + LM head + argmax.
        if (argmax_out) *argmax_out = ls_mailbox_->slot_argmax(slot);
        if (argmax_nonfinite_out) *argmax_nonfinite_out = ls_mailbox_->slot_argmax_nonfinite(slot);
        ls_mailbox_->release_slot(slot);
        if (aila::env::read_flag("AILA_Q4E_LS_MB_TIMING", false)) {
            FILE* f = std::fopen("C:\\Aila\\tmp\\lsmb_primary_timing.txt", "a");
            if (f != nullptr) {
                std::fprintf(f, "collect count=%d wait=%.1f argmax_only=1\n", count, wait_ms);
                std::fclose(f);
            }
        }
        return true;
    }
    if (reply_mode == 4) {
        // Peer rollback acknowledgement: no payload.
        ls_mailbox_->release_slot(slot);
        return true;
    }
    if (reply_mode == 3) {
        // MTP verify: peer returned argmax for each verify row plus hidden4 rows.
        const int rows = std::min(4, std::max(0, ls_mailbox_->slot_argmax_rows(slot)));
        for (int r = 0; r < rows; ++r) {
            last_l0_argmax_[static_cast<size_t>(r)] = aurex::ArgmaxMarginResult{};
            last_l0_argmax_[static_cast<size_t>(r)].index =
                static_cast<int32_t>(ls_mailbox_->slot_argmax_row_id(slot, r));
            last_l0_argmax_[static_cast<size_t>(r)].nonfinite =
                ls_mailbox_->slot_argmax_row_nonfinite(slot, r) ? 1 : 0;
        }
        last_l0_argmax_rows_ = rows;
    }
    const size_t bytes = size_t(count) * size_t(4) * size_t(hidden_size_) * sizeof(bf16);
    const bool bounce = ls_mb_stage_host_ != nullptr && ls_mb_stage_host_bytes_ >= bytes;
    if (bounce) std::memcpy(ls_mb_stage_host_, ls_mailbox_->slot_host(slot), bytes);
    ctx.memcpy_h2d(dev_dst, bounce ? ls_mb_stage_host_ : ls_mailbox_->slot_host(slot), bytes);
    ctx.queue().wait_and_throw();
    if (aila::env::read_flag("AILA_Q4E_LS_MB_TIMING", false)) {
        FILE* f = std::fopen("C:\\Aila\\tmp\\lsmb_primary_timing.txt", "a");
        if (f != nullptr) {
            std::fprintf(f, "collect count=%d wait=%.1f h2d=%.1f\n", count, wait_ms,
                         std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t_c0).count() - wait_ms);
            std::fclose(f);
        }
    }
    ls_mailbox_->release_slot(slot);
    return true;
}

void Qwen4ExpBnb4Backend::ls_mailbox_serve_loop() {
    Context& ctx = *context_;
    Session& session = DefaultSession(ctx);
    // This process is the peer shard: bind its scratch/expert set once and keep
    // every block on shard 1 (the in-process worker does the same per task).
    active_shard_ = 1;
    active_cache_ = 1;
    bind_peer_scratch_copy();
    init_thread_xmx_state(ctx);
    AILA_LOG_INFO("[LSMb] peer serve loop up (split=%d)", layer_split_at_);
    const bool mb_timing = aila::env::read_flag("AILA_Q4E_LS_MB_TIMING", false);
    const bool diag_peer = aila::env::read_flag("AILA_Q4E_DECODE_DIAG", false);
    const bool peer_decode_trim = aila::env::read_flag("AILA_Q4E_PEER_DECODE_TRIM", true);
    bool peer_decode_trimmed = false;
    std::vector<unsigned long long> diag_prev_miss(layers_.size(), 0);
    std::vector<unsigned long long> diag_prev_look(layers_.size(), 0);
    // The shared section is pageable file-mapping memory; a direct memcpy_h2d
    // from it measured ~220 MB/s. Bounce through a pinned host buffer instead.
    void* mb_pinned = nullptr;
    const size_t mb_bounce_max_mb = static_cast<size_t>(std::max(1, aila::env::read_int("AILA_Q4E_MB_BOUNCE_MAX_MB", 320)));
    size_t mb_pinned_bytes = std::min<size_t>(ls_mailbox_->slot_bytes(), mb_bounce_max_mb << 20);
    void* mb_out_pinned = nullptr;
    size_t mb_out_pinned_bytes = std::max<size_t>(size_t(1) << 20, size_t(4) * 4u * size_t(hidden_size_) * sizeof(bf16));
    try {
        mb_pinned = sycl::malloc_host(mb_pinned_bytes, ctx.queue());
    } catch (...) {
        mb_pinned = nullptr;
    }
    try {
        mb_out_pinned = sycl::malloc_host(mb_out_pinned_bytes, ctx.queue());
    } catch (...) {
        mb_out_pinned = nullptr;
    }
    AILA_LOG_INFO("[LSMb] peer h2d bounce buffer: %s (%.0f MiB)", mb_pinned ? "pinned" : "direct",
                  mb_pinned ? double(mb_pinned_bytes) / (1024.0 * 1024.0) : 0.0);
    auto mb_now = [] { return std::chrono::steady_clock::now(); };
    auto mb_ms = [](std::chrono::steady_clock::time_point a,
                    std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    int served = 0;
    while (!ls_mailbox_stop_.load()) {
        if (!ls_mailbox_ || ls_mailbox_->stop_requested()) break;
        const int slot = ls_mailbox_->wait_request(200);
        if (slot < 0) continue;
        const int count = ls_mailbox_->slot_count(slot);
        const int pos = ls_mailbox_->slot_pos(slot);
        const int reply = ls_mailbox_->slot_reply(slot);
        const size_t bytes = size_t(count) * size_t(4) * size_t(hidden_size_) * sizeof(bf16);
        int status = 0;
        const auto t_got = mb_now();
        if (reply == 4) {
            bool ok = false;
            try {
                ok = ls_peer_apply_rollback(ctx, session, pos, count);
            } catch (const std::exception& e) {
                AILA_LOG_WARN("[LSMb] peer rollback pos=%d emitted=%d failed: %s",
                              pos, count, e.what());
                ok = false;
            } catch (...) {
                ok = false;
            }
            ls_mailbox_->publish(slot, ok ? 0 : -1);
            ++served;
            continue;
        }
        double kv_ms = 0.0, h2d_ms = 0.0, fwd_ms = 0.0, d2h_ms = 0.0;
        std::chrono::steady_clock::time_point diag_done_t{};
        try {
            session.EnsureKvHostCapacity(ctx, pos + count);
            const auto t_kv = mb_now();
            kv_ms = mb_ms(t_got, t_kv);
            const bool pinned_stage = (mb_pinned != nullptr && bytes <= mb_pinned_bytes);
            if (pinned_stage) {
                std::memcpy(mb_pinned, ls_mailbox_->slot_host(slot), bytes);
            }
            // Single-token L0 decode and MTP verify can fuse the H2D upload into
            // their first static command list, avoiding a separate SYCL submit + wait.
            static const bool s_fuse_in = aila::env::read_flag("AILA_Q4E_LS_FUSE_IN", true);
            const bool l0_verify_fast =
                (reply == 3 && count >= 2 && count <= 4 && layer_split_at_ > 0);
            const bool l0_staged_input =
                ((count == 1 || l0_verify_fast) && layer_split_at_ > 0 && pinned_stage && s_fuse_in);
            if (!l0_staged_input) {
                if (pinned_stage) {
                    ctx.memcpy_h2d(bufs_[1].hidden4.data(), mb_pinned, bytes);
                } else {
                    ctx.memcpy_h2d(bufs_[1].hidden4.data(), ls_mailbox_->slot_host(slot), bytes);
                }
                ctx.queue().wait_and_throw();
            }
            const auto t_h2d = mb_now();
            h2d_ms = mb_ms(t_kv, t_h2d);
            bool l0_done = false;
            if (count == 1 && layer_split_at_ > 0) {
                ForwardOptions l0opts{};
                l0opts.need_logits = true;
                l0opts.prefill_remaining = -1;
                l0opts.decode_verification = false;
                l0opts.capture_snapshot = false;
                l0opts.checkpoint_after = 0;
                l0opts.snapshot_policy = SnapshotPolicy::None;
                l0opts.layer_begin = layer_split_at_;
                l0opts.layer_end = cfg_.num_hidden_layers;
                l0opts.shard_in_host = l0_staged_input ? mb_pinned : nullptr;
                session.currentLength_ = pos;
                last_l0_argmax_rows_ = 0;
                if (TryForwardL0Decode(ctx, session, nullptr, l0opts, count,
                                       layer_split_at_, cfg_.num_hidden_layers,
                                       /*force_head=*/reply == 2)) {
                    l0_done = true;
                }
            } else if (l0_verify_fast) {
                if (!ensure_peer_rollback_storage(ctx, session)) {
                    throw std::runtime_error("peer MTP rollback storage unavailable");
                }
                ls_peer_saved_len_ = pos;
                for (int L = layer_split_at_; L < cfg_.num_hidden_layers; ++L) {
                    auto& c = session.layerCaches_[static_cast<size_t>(L)];
                    ls_peer_saved_blocks_[static_cast<size_t>(L)] = c.num_compressed_blocks;
                    if (layers_[L].is_linear) {
                        ls_peer_saved_conv_heads_[static_cast<size_t>(L)] = c.linear_conv_head;
                    }
                }
                verification_linear_inputs_for_test_ = ls_peer_linear_inputs_.data_as<bf16>();
                ForwardOptions l0opts{};
                l0opts.need_logits = true;
                l0opts.prefill_remaining = -1;
                l0opts.decode_verification = true;
                l0opts.capture_snapshot = false;
                l0opts.checkpoint_after = 0;
                l0opts.snapshot_policy = SnapshotPolicy::None;
                l0opts.layer_begin = layer_split_at_;
                l0opts.layer_end = cfg_.num_hidden_layers;
                l0opts.shard_in_host = l0_staged_input ? mb_pinned : nullptr;
                l0opts.shard_out_host =
                    (mb_out_pinned != nullptr && bytes <= mb_out_pinned_bytes) ? mb_out_pinned : nullptr;
                session.currentLength_ = pos;
                last_l0_argmax_rows_ = 0;
                if (TryForwardL0Decode(ctx, session, nullptr, l0opts, count,
                                       layer_split_at_, cfg_.num_hidden_layers,
                                       /*force_head=*/true)) {
                    l0_done = true;
                    diag_done_t = mb_now();
                } else {
                    throw std::runtime_error("peer verify L0 fast path unavailable");
                }
            }
            if (reply == 2 && l0_done) {
                const int ax = static_cast<int>(last_l0_argmax_[0].index);
                const int nonfinite = last_l0_argmax_[0].nonfinite ? 1 : 0;
                ls_mailbox_->set_slot_argmax(slot, ax, nonfinite);
                session.currentLength_ = pos + count;
                const auto t_fwd2 = mb_now();
                fwd_ms = mb_ms(t_h2d, t_fwd2);
                ls_mailbox_->publish(slot, 0);
                ++served;
                continue;
            }
            if (reply == 3 && l0_done) {
                int ids[4] = {-1, -1, -1, -1};
                int nonfinite[4] = {0, 0, 0, 0};
                const int nrows = std::min(4, last_l0_argmax_rows_);
                for (int r = 0; r < nrows; ++r) {
                    ids[r] = static_cast<int>(last_l0_argmax_[static_cast<size_t>(r)].index);
                    nonfinite[r] = last_l0_argmax_[static_cast<size_t>(r)].nonfinite ? 1 : 0;
                }
                ls_mailbox_->set_slot_argmax_rows(slot, ids, nonfinite, nrows);
                if (mb_out_pinned != nullptr && bytes <= mb_out_pinned_bytes) {
                    std::memcpy(ls_mailbox_->slot_host(slot), mb_out_pinned, bytes);
                } else {
                    ctx.synchronize();
                    if (mb_pinned != nullptr && bytes <= mb_pinned_bytes) {
                        ctx.memcpy_d2h(mb_pinned, bufs_[1].hidden4.data(), bytes);
                        ctx.queue().wait_and_throw();
                        std::memcpy(ls_mailbox_->slot_host(slot), mb_pinned, bytes);
                    } else {
                        ctx.memcpy_d2h(ls_mailbox_->slot_host(slot), bufs_[1].hidden4.data(), bytes);
                        ctx.queue().wait_and_throw();
                    }
                }
                session.currentLength_ = pos + count;
                const auto t_fwd3 = mb_now();
                fwd_ms = mb_ms(t_h2d, t_fwd3);
                ls_mailbox_->publish(slot, 0);
                ++served;
                if (diag_peer && count == 2) {
                    const auto diag_end = mb_now();
                    unsigned long long dm = 0, dl = 0;
                    char per_layer[512];
                    int per_pos = 0;
                    per_layer[0] = '\0';
                    for (int L = layer_split_at_; L < static_cast<int>(layers_.size()); ++L) {
                        auto& lc = session.layerCaches_[static_cast<size_t>(L)];
                        if (!lc.kv_stream_map.valid()) continue;
                        const auto kc = ops::qsa_kv_stream_counters(ctx, lc.kv_stream_map);
                        const unsigned long long m = kc.misses - diag_prev_miss[static_cast<size_t>(L)];
                        const unsigned long long lk = kc.lookups - diag_prev_look[static_cast<size_t>(L)];
                        diag_prev_miss[static_cast<size_t>(L)] = kc.misses;
                        diag_prev_look[static_cast<size_t>(L)] = kc.lookups;
                        dm += m; dl += lk;
                        if (m > 0 || lk > 0) {
                            per_pos += std::snprintf(per_layer + per_pos, sizeof(per_layer) - per_pos,
                                                     " L%d:%llu/%llu", L, m, lk);
                            if (per_pos >= static_cast<int>(sizeof(per_layer)) - 48) break;
                        }
                    }
                    AILA_LOG_INFO("[Q4E PeerDiag] pos=%d count=%d fwd=%.2f total=%.2f kv_miss=%llu kv_look=%llu%s",
                                  pos, count, mb_ms(t_h2d, diag_done_t),
                                  mb_ms(t_got, diag_end), dm, dl, per_layer);
                }
                continue;
            }
            if (!l0_done) {
                if (l0_staged_input) {
                    ctx.memcpy_h2d(bufs_[1].hidden4.data(), mb_pinned, bytes);
                    ctx.queue().wait_and_throw();
                }
                if (reply == 2) {
                    throw std::runtime_error("peer head fast path unavailable for greedy argmax");
                }
                ForwardOptions opts{};
                opts.ls_phase = 2;
                opts.ls_pos = pos;
                opts.layer_begin = layer_split_at_;
                opts.layer_end = cfg_.num_hidden_layers;
                opts.need_logits = false;
                opts.prefill_remaining = reply ? 0 : 1;
                opts.capture_snapshot = false;
                opts.checkpoint_after = 0;
                opts.snapshot_policy = SnapshotPolicy::None;
                opts.next_prefill_tokens = nullptr;
                opts.next_prefill_count = 0;
                ForwardImpl(ctx, session, nullptr, count, false, opts);
            }
            session.currentLength_ = pos + count;
            const auto t_fwd = mb_now();
            fwd_ms = mb_ms(t_h2d, t_fwd);
            if (reply == 1) {
                ctx.synchronize();
                if (mb_pinned != nullptr && bytes <= mb_pinned_bytes) {
                    ctx.memcpy_d2h(mb_pinned, bufs_[1].hidden4.data(), bytes);
                    ctx.queue().wait_and_throw();
                    std::memcpy(ls_mailbox_->slot_host(slot), mb_pinned, bytes);
                } else {
                    ctx.memcpy_d2h(ls_mailbox_->slot_host(slot), bufs_[1].hidden4.data(), bytes);
                    ctx.queue().wait_and_throw();
                }
            }
            d2h_ms = mb_ms(t_fwd, mb_now());
        } catch (const std::exception& e) {
            status = -1;
            AILA_LOG_WARN("[LSMb] peer block pos=%d count=%d failed: %s", pos, count, e.what());
        } catch (...) {
            status = -1;
        }
        if (mb_timing) {
            FILE* f = std::fopen("C:\\Aila\\tmp\\lsmb_peer_timing.txt", "a");
            if (f != nullptr) {
                std::fprintf(f, "block pos=%d count=%d kv=%.1f h2d=%.1f fwd=%.1f d2h=%.1f total=%.1f\n",
                             pos, count, kv_ms, h2d_ms, fwd_ms, d2h_ms,
                             mb_ms(t_got, mb_now()));
                std::fclose(f);
            }
        }
        ls_mailbox_->publish(slot, status);
        if (status == 0 && reply == 1 && count > 4 && peer_decode_trim && !peer_decode_trimmed &&
            pos + count >= 512) {
            peer_decode_trimmed = true;
            const auto t_trim0 = mb_now();
            try {
                TrimPeerDecodeRuntimeBuffers(ctx);
                AILA_LOG_INFO("[Q4E PeerDecodeTrim] took_ms=%.1f", mb_ms(t_trim0, mb_now()));
            } catch (const std::exception& e) {
                AILA_LOG_WARN("[Q4E PeerDecodeTrim] failed: %s", e.what());
            }
        }
        ++served;
    }
    AILA_LOG_INFO("[LSMb] peer serve loop exit (served=%d)", served);
    if (mb_pinned != nullptr) {
        try {
            sycl::free(mb_pinned, ctx.queue());
        } catch (...) {
        }
    }
    if (mb_out_pinned != nullptr) {
        try {
            sycl::free(mb_out_pinned, ctx.queue());
        } catch (...) {
        }
    }
}

// Layer-split pipeline entry points. The default path (AILA_Q4E_LS_PIPE unset)
// never reaches these, so single-card and TP keep the in-line handoff.
bool Qwen4ExpBnb4Backend::pipeline_prefill_enabled() const {
    static const int s_mode = aila::env::read_int_raw("AILA_Q4E_LS_PIPE", 0);
    static const bool s_peer_exec = aila::env::read_int_raw("AILA_Q4E_PEER_EXEC", 1) != 0;
    static bool s_logged = false;
    const bool mailbox = ls_mailbox_ != nullptr && !ls_peer_role_;
    const bool enabled = s_mode >= 1 && s_peer_exec && layer_split_at_ > 0 &&
        (peer_ctx_ != nullptr || mailbox);
    if (!s_logged) {
        s_logged = true;
        if (FILE* f = nullptr; fopen_s(&f, "C:\\Aila\\tmp\\ls_diag.txt", "a") == 0 && f) {
            std::fprintf(f, "pipeline_probe mode=%d peer_exec=%d split=%d peer_ctx=%d enabled=%d\n",
                         s_mode, s_peer_exec ? 1 : 0, layer_split_at_, peer_ctx_ ? 1 : 0,
                         enabled ? 1 : 0);
            std::fclose(f);
        }
    }
    return enabled;
}

void Qwen4ExpBnb4Backend::forward_primary_half(
    Context& ctx, Session& session, const int* token_ids_device,
    int count, const ForwardOptions& base, int mailbox_reply) {
    ForwardOptions opts = base;
    opts.ls_phase = 1;
    opts.ls_mb_reply = mailbox_reply;
    opts.layer_begin = 0;
    opts.layer_end = layer_split_at_;
    opts.need_logits = false;
    opts.capture_snapshot = false;
    opts.snapshot_policy = SnapshotPolicy::None;
    opts.checkpoint_after = 0;
    opts.next_prefill_tokens = nullptr;
    opts.next_prefill_count = 0;
#ifdef _WIN32
    if (layer_split_at_ > 0) ls_peer_veh_install();
#endif
    // Cross-process layer split: single-token decode runs the primary shard's layers
    // through the native L0 decode graph (one monolithic submit), then publishes
    // hidden4 to the mailbox exactly like the generic ls_phase==1 path would.
    const bool primary_verify_fast =
        (mailbox_reply == 3 && base.decode_verification && count >= 2 && count <= 4);
    if (ls_mailbox_ && !ls_peer_role_ && layer_split_at_ > 0 &&
        (count == 1 || primary_verify_fast)) {
        ForwardOptions l0opts = base;
        l0opts.need_logits = true;
        l0opts.prefill_remaining = -1;
        l0opts.decode_verification = primary_verify_fast;
        l0opts.checkpoint_after = 0;
        l0opts.capture_snapshot = false;
        l0opts.snapshot_policy = SnapshotPolicy::None;
        const int l0_pos = session.currentLength_;
        static const bool s_fuse_out = aila::env::read_flag("AILA_Q4E_LS_FUSE_OUT", true);
        const bool stage_ok = ls_mb_prepare_stage(ctx, count);
        l0opts.shard_out_host = (stage_ok && s_fuse_out) ? ls_mb_stage_host_ : nullptr;
        ValidateSession(session);
        ValidateGdnHeadPath(session, count);
        last_l0_argmax_rows_ = 0;
        if (TryForwardL0Decode(ctx, session, token_ids_device, l0opts, count, 0, layer_split_at_,
                               /*force_head=*/false)) {
            const int reply_mode =
                (mailbox_reply == 3) ? 3
                : ((mailbox_reply == 2 && base.ls_peer_head_argmax)
                       ? 2
                       : (mailbox_reply ? 1 : 0));
            if (!ls_mb_post_block(ctx, bufs_[0].hidden4.data(), count, l0_pos, reply_mode,
                                  stage_ok && l0opts.shard_out_host != nullptr)) {
                throw std::runtime_error("layer-split mailbox post failed (L0 shard)");
            }
            return;
        }
    }
    try {
        ForwardImpl(ctx, session, token_ids_device, count, false, opts);
    } catch (const std::exception& e) {
        if (FILE* f = nullptr; fopen_s(&f, "C:\\Aila\\tmp\\ls_diag.txt", "a") == 0 && f) {
            std::fprintf(f, "primary_half FAILED count=%d split=%d: %s\n", count,
                         layer_split_at_, e.what());
            std::fclose(f);
        }
        throw;
    }
}

Tensor& Qwen4ExpBnb4Backend::forward_primary_half_logits(
    Context& ctx, Session& session, const int* token_ids_device,
    int count, const ForwardOptions& base, int mailbox_reply) {
    forward_primary_half(ctx, session, token_ids_device, count, base, mailbox_reply);
    return buf().logits;
}

bool Qwen4ExpBnb4Backend::ls_mailbox_forward_verify(
    Context& ctx, Session& session, const int* token_ids_device, int count,
    const ForwardOptions& base) {
    if (!ls_mailbox_ || ls_peer_role_ || layer_split_at_ <= 0 || count < 2 || count > 4) {
        return false;
    }
    static const bool s_enable = aila::env::read_flag("AILA_Q4E_LS_MTP", true);
    if (!s_enable) return false;
    ForwardOptions opts = base;
    opts.decode_verification = true;
    last_l0_argmax_rows_ = 0;
    forward_primary_half(ctx, session, token_ids_device, count, opts, /*mailbox_reply=*/3);
    int argmax = -1;
    int argmax_nonfinite = 0;
    if (!ls_mb_collect_block(ctx, bufs_[0].hidden4.data(), count, &argmax,
                             &argmax_nonfinite)) {
        throw std::runtime_error("layer-split mailbox verify collect failed");
    }
    return true;
}

bool Qwen4ExpBnb4Backend::ls_mailbox_peer_rollback_begin(int start_pos, int emitted) {
    if (!ls_mailbox_ || ls_peer_role_ || layer_split_at_ <= 0) return false;
    if (emitted < 1 || emitted > 3) return false;
    const int slot = ls_mb_next_slot_;
    if (ls_mb_inflight_[slot]) {
        const int wait_ms = aila::env::read_int_raw("AILA_Q4E_LS_MB_WAIT_SEC", 600) * 1000;
        if (!ls_mailbox_->wait_done(slot, wait_ms)) return false;
        ls_mailbox_->release_slot(slot);
        ls_mb_inflight_[slot] = 0;
    }
    if (!ls_mailbox_->post(slot, 0, emitted, start_pos, 4)) return false;
    ls_mb_inflight_[slot] = 1;
    ls_mb_last_slot_ = slot;
    ls_mb_next_slot_ = (slot + 1) % aila::LsMailbox::kSlots;
    return true;
}

bool Qwen4ExpBnb4Backend::ls_mailbox_peer_rollback_commit(Context& ctx, int emitted) {
    if (!ls_mailbox_ || ls_peer_role_ || layer_split_at_ <= 0) return false;
    (void)ctx;
    int argmax = -1;
    int argmax_nonfinite = 0;
    return ls_mb_collect_block(ctx, nullptr, emitted, &argmax, &argmax_nonfinite);
}

bool Qwen4ExpBnb4Backend::ls_mailbox_peer_rollback(Context& ctx, int start_pos, int emitted) {
    if (!ls_mailbox_ || ls_peer_role_ || layer_split_at_ <= 0) return false;
    if (emitted < 1 || emitted > 3) return false;
    if (!ls_mailbox_peer_rollback_begin(start_pos, emitted)) return false;
    return ls_mailbox_peer_rollback_commit(ctx, emitted);
}

int Qwen4ExpBnb4Backend::ls_mailbox_primary_layer_end() const {
    if (ls_mailbox_ && !ls_peer_role_ && layer_split_at_ > 0) return layer_split_at_;
    return -1;
}

bool Qwen4ExpBnb4Backend::ensure_peer_rollback_storage(Context& ctx, Session& session) {
    if (ls_peer_rollback_ready_) return true;
    const int N = cfg_.num_hidden_layers;
    if (layer_split_at_ <= 0 || layer_split_at_ >= N || N > 48) return false;
    ls_peer_ckpt_state_off_.assign(static_cast<size_t>(N), 0);
    ls_peer_ckpt_conv_off_.assign(static_cast<size_t>(N), 0);
    ls_peer_saved_conv_heads_.assign(static_cast<size_t>(N), 0);
    ls_peer_saved_blocks_.assign(static_cast<size_t>(N), 0);
    size_t total_state = 0;
    size_t total_conv = 0;
    int max_vdim = 1;
    for (int L = layer_split_at_; L < N; ++L) {
        if (!layers_[L].is_linear) continue;
        auto& c = session.layerCaches_[static_cast<size_t>(L)];
        if (!c.linear_state.valid() || !c.linear_conv_state.valid()) return false;
        const size_t sfloats = c.linear_state.size_bytes() / sizeof(float);
        const size_t cfloats = c.linear_conv_state.size_bytes() / sizeof(float);
        ls_peer_ckpt_state_off_[static_cast<size_t>(L)] = total_state;
        ls_peer_ckpt_conv_off_[static_cast<size_t>(L)] = total_conv;
        total_state += sfloats;
        total_conv += cfloats;
        max_vdim = std::max(max_vdim, layers_[L].geom.v_heads * layers_[L].geom.head_v_dim);
    }
    if (total_state == 0 || total_conv == 0) return false;
    try {
        ls_peer_state_ckpt_ = Tensor::allocate(ctx, {static_cast<int64_t>(total_state)}, aila::DType::f32);
        ls_peer_conv_ckpt_ = Tensor::allocate(ctx, {static_cast<int64_t>(total_conv)}, aila::DType::f32);
        ls_peer_linear_inputs_ = Tensor::allocate(
            ctx, {static_cast<int64_t>(N) * 4 * static_cast<int64_t>(linear_all_dim_)}, aila::DType::bf16);
        ls_peer_rollback_out_ = Tensor::allocate(
            ctx, {static_cast<int64_t>(3) * static_cast<int64_t>(max_vdim)}, aila::DType::bf16);
        if (buf().logits.shape(0) < 4) {
            buf().logits = Tensor::allocate(
                ctx, {4, static_cast<int64_t>(cfg_.vocab_size)}, aila::DType::bf16);
        }
    } catch (...) {
        return false;
    }
    ls_peer_rollback_ready_ = true;
    AILA_LOG_INFO("[LSMb] peer MTP rollback storage ready (state=%.1f MiB conv=%.1f MiB inputs=%.1f MiB)",
                  double(total_state * sizeof(float)) / (1024.0 * 1024.0),
                  double(total_conv * sizeof(float)) / (1024.0 * 1024.0),
                  double(ls_peer_linear_inputs_.size_bytes()) / (1024.0 * 1024.0));
    return true;
}

bool Qwen4ExpBnb4Backend::ls_peer_apply_rollback(
    Context& ctx, Session& session, int start_pos, int emitted) {
    if (!ls_peer_rollback_ready_ || ls_peer_role_ == false || emitted < 1 || emitted > 3) {
        return false;
    }
    const int N = cfg_.num_hidden_layers;
    const int ratio = cfg_.indexer_compress_ratio > 0 ? cfg_.indexer_compress_ratio : 4;
    // Restore conv rings from checkpoint, then replay exactly the accepted rows
    // through the GDN decode kernels using state_in=checkpoint.
    for (int L = layer_split_at_; L < N; ++L) {
        if (!layers_[L].is_linear) continue;
        auto& c = session.layerCaches_[static_cast<size_t>(L)];
        const float* ckpt_conv =
            ls_peer_conv_ckpt_.data_as<float>() + ls_peer_ckpt_conv_off_[static_cast<size_t>(L)];
        ctx.queue().memcpy(c.linear_conv_state.data(), ckpt_conv, c.linear_conv_state.size_bytes());
    }
    ctx.queue().wait_and_throw();
    for (int L = layer_split_at_; L < N; ++L) {
        auto& layer = layers_[L];
        if (!layer.is_linear) continue;
        auto& c = session.layerCaches_[static_cast<size_t>(L)];
        const float* ckpt_state =
            ls_peer_state_ckpt_.data_as<float>() + ls_peer_ckpt_state_off_[static_cast<size_t>(L)];
        const bf16* lin_in = ls_peer_linear_inputs_.data_as<bf16>() +
                             static_cast<size_t>(L) * 4u * static_cast<size_t>(linear_all_dim_);
        bf16* out = ls_peer_rollback_out_.data_as<bf16>();
        const int history_head = ls_peer_saved_conv_heads_[static_cast<size_t>(L)];
        if (emitted == 1) {
            aurex::gdn_decode_esimd_bf16(
                ctx.aurex(), lin_in,
                layer.linear_conv1d_weight->data_as<bf16>(),
                layer.linear_norm_weight->data_as<float>(),
                layer.linear_A_log->data_as<float>(),
                layer.linear_dt_bias->data_as<bf16>(),
                c.linear_state.data_as<float>(),
                c.linear_conv_state.data_as<float>(),
                out, history_head, nullptr,
                layer.geom.q_heads, layer.geom.v_heads,
                layer.geom.eps, layer.geom.scale,
                /*sigmoid_gate=*/true, /*commit_history=*/true,
                /*state_in=*/ckpt_state);
        } else if (emitted == 2) {
            aurex::gdn_decode_2step_esimd_bf16(
                ctx.aurex(), lin_in,
                layer.linear_conv1d_weight->data_as<bf16>(),
                layer.linear_norm_weight->data_as<float>(),
                layer.linear_A_log->data_as<float>(),
                layer.linear_dt_bias->data_as<bf16>(),
                c.linear_state.data_as<float>(),
                c.linear_conv_state.data_as<float>(),
                out, history_head, nullptr,
                layer.geom.q_heads, layer.geom.v_heads,
                layer.geom.eps, layer.geom.scale,
                /*sigmoid_gate=*/true, /*commit_history=*/true,
                /*state_in=*/ckpt_state);
        } else {
            aurex::gdn_decode_3step_esimd_bf16(
                ctx.aurex(), lin_in,
                layer.linear_conv1d_weight->data_as<bf16>(),
                layer.linear_norm_weight->data_as<float>(),
                layer.linear_A_log->data_as<float>(),
                layer.linear_dt_bias->data_as<bf16>(),
                c.linear_state.data_as<float>(),
                c.linear_conv_state.data_as<float>(),
                out, history_head, nullptr,
                layer.geom.q_heads, layer.geom.v_heads,
                layer.geom.eps, layer.geom.scale,
                /*sigmoid_gate=*/true, /*commit_history=*/true,
                /*state_in=*/ckpt_state);
        }
    }
    for (int L = layer_split_at_; L < N; ++L) {
        auto& c = session.layerCaches_[static_cast<size_t>(L)];
        if (layers_[L].is_linear) {
            c.linear_conv_head = (ls_peer_saved_conv_heads_[static_cast<size_t>(L)] + emitted) % 3;
            c.device_state_dirty = true;
        } else if (c.indexer_k_tail_only) {
            c.num_compressed_blocks =
                std::min(c.num_compressed_blocks, (start_pos + emitted) / ratio);
        } else {
            c.num_compressed_blocks = ls_peer_saved_blocks_[static_cast<size_t>(L)];
        }
    }
    session.currentLength_ = start_pos + emitted;
    ctx.queue().wait_and_throw();
    return true;
}

void Qwen4ExpBnb4Backend::forward_peer_half(
    Session& session, int count, int pos, const ForwardOptions& base) {
    static const int s_mode = aila::env::read_int_raw("AILA_Q4E_LS_PIPE", 0);
    if (FILE* f = nullptr; fopen_s(&f, "C:\\Aila\\tmp\\ls_diag.txt", "a") == 0 && f) {
        std::fprintf(f, "peer_half mode=%d pos=%d count=%d thread=%d\n",
                     s_mode, pos, count, peer_thread_active() ? 1 : 0);
        std::fclose(f);
    }
    // A chunk that ends the prompt (or is followed by a single trailing token) is
    // the one that dies silently when the peer runs concurrently with the primary
    // half. Run that chunk inline: it is a single chunk per request, so the lost
    // overlap is one chunk while the previous chunks all keep pipelining.
    if (ls_mailbox_ && !ls_peer_role_) {
        // Cross-process: the activation was already published by the primary
        // half, so there is nothing to dispatch from this side.
        return;
    }
    const bool tail_chunk = base.next_prefill_tokens == nullptr || base.next_prefill_count <= 1;
    if (tail_chunk && peer_thread_active()) {
        // Retire the worker before the tail chunk runs inline: leaving the worker
        // thread parked with its shard bindings was enough to kill the process on
        // this chunk. Drain the peer queue first for the same reason
        // peer_pipeline_finish() does: the worker returns after submitting, not
        // after the peer device finished.
        peer_thread_wait_idle();
        try {
            peer_ctx_->synchronize();
        } catch (...) {
        }
        peer_thread_stop();
    }
    if (s_mode >= 2 && count > 1 && !tail_chunk) {
        // Threaded pipeline: hand the staged chunk to the peer worker and return
        // immediately so the primary half of the next chunk can start.
        // Decode steps (count == 1) stay on the inline path: the worker's task
        // shape is prefill-only (prefill_remaining = 1, no snapshot), and handing
        // it a single token made the primary fail with error 39 in the first
        // decode step of every request.
        if (!peer_thread_active()) peer_thread_start(session);
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            peer_session_ = &session;
            peer_queue_.push_back(LsPeerTask{pos, count});
        }
        peer_cv_.notify_one();
        return;
    }
    // The peer half owns L{split}..L{n-1} for a chunk the primary already opened.
    // It reads the staged activation out of bufs_[1].hidden4 and must never drain
    // the peer back (prefill_remaining = 1 keeps that guard off).
    ForwardOptions opts = base;
    opts.ls_phase = 2;
    // AILA_Q4E_LS_PIPE=3 keeps the restricted layer range but runs it as an
    // ordinary (phase 0) slice, to isolate phase-2-specific behaviour.
    static const int s_pipe_mode = aila::env::read_int_raw("AILA_Q4E_LS_PIPE", 0);
    if (s_pipe_mode == 3) opts.ls_phase = 0;
    opts.ls_pos = pos;
    opts.layer_begin = layer_split_at_;
    opts.layer_end = cfg_.num_hidden_layers;
    opts.need_logits = false;
    opts.capture_snapshot = false;
    opts.checkpoint_after = 0;
    opts.prefill_remaining = 1;
    opts.snapshot_policy = SnapshotPolicy::None;
    opts.next_prefill_tokens = nullptr;
    opts.next_prefill_count = 0;
    active_shard_ = 1;
    active_cache_ = 1;
    swap_shard_scratch();
    const double peer_mb0 = peer_ctx_->current_allocated_bytes() / double(1ULL << 20);
    try {
        peer_ctx_->synchronize();
        if (FILE* f = nullptr; fopen_s(&f, "C:\\Aila\\tmp\\ls_diag.txt", "a") == 0 && f) {
            std::fprintf(f, "peer pre-sync ok pos=%d count=%d\n", pos, count);
            std::fclose(f);
        }
    } catch (const std::exception& e) {
        if (FILE* f = nullptr; fopen_s(&f, "C:\\Aila\\tmp\\ls_diag.txt", "a") == 0 && f) {
            std::fprintf(f, "peer pre-sync FAILED pos=%d count=%d: %s\n", pos, count, e.what());
            std::fclose(f);
        }
    }
    try {
        ForwardImpl(*peer_ctx_, session, nullptr, count, false, opts);
        if (FILE* f = nullptr; fopen_s(&f, "C:\\Aila\\tmp\\ls_diag.txt", "a") == 0 && f) {
            std::fprintf(f, "peer_half ok pos=%d count=%d peerMB %.1f->%.1f\n", pos, count,
                         peer_mb0, peer_ctx_->current_allocated_bytes() / double(1ULL << 20));
            std::fclose(f);
        }
    } catch (const std::exception& e) {
        if (FILE* f = nullptr; fopen_s(&f, "C:\\Aila\\tmp\\ls_diag.txt", "a") == 0 && f) {
            std::fprintf(f, "peer_half FAILED inline pos=%d count=%d peerMB %.1f->%.1f: %s\n",
                         pos, count, peer_mb0,
                         peer_ctx_->current_allocated_bytes() / double(1ULL << 20), e.what());
            std::fclose(f);
        }
        if (opts.ls_phase == 2) {
            active_shard_ = 0;
            active_cache_ = 0;
            swap_shard_scratch();
        }
        throw;
    }
    // Same-thread mode: hand the scratch back so the next chunk's primary half
    // starts from the primary pointers again. Phase-0 slices already restore it
    // themselves inside ForwardImpl, so only do it for real phase-2 calls.
    if (opts.ls_phase == 2) {
        active_shard_ = 0;
        active_cache_ = 0;
        swap_shard_scratch();
    }
}

void Qwen4ExpBnb4Backend::forward_tail_full(
    Session& session, const int* token_ids_device, int count, int pos,
    const ForwardOptions& base) {
    (void)pos;
    if (layer_split_at_ <= 0 || peer_ctx_ == nullptr) {
        throw std::runtime_error("layer-split tail requested without a peer device");
    }
    if (!peer_thread_active()) peer_thread_start(session);
    {
        std::lock_guard<std::mutex> lk(peer_mu_);
        peer_session_ = &session;
        peer_full_ids_ = token_ids_device;
        ForwardOptions opts = base;
        opts.ls_phase = 0;
        opts.layer_begin = 0;
        opts.layer_end = 0;               // whole model
        opts.next_prefill_tokens = nullptr;
        opts.next_prefill_count = 0;
        peer_full_opts_ = opts;
        LsPeerTask task;
        task.pos = pos;
        task.count = count;
        task.tail = true;
        task.full = true;
        peer_queue_.push_back(task);
    }
    peer_cv_.notify_one();
}

bool Qwen4ExpBnb4Backend::forward_peer_half_tail(
    Session& session, int count, int pos, const ForwardOptions& base) {
    (void)base;
    if (ls_mailbox_ && !ls_peer_role_) {
        // The logits-producing chunk runs on the peer process too: its primary
        // half published the activation with ls_mb_reply set, so this call only
        // has to wait for the answer and pull it back onto the primary device.
        // Reply mode 2 carries the peer-computed greedy argmax instead.
        int argmax = -1;
        int argmax_nonfinite = 0;
        if (!ls_mb_collect_block(*context_, bufs_[0].hidden4.data(), count, &argmax,
                                 &argmax_nonfinite)) {
            throw std::runtime_error("layer-split mailbox collect failed");
        }
        (void)pos;
        if (argmax >= 0 || argmax_nonfinite != 0) {
            last_l0_argmax_[0].index = static_cast<int32_t>(argmax);
            last_l0_argmax_[0].nonfinite = (argmax_nonfinite != 0) ? 1 : 0;
            last_l0_argmax_rows_ = 1;
            return true;
        }
        return false;
    }
    if (layer_split_at_ <= 0 || peer_ctx_ == nullptr) {
        throw std::runtime_error("layer-split tail requested without a peer device");
    }
    if (!peer_thread_active()) peer_thread_start(session);
    {
        std::lock_guard<std::mutex> lk(peer_mu_);
        peer_session_ = &session;
        LsPeerTask task;
        task.pos = pos;
        task.count = count;
        task.tail = true;
        peer_queue_.push_back(task);
    }
    peer_cv_.notify_one();
    return false;
}

Tensor& Qwen4ExpBnb4Backend::forward_tail_logits(
    Context& ctx, Session& session, int count, int pos) {
    (void)session;
    if (count <= 0) return buf().logits;
    // The worker publishes the peer's final activation back onto the primary
    // through peer_to_primary() before it marks itself idle; waiting here is what
    // orders the LM head behind that copy.
    peer_thread_wait_idle();
    if (active_shard_ != 0) {
        active_shard_ = 0;
        active_cache_ = 0;
        swap_shard_scratch();
    }
    try {
        RunHyperConnection(ctx, mixer_, count, false);
        const bf16* last_x =
            static_cast<const bf16*>(buf().x.data()) + static_cast<size_t>(count - 1) * hidden_size_;
        Tensor x_last_view = Tensor::view(ctx, const_cast<bf16*>(last_x), {1, hidden_size_});
        (void)ForwardLmHead(ctx, x_last_view, buf().logits, 1);
        lastTokenLogits_ = Tensor::view(ctx, buf().logits.data(),
                                        {1, static_cast<int64_t>(cfg_.vocab_size)}, buf().logits.dtype());
        ctx.synchronize();
    } catch (const std::exception& e) {
        if (FILE* f = nullptr; fopen_s(&f, "C:\\Aila\\tmp\\ls_diag.txt", "a") == 0 && f) {
            std::fprintf(f, "tail_logits FAILED count=%d pos=%d: %s\n", count, pos, e.what());
            std::fclose(f);
        }
        throw;
    }
    return buf().logits;
}

void Qwen4ExpBnb4Backend::bind_peer_scratch_copy() {
    // Copy, never swap: the in-line final chunk still needs peer_scratch_ to
    // hold the canonical peer pointers after this thread has bound them.
    auto& p = peer_scratch_;
    router_host_ids_ = p.router_host_ids;
    router_host_weights_ = p.router_host_weights;
    esimd_moe_slots_host_ = p.esimd_moe_slots_host;
    esimd_moe_ranks_host_ = p.esimd_moe_ranks_host;
    esimd_moe_tokens_host_ = p.esimd_moe_tokens_host;
    esimd_moe_r2r_host_ = p.esimd_moe_r2r_host;
    esimd_moe_weights_host_ = p.esimd_moe_weights_host;
    embed_host_ids_ = p.embed_host_ids;
    embed_host_rows_ = p.embed_host_rows;
    batch_weights_dev_ = p.batch_weights_dev;
    batch_slots_host_ = p.batch_slots_host;
    batch_slots_dev_ = p.batch_slots_dev;
    expert_offsets_host_ = p.expert_offsets_host;
    expert_counts_host_ = p.expert_counts_host;
    expert_tiles_host_ = p.expert_tiles_host;
    expert_curr_pos_host_ = p.expert_curr_pos_host;
    expert_eight_pos_host_ = p.expert_eight_pos_host;
    expert_quad_pos_host_ = p.expert_quad_pos_host;
    expert_pair_pos_host_ = p.expert_pair_pos_host;
    expert_single_pos_host_ = p.expert_single_pos_host;
    expert_map_token_host_ = p.expert_map_token_host;
    expert_map_rank_host_ = p.expert_map_rank_host;
    expert_map_slot_host_ = p.expert_map_slot_host;
    expert_map_token_dev_ = p.expert_map_token_dev;
    expert_map_rank_dev_ = p.expert_map_rank_dev;
    expert_map_slot_dev_ = p.expert_map_slot_dev;
    // Non-owning view: the peer shard already owns this buffer inside
    // peer_scratch_, and Tensor is move-only, so a copy is impossible here.
    expert_tiles_dev_ = Tensor::view(*peer_ctx_, p.expert_tiles_dev.data(),
                                     p.expert_tiles_dev.shape(), aila::DType::s32);
    for (int i = 0; i < 2; ++i) {
        xmx_plan_pinned_[i] = p.xmx_plan_pinned[i];
        xmx_plan_dev_[i] = p.xmx_plan_dev[i];
    }
    xmx_scratch_ = p.xmx_scratch;
    scratch_bound_ = true;
}

void Qwen4ExpBnb4Backend::peer_thread_start(Session& session) {
    if (peer_thread_.joinable()) return;
#ifdef _WIN32
    if (peer_thread_handle_ != nullptr) return;
#endif
    peer_session_ = &session;
    peer_stop_ = false;
    ls_thread_mode_ = true;
#ifdef _WIN32
    ls_peer_veh_install();
    {
        static const int s_stack_mb =
            std::clamp(aila::env::read_int_raw("AILA_Q4E_LS_PEER_STACK_MB", 32), 1, 512);
        auto entry = [](void* self) -> unsigned {
            static_cast<Qwen4ExpBnb4Backend*>(self)->peer_thread_main();
            return 0;
        };
        uintptr_t h = _beginthreadex(nullptr, static_cast<unsigned>(s_stack_mb) << 20, entry,
                                     this, 0, nullptr);
        if (h != 0) {
            peer_thread_handle_ = reinterpret_cast<void*>(h);
            AILA_LOG_INFO("[LSPipe] peer thread started (stack=%dMiB)", s_stack_mb);
            return;
        }
        AILA_LOG_WARN("[LSPipe] _beginthreadex failed; falling back to std::thread");
    }
#endif
    peer_thread_ = std::thread([this] { peer_thread_main(); });
    AILA_LOG_INFO("[LSPipe] peer thread started");
}

void Qwen4ExpBnb4Backend::peer_thread_stop() {
    // Retiring the worker returns the backend to the classic in-line shard
    // switching. Decode and any single-card work must not keep resolving
    // shard-1 buffers through the thread-mode pair once that thread is gone:
    // the peer GDN/accumulator choice then disagrees with the context the
    // layer actually runs on and Level Zero answers error 39.
    ls_thread_mode_ = false;
    active_shard_ = 0;
    resident_down_cur_ = &resident_down_;
    resident_down_cur_peer_ = &resident_down_peer_;
    resident_weights_cur_ = &resident_weights_;
    resident_weights_cur_peer_ = &resident_weights_peer_;
#ifdef _WIN32
    if (peer_thread_handle_ != nullptr) {
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            peer_stop_ = true;
        }
        peer_cv_.notify_all();
        WaitForSingleObject(reinterpret_cast<HANDLE>(peer_thread_handle_), INFINITE);
        CloseHandle(reinterpret_cast<HANDLE>(peer_thread_handle_));
        peer_thread_handle_ = nullptr;
        return;
    }
#endif
    if (!peer_thread_.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(peer_mu_);
        peer_stop_ = true;
    }
    peer_cv_.notify_all();
    peer_thread_.join();
}

void Qwen4ExpBnb4Backend::peer_pipeline_finish() {
    if (!ls_thread_mode_) return;
    peer_thread_wait_idle();
    // ForwardImpl only submits: the peer queue can still hold the last chunk's
    // kernels when the worker reports idle. The in-line full forward that
    // follows (the chunk that finishes the prompt) reuses the very same peer
    // buffers and sub-device queue, so drain before the calling thread takes
    // over - otherwise the overlap turns into two writers on one staging set and
    // Level Zero answers with error 39.
    if (peer_ctx_ != nullptr) {
        try {
            peer_ctx_->synchronize();
        } catch (const std::exception& e) {
            if (FILE* f = nullptr; fopen_s(&f, "C:\\Aila\\tmp\\ls_diag.txt", "a") == 0 && f) {
                std::fprintf(f, "pipeline_finish drain FAILED: %s\n", e.what());
                std::fclose(f);
            }
            throw;
        }
    }
    peer_thread_stop();
    AILA_LOG_INFO("[LSPipe] worker retired before in-line full forward");
}

void Qwen4ExpBnb4Backend::peer_thread_wait_idle() {
#ifdef _WIN32
    const bool running = peer_thread_handle_ != nullptr || peer_thread_.joinable();
#else
    const bool running = peer_thread_.joinable();
#endif
    if (!running) return;
    std::unique_lock<std::mutex> lk(peer_mu_);
    peer_idle_cv_.wait(lk, [&] { return peer_queue_.empty() && !peer_busy_; });
}

void Qwen4ExpBnb4Backend::peer_thread_main() {
    active_shard_ = 1;
    active_cache_ = 1;
    bind_peer_scratch_copy();
    // The XMX expert plan/scatch are thread-local, and this worker never reaches
    // ensure_runtime_buffers (its buffer set is already grown by the inline
    // loader pass), so without this call the whole peer shard silently ran the
    // ALU expert path - measured 0.30s per layer against the primary's 0.068s.
    init_thread_xmx_state(*peer_ctx_);
    AILA_LOG_INFO("[LSPipe] peer thread bound shard=1 ids=%p", router_host_ids_);
    for (;;) {
        LsPeerTask task;
        {
            std::unique_lock<std::mutex> lk(peer_mu_);
            peer_cv_.wait(lk, [&] { return peer_stop_ || !peer_queue_.empty(); });
            if (peer_stop_ && peer_queue_.empty()) return;
            task = peer_queue_.front();
            peer_queue_.erase(peer_queue_.begin());
            peer_busy_ = true;
        }
        try {
            if (task.full) {
                // Logits-producing tail: run the whole model on this thread with
                // phase-0 semantics so the layer split, the handoffs and the LM
                // head all take the path that is known to be correct.
                active_shard_ = 0;
                active_cache_ = 0;
                const int shard_saved = 1;
                // This thread's XMX expert scratch was created for the peer
                // device, and the primary layers would dispatch into it (error 39).
                // One chunk of ALU experts is a sub-percent cost, so drop XMX for
                // this call instead of keeping a second 375 MiB scratch alive.
                struct XmxGuard {
                    bool saved;
                    XmxGuard() : saved(prefill_expert_xmx_) { prefill_expert_xmx_ = false; }
                    ~XmxGuard() { prefill_expert_xmx_ = saved; }
                } xmx_guard;
                // The worker's live scratch set is the peer one (that is what the
                // phase-2 tasks use).  A phase-0 run starts on the primary, so
                // hand over the other set for the duration; phase 0's own swap at
                // the layer boundary and this pair balance out.
                swap_shard_scratch();
                // swap_shard_scratch only covers the activation/plan set; the
                // expert map/tile/weight pointers travel in primary_scratch_, so
                // they need their own swap or L0 dispatches into peer memory.
                bind_shard(0);
                try {
                    ForwardImpl(*context_, *peer_session_, peer_full_ids_, task.count, false,
                                peer_full_opts_);
                } catch (...) {
                    bind_shard(0);
                    swap_shard_scratch();
                    active_shard_ = shard_saved;
                    throw;
                }
                bind_shard(0);
                swap_shard_scratch();
                // The decode accumulators are plain (not thread-local) members and
                // swap_shard_scratch flips them. Phase 0 skips its restore swap when
                // the tail needs no peer hidden, so the pairing can come back odd and
                // the next decode hands peer USM to a primary kernel (error 39 at the
                // first resident layer).  Pin the invariant instead of counting swaps.
                resident_down_cur_ = &resident_down_;
                resident_down_cur_peer_ = &resident_down_peer_;
                resident_weights_cur_ = &resident_weights_;
                resident_weights_cur_peer_ = &resident_weights_peer_;
                active_shard_ = shard_saved;
            } else {
            ForwardOptions opts{};
            opts.ls_phase = 2;
            opts.ls_pos = task.pos;
            opts.layer_begin = layer_split_at_;
            opts.layer_end = cfg_.num_hidden_layers;
            opts.need_logits = false;
            opts.prefill_remaining = task.tail ? 0 : 1;
            // Same option set the inline peer half uses. Default-constructed
            // ForwardOptions left the snapshot policy at ReusablePrefix and
            // capture_snapshot on, so the worker re-entered the snapshot/checkpoint
            // epilogue after its last layer - that is the step that was failing with
            // error 39 and it also stole bandwidth from the primary's next chunk.
            opts.capture_snapshot = false;
            opts.checkpoint_after = 0;
            opts.snapshot_policy = SnapshotPolicy::None;
            opts.next_prefill_tokens = nullptr;
            opts.next_prefill_count = 0;
            const double mb0 = peer_ctx_->current_allocated_bytes() / double(1ULL << 20);
            ForwardImpl(*peer_ctx_, *peer_session_, nullptr, task.count, false, opts);
            if (FILE* f = nullptr; fopen_s(&f, "C:\\Aila\\tmp\\ls_diag.txt", "a") == 0 && f) {
                std::fprintf(f, "thread_ok pos=%d peerMB %.1f->%.1f\n", task.pos, mb0,
                             peer_ctx_->current_allocated_bytes() / double(1ULL << 20));
                std::fclose(f);
            }
            }
        } catch (const std::exception& e) {
            if (FILE* f = nullptr; fopen_s(&f, "C:\\Aila\\tmp\\ls_diag.txt", "a") == 0 && f) {
                std::fprintf(f, "thread_FAIL pos=%d peerMB %.1f last_mark=%s: %s\n", task.pos,
                             peer_ctx_->current_allocated_bytes() / double(1ULL << 20),
                             ls_last_mark, e.what());
                std::fclose(f);
            }
            AILA_LOG_WARN("[LSPipe] peer chunk pos=%d failed: %s", task.pos, e.what());
        } catch (...) {
            AILA_LOG_WARN("[LSPipe] peer chunk pos=%d failed", task.pos);
        }
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            peer_busy_ = false;
            if (peer_queue_.empty()) peer_idle_cv_.notify_all();
        }
    }
}
