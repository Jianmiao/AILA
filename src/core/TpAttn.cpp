#include "core/TpAttn.hpp"

#include "core/Context.hpp"
#include "core/TpGroup.hpp"
#include "ops/Ops.hpp"
#include "profile/Profiling.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <vector>
#include <stdexcept>

namespace tp_attn {
namespace {

constexpr int kHeadDim = 256;
using Bf16 = sycl::ext::oneapi::bfloat16;

Scratch g_scratch;
std::mutex g_mutex;
bool g_disabled = false;

void* alloc_device(Context& ctx, size_t bytes) {
    return sycl::malloc_device(bytes, ctx.device(), ctx.context());
}

void free_device(Context& ctx, void*& ptr) {
    if (!ptr) return;
    sycl::free(ptr, ctx.context());
    ptr = nullptr;
}

// 对端需要的临时缓冲（scores/partials/参数广播），按字节增长。
void* ensure_peer_bytes(Context& peer, void*& ptr, size_t& have, size_t want) {
    if (have >= want && ptr) return ptr;
    auto* group = TpGroup::active();
    if (group) group->synchronize();
    if (ptr) sycl::free(ptr, peer.context());
    ptr = sycl::malloc_device(std::max<size_t>(want, 64), peer.device(), peer.context());
    have = want;
    return ptr;
}

} // namespace

bool active() {
    return !g_disabled && TpGroup::active() != nullptr;
}

int half_heads(int heads) {
    if (heads < 2 || (heads % 2) != 0) return 0;
    return heads / 2;
}

void pack_heads(Context& ctx, const void* src, int rows, int heads_total,
                int head_begin, int head_count, void* dst) {
    if (rows <= 0 || head_count <= 0) return;
    const auto* s = static_cast<const Bf16*>(src);
    auto* d = static_cast<Bf16*>(dst);
    const int half_dim = head_count * kHeadDim;
    ctx.queue().parallel_for(
        sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(half_dim)),
        [=](sycl::id<2> id) {
            const int r = static_cast<int>(id[0]);
            const int flat = static_cast<int>(id[1]);
            const int h = flat / kHeadDim;
            const int d_off = flat % kHeadDim;
            d[static_cast<size_t>(r) * half_dim + flat] =
                s[(static_cast<size_t>(r) * heads_total + head_begin + h) * kHeadDim + d_off];
        });
}

void scatter_heads(Context& ctx, const void* src, int rows, int head_count,
                   int heads_total, int head_begin, void* dst) {
    if (rows <= 0 || head_count <= 0) return;
    const auto* s = static_cast<const Bf16*>(src);
    auto* d = static_cast<Bf16*>(dst);
    const int half_dim = head_count * kHeadDim;
    ctx.queue().parallel_for(
        sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(half_dim)),
        [=](sycl::id<2> id) {
            const int r = static_cast<int>(id[0]);
            const int flat = static_cast<int>(id[1]);
            const int h = flat / kHeadDim;
            const int d_off = flat % kHeadDim;
            d[(static_cast<size_t>(r) * heads_total + head_begin + h) * kHeadDim + d_off] =
                s[static_cast<size_t>(r) * half_dim + flat];
        });
}

Scratch& scratch(int rows, int block_stride) {
    if (!active()) return g_scratch;
    std::lock_guard<std::mutex> lock(g_mutex);
    auto* group = TpGroup::active();
    Context& primary = group->primary();
    Context& peer = group->peer();
    const int want_rows = std::max(rows, 1);
    const int want_stride = std::max(block_stride, 1);
    const bool grow_rows = static_cast<int>(g_scratch.rows) < want_rows;
    const bool grow_stride = g_scratch.block_stride < want_stride;
    if (grow_rows) {
        // 尺寸变化前先排空两卡，避免旧缓冲还在被队列引用就被释放。
        group->synchronize();
        const size_t half_bytes = static_cast<size_t>(want_rows) * 8u * kHeadDim * sizeof(Bf16);
        const size_t kv_bytes = static_cast<size_t>(want_rows) * kHeadDim * sizeof(Bf16);
        free_device(primary, g_scratch.primary_q);
        free_device(primary, g_scratch.primary_z);
        free_device(primary, g_scratch.primary_out);
        free_device(primary, g_scratch.primary_xfer_q);
        free_device(primary, g_scratch.primary_xfer_z);
        free_device(primary, g_scratch.primary_recv);
        free_device(primary, g_scratch.primary_kv[0]);
        free_device(primary, g_scratch.primary_kv[1]);
        free_device(peer, g_scratch.peer_q);
        free_device(peer, g_scratch.peer_z);
        free_device(peer, g_scratch.peer_out);
        free_device(peer, g_scratch.peer_kv[0]);
        free_device(peer, g_scratch.peer_kv[1]);
        g_scratch.primary_q = alloc_device(primary, half_bytes);
        g_scratch.primary_z = alloc_device(primary, half_bytes);
        g_scratch.primary_out = alloc_device(primary, half_bytes);
        g_scratch.primary_xfer_q = alloc_device(primary, half_bytes);
        g_scratch.primary_xfer_z = alloc_device(primary, half_bytes);
        g_scratch.primary_recv = alloc_device(primary, half_bytes);
        g_scratch.primary_kv[0] = alloc_device(primary, kv_bytes);
        g_scratch.primary_kv[1] = alloc_device(primary, kv_bytes);
        g_scratch.peer_q = alloc_device(peer, half_bytes);
        g_scratch.peer_z = alloc_device(peer, half_bytes);
        g_scratch.peer_out = alloc_device(peer, half_bytes);
        g_scratch.peer_kv[0] = alloc_device(peer, kv_bytes);
        g_scratch.peer_kv[1] = alloc_device(peer, kv_bytes);
        free_device(peer, g_scratch.peer_vc);
        g_scratch.peer_vc = alloc_device(peer, static_cast<size_t>(want_rows) * 2u * sizeof(int));
        g_scratch.rows = static_cast<size_t>(want_rows);
    }
    if (grow_rows || grow_stride) {
        group->synchronize();
        free_device(peer, g_scratch.peer_blocks);
        g_scratch.peer_blocks = alloc_device(
            peer, static_cast<size_t>(want_rows) * static_cast<size_t>(want_stride) * sizeof(int));
        g_scratch.block_stride = want_stride;
    }
    return g_scratch;
}

Tensor stage_kv_head(Context& primary, Context& target, const Tensor& new_kv, int slot,
                     int head, int rows, int heads_total) {
    auto& sc = scratch(rows, 1);
    auto* group = TpGroup::active();
    if (!group) throw std::runtime_error("tp_attn::stage_kv_head 需要双卡");
    const size_t bytes = static_cast<size_t>(rows) * kHeadDim * sizeof(Bf16);
    void* src_ptr = slot == 0 ? sc.primary_kv[0] : sc.primary_kv[1];
    pack_heads(primary, new_kv.data(), rows, heads_total, head, 1, src_ptr);
    const bool to_peer = (&target != &primary);
    void* dst_ptr = src_ptr;
    if (to_peer) {
        dst_ptr = slot == 0 ? sc.peer_kv[0] : sc.peer_kv[1];
        group->primary_to_peer(src_ptr, dst_ptr, bytes);
    }
    return Tensor::view(target, dst_ptr, {static_cast<int64_t>(rows), static_cast<int64_t>(kHeadDim)});
}

Tensor stage_kv_row(Context& primary, Context& target, const Tensor& cache, int slot,
                    int head, int pos) {
    auto& sc = scratch(1, 1);
    auto* group = TpGroup::active();
    if (!group) throw std::runtime_error("tp_attn::stage_kv_row 需要双卡");
    auto* src_ptr = slot == 0 ? sc.primary_kv[0] : sc.primary_kv[1];
    const int capacity = static_cast<int>(cache.shape(1));
    const auto* src = cache.data_as<Bf16>() + (static_cast<int64_t>(head) * capacity + pos) * kHeadDim;
    auto* dst = static_cast<Bf16*>(src_ptr);
    primary.queue().parallel_for(sycl::range<1>(static_cast<size_t>(kHeadDim)),
                                 [=](sycl::id<1> i) { dst[i[0]] = src[i[0]]; });
    const bool to_peer = (&target != &primary);
    const size_t bytes = static_cast<size_t>(kHeadDim) * sizeof(Bf16);
    void* dst_ptr = src_ptr;
    if (to_peer) {
        dst_ptr = slot == 0 ? sc.peer_kv[0] : sc.peer_kv[1];
        group->primary_to_peer(src_ptr, dst_ptr, bytes);
    }
    return Tensor::view(target, dst_ptr, {1, static_cast<int64_t>(kHeadDim)});
}

void prefill_qsa(Context& ctx, const Tensor& q, Tensor& k, Tensor& v, const Tensor& blocks,
                 Tensor& out, int count, int start_pos, int heads, int kv_heads, int head_dim,
                 int block_topk, int compress_ratio, const Tensor* gate, const Tensor* vc,
                 const Tensor* ks, const Tensor* vs,
                 const Tensor& peer_k, const Tensor& peer_v,
                 const Tensor* peer_ks, const Tensor* peer_vs) {
    auto* group = TpGroup::active();
    if (!group) throw std::runtime_error("tp_attn::prefill_qsa 需要双卡");
    const int half = half_heads(heads);
    if (half <= 0) throw std::runtime_error("tp_attn::prefill_qsa: head 数必须能被 2 整除");
    Context& peer_ctx = group->peer();
    const int stride = block_topk + 4;
    auto& sc = scratch(count, stride);
    const size_t q_bytes = static_cast<size_t>(count) * half * kHeadDim * sizeof(Bf16);
    const size_t blocks_bytes = static_cast<size_t>(count) * stride * sizeof(int);
    const size_t vc_bytes = static_cast<size_t>(count) * 2u * sizeof(int);

    pack_heads(ctx, q.data(), count, heads, 0, half, sc.primary_q);
    pack_heads(ctx, q.data(), count, heads, half, half, sc.primary_xfer_q);
    group->primary_to_peer(sc.primary_xfer_q, sc.peer_q, q_bytes);
    const bool has_gate = gate && gate->valid();
    if (has_gate) {
        pack_heads(ctx, gate->data(), count, heads, 0, half, sc.primary_z);
        pack_heads(ctx, gate->data(), count, heads, half, half, sc.primary_xfer_z);
        group->primary_to_peer(sc.primary_xfer_z, sc.peer_z, q_bytes);
    }
    if (blocks.valid()) {
        group->primary_to_peer(const_cast<void*>(blocks.data()), sc.peer_blocks, blocks_bytes);
    }
    if (vc && vc->valid()) {
        group->primary_to_peer(const_cast<void*>(vc->data()), sc.peer_vc, vc_bytes);
    }

    Tensor q_local = Tensor::view(ctx, sc.primary_q, {count, half * kHeadDim});
    Tensor out_local = Tensor::view(ctx, sc.primary_out, {count, half * kHeadDim});
    Tensor q_peer = Tensor::view(peer_ctx, sc.peer_q, {count, half * kHeadDim});
    Tensor out_peer = Tensor::view(peer_ctx, sc.peer_out, {count, half * kHeadDim});
    Tensor blocks_local = Tensor::view(ctx, const_cast<void*>(blocks.data()), {count, stride}, aila::DType::s32);
    Tensor blocks_peer = Tensor::view(peer_ctx, sc.peer_blocks, {count, stride}, aila::DType::s32);
    Tensor g_local, g_peer;
    const Tensor* gate_local = nullptr;
    const Tensor* gate_peer = nullptr;
    if (has_gate) {
        g_local = Tensor::view(ctx, sc.primary_z, {count, half * kHeadDim});
        g_peer = Tensor::view(peer_ctx, sc.peer_z, {count, half * kHeadDim});
        gate_local = &g_local;
        gate_peer = &g_peer;
    }
    Tensor vc_local, vc_peer;
    const Tensor* vc_local_ptr = nullptr;
    const Tensor* vc_peer_ptr = nullptr;
    if (vc && vc->valid()) {
        vc_local = Tensor::view(ctx, const_cast<void*>(vc->data()), {count, 2}, aila::DType::s32);
        vc_peer = Tensor::view(peer_ctx, sc.peer_vc, {count, 2}, aila::DType::s32);
        vc_local_ptr = &vc_local;
        vc_peer_ptr = &vc_peer;
    }

    ops::attention_prefill_qsa_batched(ctx, q_local, k, v, blocks_local, out_local,
                                       count, start_pos, half, 1, head_dim, block_topk,
                                       compress_ratio, gate_local, vc_local_ptr, ks, vs);
    ops::attention_prefill_qsa_batched(peer_ctx, q_peer, peer_k, peer_v, blocks_peer, out_peer,
                                       count, start_pos, half, 1, head_dim, block_topk,
                                       compress_ratio, gate_peer, vc_peer_ptr, peer_ks, peer_vs);
    group->peer_to_primary(sc.peer_out, sc.primary_recv, q_bytes);

    scatter_heads(ctx, sc.primary_out, count, half, heads, 0, out.data());
    scatter_heads(ctx, sc.primary_recv, count, half, heads, half, out.data());
}

void decode(Context& ctx, Tensor& q, Tensor& k, Tensor& v, Tensor& out, Tensor& scores,
            int cached_len, Tensor* partials, const Tensor* gate,
            const int* active_indices, int num_active_tokens,
            const int* active_blocks, int num_active_blocks,
            const Tensor* ks, const Tensor* vs,
            const Tensor& peer_k, const Tensor& peer_v,
            const Tensor* peer_ks, const Tensor* peer_vs,
            int heads, int kv_heads, int head_dim) {
    auto* group = TpGroup::active();
    if (!group) throw std::runtime_error("tp_attn::decode 需要双卡");
    const int half = half_heads(heads);
    if (half <= 0) throw std::runtime_error("tp_attn::decode: head 数必须能被 2 整除");
    Context& peer_ctx = group->peer();
    const int rows = 1;
    auto& sc = scratch(rows, 1);
    const size_t q_bytes = static_cast<size_t>(rows) * half * kHeadDim * sizeof(Bf16);

    pack_heads(ctx, q.data(), rows, heads, 0, half, sc.primary_q);
    pack_heads(ctx, q.data(), rows, heads, half, half, sc.primary_xfer_q);
    group->primary_to_peer(sc.primary_xfer_q, sc.peer_q, q_bytes);

    Tensor g_local, g_peer;
    const Tensor* gate_local = nullptr;
    const Tensor* gate_peer = nullptr;
    if (gate && gate->valid()) {
        pack_heads(ctx, gate->data(), rows, heads, 0, half, sc.primary_z);
        pack_heads(ctx, gate->data(), rows, heads, half, half, sc.primary_xfer_z);
        group->primary_to_peer(sc.primary_xfer_z, sc.peer_z, q_bytes);
        g_local = Tensor::view(ctx, sc.primary_z, {rows, half * kHeadDim});
        g_peer = Tensor::view(peer_ctx, sc.peer_z, {rows, half * kHeadDim});
        gate_local = &g_local;
        gate_peer = &g_peer;
    }

    Tensor q_local = Tensor::view(ctx, sc.primary_q, {rows, half * kHeadDim});
    Tensor out_local = Tensor::view(ctx, sc.primary_out, {rows, half * kHeadDim});
    Tensor q_peer = Tensor::view(peer_ctx, sc.peer_q, {rows, half * kHeadDim});
    Tensor out_peer = Tensor::view(peer_ctx, sc.peer_out, {rows, half * kHeadDim});

    int* idx_peer = nullptr;
    int* blk_peer = nullptr;
    const size_t idx_bytes = static_cast<size_t>(num_active_tokens) * sizeof(int);
    const size_t blk_bytes = static_cast<size_t>(num_active_blocks) * sizeof(int);
    if ((num_active_tokens > 0 && active_indices) || (num_active_blocks > 0 && active_blocks)) {
        ensure_peer_bytes(peer_ctx, sc.peer_args, sc.peer_args_bytes, idx_bytes + blk_bytes + 64);
        if (num_active_tokens > 0 && active_indices) {
            idx_peer = static_cast<int*>(sc.peer_args);
            group->primary_to_peer(active_indices, idx_peer, idx_bytes);
        }
        if (num_active_blocks > 0 && active_blocks) {
            blk_peer = reinterpret_cast<int*>(static_cast<unsigned char*>(sc.peer_args) + idx_bytes + 32);
            group->primary_to_peer(active_blocks, blk_peer, blk_bytes);
        }
    }

    const size_t scores_bytes = static_cast<size_t>(scores.numel()) * sizeof(float);
    auto* peer_scores_ptr = static_cast<float*>(
        ensure_peer_bytes(peer_ctx, sc.peer_scores, sc.peer_scores_bytes, scores_bytes));
    Tensor scores_peer = Tensor::view(peer_ctx, peer_scores_ptr, {scores.numel()}, aila::DType::f32);
    Tensor* partials_peer = nullptr;
    Tensor peer_partials_view;
    if (partials && partials->valid()) {
        const size_t need = static_cast<size_t>(partials->numel()) * sizeof(float);
        auto* ptr = ensure_peer_bytes(peer_ctx, sc.peer_partials, sc.peer_partials_bytes, need);
        peer_partials_view = Tensor::view(peer_ctx, ptr, {partials->numel()}, aila::DType::f32);
        partials_peer = &peer_partials_view;
    }

    ops::attention_decode(ctx, q_local, k, v, out_local, scores, half, 1, head_dim, cached_len,
                          partials, gate_local, active_indices, num_active_tokens,
                          active_blocks, num_active_blocks, ks, vs);
    Tensor peer_k_t = Tensor::view(peer_ctx, const_cast<void*>(peer_k.data()), {peer_k.shape(0), peer_k.shape(1), peer_k.shape(2)}, peer_k.dtype());
    Tensor peer_v_t = Tensor::view(peer_ctx, const_cast<void*>(peer_v.data()), {peer_v.shape(0), peer_v.shape(1), peer_v.shape(2)}, peer_v.dtype());
    ops::attention_decode(peer_ctx, q_peer, peer_k_t, peer_v_t, out_peer, scores_peer, half, 1, head_dim,
                          cached_len, partials_peer, gate_peer, idx_peer, num_active_tokens,
                          blk_peer, num_active_blocks, peer_ks, peer_vs);
    group->peer_to_primary(sc.peer_out, sc.primary_recv, q_bytes);

    static const bool dbg = aila::env::read_flag("AILA_TP_DEBUG", false);
    static int dbg_calls = 0;
    if (dbg && dbg_calls < 24) {
        const int elems = half * kHeadDim;
        const int64_t kv_elems = static_cast<int64_t>(cached_len) * kHeadDim;
        std::vector<Bf16> h_local(static_cast<size_t>(elems)), h_recv(static_cast<size_t>(elems));
        std::vector<Bf16> h_k(static_cast<size_t>(kv_elems)), h_v(static_cast<size_t>(kv_elems));
        ctx.queue().memcpy(h_local.data(), sc.primary_out, static_cast<size_t>(elems) * sizeof(Bf16)).wait_and_throw();
        ctx.queue().memcpy(h_recv.data(), sc.primary_recv, static_cast<size_t>(elems) * sizeof(Bf16)).wait_and_throw();
        peer_ctx.queue().memcpy(h_k.data(), peer_k_t.data(), static_cast<size_t>(kv_elems) * sizeof(Bf16)).wait_and_throw();
        peer_ctx.queue().memcpy(h_v.data(), peer_v_t.data(), static_cast<size_t>(kv_elems) * sizeof(Bf16)).wait_and_throw();
        double s1 = 0, s2 = 0, sk = 0, sv = 0;
        int nan1 = 0, nan2 = 0, nank = 0;
        for (int i = 0; i < elems; ++i) {
            const float a = static_cast<float>(h_local[i]);
            const float b = static_cast<float>(h_recv[i]);
            if (!std::isfinite(a)) ++nan1;
            if (!std::isfinite(b)) ++nan2;
            s1 += std::fabs(a); s2 += std::fabs(b);
        }
        for (int64_t i = 0; i < kv_elems; ++i) {
            const float a = static_cast<float>(h_k[i]);
            const float b = static_cast<float>(h_v[i]);
            if (!std::isfinite(a)) ++nank;
            sk += std::fabs(a); sv += std::fabs(b);
        }
        AILA_LOG_INFO("[TPdbg] #%d len=%d local_out=%.2f(nan=%d) peer_out=%.2f(nan=%d) peer_k=%.2f(nan=%d) peer_v=%.2f",
                      dbg_calls, cached_len, s1, nan1, s2, nan2, sk, nank, sv);
        ++dbg_calls;
    }

    scatter_heads(ctx, sc.primary_out, rows, half, heads, 0, out.data());
    scatter_heads(ctx, sc.primary_recv, rows, half, heads, half, out.data());
}

void release() {
    auto* group = TpGroup::active();
    if (!group) return;
    std::lock_guard<std::mutex> lock(g_mutex);
    Context& primary = group->primary();
    Context& peer = group->peer();
    free_device(primary, g_scratch.primary_q);
    free_device(primary, g_scratch.primary_z);
    free_device(primary, g_scratch.primary_out);
    free_device(primary, g_scratch.primary_xfer_q);
    free_device(primary, g_scratch.primary_xfer_z);
    free_device(primary, g_scratch.primary_recv);
    free_device(primary, g_scratch.primary_kv[0]);
    free_device(primary, g_scratch.primary_kv[1]);
    free_device(peer, g_scratch.peer_q);
    free_device(peer, g_scratch.peer_z);
    free_device(peer, g_scratch.peer_out);
    free_device(peer, g_scratch.peer_kv[0]);
    free_device(peer, g_scratch.peer_kv[1]);
    free_device(peer, g_scratch.peer_blocks);
    free_device(peer, g_scratch.peer_vc);
    free_device(peer, g_scratch.peer_scores);
    free_device(peer, g_scratch.peer_partials);
    free_device(peer, g_scratch.peer_args);
    g_scratch.rows = 0;
    g_scratch.block_stride = 0;
    g_scratch.peer_scores_bytes = 0;
    g_scratch.peer_partials_bytes = 0;
    g_scratch.peer_args_bytes = 0;
}

} // namespace tp_attn



