#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>

#include "core/Tensor.hpp"

class Context;
// ============================================================
// 双卡注意力切分（P2）
// ============================================================
// 模型是 16 Q head / 2 KV head 的 GQA，按 KV head 二分是无损的：
//   主卡跑 head 0..7（KV head 0），peer 卡跑 head 8..15（KV head 1）。
// 两张卡各自只保存自己那一半 KV（[1][cap][256]），因此 KV 的 H2D staging
// 也各做一半、可以并行提交，这是 384K 预填充里最主要的一块时间。
//
// 由于 kernel family 只接受连续布局，切分用「打包—卸载—回收」：
//   主卡 pack 出 peer 的 8 个 head（q/z）→ 中转 → peer 跑原 kernel
//   （num_heads=8, num_kv_heads=1）→ 中转回来 → 主卡 scatter 回 [rows][16*256]。
namespace tp_attn {

// 双卡可用且 AILA_TP_ATTN>=2。
bool active();

// 每个 device 负责的 head 数；heads 必须能被 2 整除。
int half_heads(int heads);

// [rows][heads_total*256] 里取出 head_begin 起的 head_count 个 head，
// 压成 [rows][head_count*256]。src/dst 同卡（主卡打包或对端回填）。
void pack_heads(Context& ctx, const void* src, int rows, int heads_total,
                int head_begin, int head_count, void* dst);

// 反向写回：把 [rows][head_count*256] 散回 [rows][heads_total*256]。
void scatter_heads(Context& ctx, const void* src, int rows, int head_count,
                   int heads_total, int head_begin, void* dst);

// 双卡注意力用到的常驻缓冲（主卡侧打包、对端侧输入输出）。
// 按需增长；进程退出时由 TpGroup 释放。
struct Scratch {
    void* primary_q = nullptr;   // rows x half*256 bf16，主卡打包后的 Q
    void* primary_z = nullptr;   // 同上，gate
    void* primary_out = nullptr; // 同上，主卡自己那半的输出
    void* primary_xfer_q = nullptr; // 主卡上待发给对端的打包 Q
    void* primary_xfer_z = nullptr;
    void* primary_recv = nullptr;   // 接回对端输出的缓冲
    void* primary_kv[2] = {nullptr, nullptr}; // 抽单个 KV head 用的暂存（K/V 各一）
    void* peer_q = nullptr;
    void* peer_z = nullptr;
    void* peer_out = nullptr;
    void* peer_kv[2] = {nullptr, nullptr};
    void* peer_blocks = nullptr; // rows x block_stride int
    void* peer_vc = nullptr;     // rows x 2 int
    void* peer_scores = nullptr; // decode 的 scores 缓冲
    void* peer_partials = nullptr;
    void* peer_args = nullptr;   // active_indices/active_blocks 广播
    size_t rows = 0;
    int block_stride = 0;
    size_t peer_scores_bytes = 0;
    size_t peer_partials_bytes = 0;
    size_t peer_args_bytes = 0;
};

// 确保缓冲能装下 rows 行、block_stride 个 block 的活跃表。
Scratch& scratch(int rows, int block_stride);

// 把 new_kv（[rows][heads_total*256]）里第 head 个 KV head 抽出来，
// 放到 target 卡上，返回 [rows][256] 视图；slot=0 给 K，1 给 V。
Tensor stage_kv_head(Context& primary, Context& target, const Tensor& new_kv, int slot,
                     int head, int rows, int heads_total);

// 从 [kv_heads][capacity][256] 的 KV cache 里抽第 head 个 head、第 pos 个 token，
// 放到 target 卡上，返回 [1][256] 视图；slot=0 给 K，1 给 V。
// 用途：融合 prepare 只能整块写 2 个 KV head，先落暂存 cache 再按 head 分发。
Tensor stage_kv_row(Context& primary, Context& target, const Tensor& cache, int slot,
                    int head, int pos);

// 双卡 QSA 预填充：主卡 head 0..half-1，peer head half..heads-1。
void prefill_qsa(Context& ctx, const Tensor& q, Tensor& k, Tensor& v, const Tensor& blocks,
                 Tensor& out, int count, int start_pos, int heads, int kv_heads, int head_dim,
                 int block_topk, int compress_ratio, const Tensor* gate, const Tensor* vc,
                 const Tensor* ks, const Tensor* vs,
                 const Tensor& peer_k, const Tensor& peer_v,
                 const Tensor* peer_ks, const Tensor* peer_vs);

// 双卡 decode：同样的 head 二分。
void decode(Context& ctx, Tensor& q, Tensor& k, Tensor& v, Tensor& out, Tensor& scores,
            int cached_len, Tensor* partials, const Tensor* gate,
            const int* active_indices, int num_active_tokens,
            const int* active_blocks, int num_active_blocks,
            const Tensor* ks, const Tensor* vs,
            const Tensor& peer_k, const Tensor& peer_v,
            const Tensor* peer_ks, const Tensor* peer_vs,
            int heads, int kv_heads, int head_dim);

// TpGroup 析构时调用：先等两卡排空，再释放缓冲。
void release();

} // namespace tp_attn
