#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <string>
#include <vector>

class Context;

// ============================================================
// 双卡 TP 的设备组
// ============================================================
// 两个 Context 共享同一个 sycl::context、各绑一张卡：
//   primary  —— 跑主模型（专家缓存、MoE、GDN、router、head）
//   peer     —— 跑切出去的那一半注意力（8 个 Q head + 1 个 KV head）
//
// 跨卡没有 P2P（Arc 在 Windows 上不支持 peer access），所有交换走 pinned
// host 中转：卡 B D2H → 中转 → 卡 A H2D，分块双缓冲，用事件依赖串起来，
// 不在每块之间落 host 同步。
//
// 实测（2026-12-10，MOQIANWROLD）：
//   4KB 单跳 6.0–7.5 us；256MB 分块 4.99 GB/s（受慢槽卡限制）。
class TpGroup {
public:
    // AILA_TP_ATTN >= 2 时开启注意力双卡切分。
    static bool requested();
    // 进程内当前生效的 TpGroup（worker 单线程，模型层深处直接取用）。
    // 未开双卡时为 nullptr。
    static TpGroup* active();
    static void set_active(TpGroup* group);
    // 返回参与 TP 的设备，[0] 为主卡；不足两卡时返回空。
    static std::vector<sycl::device> select_devices();
    // "Intel(R) Arc(TM) A770 Graphics @0000:05:00.0" 形式的日志描述。
    static std::string describe_device(const sycl::device& device);

    TpGroup(Context& primary, Context& peer, size_t chunk_bytes = 8u << 20,
            bool allow_separate_contexts = false);
    ~TpGroup();

    TpGroup(const TpGroup&) = delete;
    TpGroup& operator=(const TpGroup&) = delete;

    Context& primary() { return primary_; }
    Context& peer() { return *peer_ctx_; }
    bool has_peer() const noexcept { return peer_ctx_ != nullptr; }
    size_t chunk_bytes() const noexcept { return stage_bytes_; }

    // 卡 B → 卡 A（注意力输出汇聚）
    void peer_to_primary(const void* peer_src, void* primary_dst, size_t bytes);
    // 卡 A → 卡 B（hidden states 广播）
    void primary_to_peer(const void* primary_src, void* peer_dst, size_t bytes);
    // 卡 A → 卡 B，双缓冲异步版：源侧拷贝完成即返回，目标侧拷贝留在 peer
    // 队列里不等待，调用方随后可以直接提交这一块的 peer 层。返回 slab 号；
    // 再次使用同一 slab 之前必须先 wait_bounce_slot()。
    int begin_primary_to_peer(const void* primary_src, void* peer_dst, size_t bytes);
    void wait_bounce_slot(int slot);
    // peer_to_primary 的目标侧拷贝现在是异步的：数据只保证排在主卡 in-order
    // 队列里，任何不用主卡队列读它的地方（host 读回、另一条队列）都必须先调
    // 这个。
    void wait_returns();
    // 等两张卡都排空
    void synchronize();

    // 双向数据完整性自检（4KB 单块 + 20MB 跨块），失败时把原因写进 error。
    bool self_test(std::string* error);

private:
    Context& primary_;
    Context* peer_ctx_ = nullptr;
    // 中转缓冲 4 段环形：目标侧拷贝不等，一次 handoff 会被切成好几段，
    // 4 段深度才够在别段还在 DMA 时复用同一块 host 缓冲。
    static constexpr int kStageSlots = 4;
    void* stage_[kStageSlots] = {nullptr, nullptr, nullptr, nullptr};
    // 两张卡各自独立的 sycl::context 时，中转缓冲各备一份，中间靠 host memcpy 对接。
    void* bounce_peer_[kStageSlots] = {nullptr, nullptr, nullptr, nullptr};
    sycl::event bounce_ev_[kStageSlots];
    bool bounce_pending_[kStageSlots] = {false, false, false, false};
    int bounce_next_ = 0;
    // Return direction, async. peer_to_primary used to end every segment with a
    // blocking wait on the primary's in-order queue, which is exactly the queue
    // the calling thread is filling with the next chunk's primary half: each
    // return copy drained it and the two cards ran back to back instead of
    // overlapping (512K: 6.45 s primary per chunk against 2.70 s standalone).
    // Own buffers, so the forward ring above stays untouched.
    void* ret_stage_[kStageSlots] = {nullptr, nullptr, nullptr, nullptr};
    void* ret_bounce_[kStageSlots] = {nullptr, nullptr, nullptr, nullptr};
    sycl::event ret_ev_[kStageSlots];
    bool ret_pending_[kStageSlots] = {false, false, false, false};
    int ret_next_ = 0;
    bool separate_contexts_ = false;
    size_t stage_bytes_ = 0;
};
