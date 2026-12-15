#include "core/TpGroup.hpp"

#include "core/Context.hpp"
#include "core/TpAttn.hpp"
#include "profile/Profiling.hpp"
#include "utils/EnvUtils.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>

bool TpGroup::requested() {
    // 诊断用：临时把双卡彻底摘掉，只看层切代码路径本身在单卡上是否正常。
    if (aila::env::read_int("AILA_Q4E_PEER_OFF", 0) != 0) return false;
    return aila::env::read_int("AILA_TP_ATTN", 0) >= 2 ||
           aila::env::read_int("AILA_Q4E_LAYER_SPLIT", 0) > 0;
}

namespace {
TpGroup* g_active_group = nullptr;
}

TpGroup* TpGroup::active() { return g_active_group; }
void TpGroup::set_active(TpGroup* group) { g_active_group = group; }

std::vector<sycl::device> TpGroup::select_devices() {
    std::vector<sycl::device> level_zero_gpus;
    std::vector<sycl::device> other_gpus;
    for (auto& platform : sycl::platform::get_platforms()) {
        const bool is_l0 = platform.get_backend() == sycl::backend::ext_oneapi_level_zero;
        for (auto& device : platform.get_devices()) {
            if (!device.is_gpu()) continue;
            (is_l0 ? level_zero_gpus : other_gpus).push_back(device);
        }
    }
    std::vector<sycl::device> devices = level_zero_gpus;
    for (auto& device : other_gpus) {
        if (devices.size() >= 2) break;
        devices.push_back(device);
    }
    if (devices.size() > 2) devices.resize(2);
    return devices;
}

std::string TpGroup::describe_device(const sycl::device& device) {
    std::string text = device.get_info<sycl::info::device::name>();
    try {
        text += " @";
        text += device.get_info<sycl::ext::intel::info::device::pci_address>();
    } catch (...) {
    }
    return text;
}

TpGroup::TpGroup(Context& primary, Context& peer, size_t chunk_bytes, bool allow_separate_contexts)
    : primary_(primary), peer_ctx_(&peer), stage_bytes_(chunk_bytes) {
    if (chunk_bytes == 0) {
        throw std::invalid_argument("TpGroup staging chunk must be positive");
    }
    if (peer_ctx_->device() == primary_.device()) {
        throw std::runtime_error("TpGroup requires two distinct devices");
    }
    separate_contexts_ = peer_ctx_->context() != primary_.context();
    if (separate_contexts_ && !allow_separate_contexts) {
        throw std::runtime_error("TpGroup requires both contexts on one sycl::context");
    }
    // 中转缓冲必须能被对应队列访问：共享 context 时一块就够；两张卡各有
    // 独立 context 时（层切走这条，绕开 L0 多设备 context 的挂死）各备一块，
    // 中间用 CPU memcpy 对接。
    // 不用 Context::alloc_host，那条路径会走大页 + L0 注册，跨队列写入会崩。
    if (separate_contexts_) {
        for (auto& slot : stage_) slot = sycl::malloc_host(stage_bytes_, primary_.context());
        // 双缓冲：begin_primary_to_peer() 在目标侧拷贝还没落地时就返回，
        // 下一块的 peer 层可以直接排在同一条 in-order 队列后面。
        for (auto& slot : bounce_peer_) slot = sycl::malloc_host(stage_bytes_, peer_ctx_->context());
    } else {
        for (auto& slot : stage_) slot = sycl::malloc_host(stage_bytes_, primary_.context());
    }
    for (auto& slot : ret_stage_) slot = sycl::malloc_host(stage_bytes_, primary_.context());
    if (separate_contexts_) {
        for (auto& slot : ret_bounce_) slot = sycl::malloc_host(stage_bytes_, peer_ctx_->context());
    }
}

TpGroup::~TpGroup() {
    try {
        synchronize();
    } catch (...) {
    }
    tp_attn::release();
    if (g_active_group == this) g_active_group = nullptr;
    for (auto& slot : stage_) {
        if (!slot) continue;
        sycl::free(slot, primary_.context());
        slot = nullptr;
    }
    if (bounce_peer_[0] || bounce_peer_[1]) {
        for (auto& slot : bounce_peer_) {
            if (!slot) continue;
            sycl::free(slot, peer_ctx_->context());
            slot = nullptr;
        }
    }
    for (auto& slot : ret_stage_) {
        if (!slot) continue;
        sycl::free(slot, primary_.context());
        slot = nullptr;
    }
    for (auto& slot : ret_bounce_) {
        if (!slot) continue;
        sycl::free(slot, peer_ctx_->context());
        slot = nullptr;
    }
}

void TpGroup::peer_to_primary(const void* peer_src, void* primary_dst, size_t bytes) {
    if (!bytes) return;
    auto& source_queue = peer_ctx_->queue();
    auto& target_queue = primary_.queue();
    const auto* src = static_cast<const unsigned char*>(peer_src);
    auto* dst = static_cast<unsigned char*>(primary_dst);
    size_t offset = 0;
    while (offset < bytes) {
        const int slot = ret_next_;
        ret_next_ = (ret_next_ + 1) % kStageSlots;
        // Reuse safety only: wait for this slot's own previous return copy, not
        // for the whole primary queue. The consumer is the primary queue itself
        // (in-order), so enqueueing without a wait keeps the ordering right and
        // stops the worker from draining the caller's queue.
        if (ret_pending_[slot]) {
            try {
                ret_ev_[slot].wait_and_throw();
            } catch (...) {
            }
            ret_pending_[slot] = false;
        }
        const size_t n = std::min(stage_bytes_, bytes - offset);
        if (separate_contexts_) {
            source_queue.memcpy(ret_bounce_[slot], src + offset, n).wait_and_throw();
            std::memcpy(ret_stage_[slot], ret_bounce_[slot], n);
        } else {
            source_queue.memcpy(ret_stage_[slot], src + offset, n).wait_and_throw();
        }
        ret_ev_[slot] = target_queue.memcpy(dst + offset, ret_stage_[slot], n);
        ret_pending_[slot] = true;
        offset += n;
    }
}

void TpGroup::wait_returns() {
    for (int i = 0; i < kStageSlots; ++i) {
        if (!ret_pending_[i]) continue;
        try {
            ret_ev_[i].wait_and_throw();
        } catch (...) {
        }
        ret_pending_[i] = false;
    }
}

void TpGroup::primary_to_peer(const void* primary_src, void* peer_dst, size_t bytes) {
    if (!bytes) return;
    auto& source_queue = primary_.queue();
    auto& target_queue = peer_ctx_->queue();
    const auto* src = static_cast<const unsigned char*>(primary_src);
    auto* dst = static_cast<unsigned char*>(peer_dst);
    size_t offset = 0;
    while (offset < bytes) {
        const size_t n = std::min(stage_bytes_, bytes - offset);
        source_queue.memcpy(stage_[0], src + offset, n).wait_and_throw();
        if (separate_contexts_) {
            std::memcpy(bounce_peer_[0], stage_[0], n);
            target_queue.memcpy(dst + offset, bounce_peer_, n).wait_and_throw();
        } else {
            target_queue.memcpy(dst + offset, stage_[0], n).wait_and_throw();
        }
        offset += n;
    }
}

void TpGroup::synchronize() {
    wait_returns();
    primary_.queue().wait_and_throw();
    if (peer_ctx_) peer_ctx_->queue().wait_and_throw();
}

// 双缓冲 handoff。源侧拷贝必须等（那张卡上的 L19 刚算完，这是依赖本身），
// 目标侧拷贝不等：留在这条 in-order peer 队列里，后面同一块的 L20-39 自然
// 排在其后；下一块的 primary 半程已经在卡 A 上跑起来了，两张卡才真正重叠。
// 一次 handoff 会被切成 stage_bytes_ 大小的多段，host 中转缓冲用 4 段环形，
// 复用某段之前只等它自己上一轮的目标侧拷贝（约 4 段之前），不回到 lockstep。
int TpGroup::begin_primary_to_peer(const void* primary_src, void* peer_dst, size_t bytes) {
    if (!bytes) return -1;
    auto& source_queue = primary_.queue();
    auto& target_queue = peer_ctx_->queue();
    const auto* src = static_cast<const unsigned char*>(primary_src);
    auto* dst = static_cast<unsigned char*>(peer_dst);
    int last_slot = -1;
    size_t offset = 0;
    while (offset < bytes) {
        const int slot = bounce_next_;
        bounce_next_ = (bounce_next_ + 1) % kStageSlots;
        wait_bounce_slot(slot);
        const size_t n = std::min(stage_bytes_, bytes - offset);
        source_queue.memcpy(stage_[slot], src + offset, n).wait_and_throw();
        if (separate_contexts_) {
            std::memcpy(bounce_peer_[slot], stage_[slot], n);
            bounce_ev_[slot] = target_queue.memcpy(dst + offset, bounce_peer_[slot], n);
        } else {
            bounce_ev_[slot] = target_queue.memcpy(dst + offset, stage_[slot], n);
        }
        bounce_pending_[slot] = true;
        last_slot = slot;
        offset += n;
    }
    return last_slot;
}

void TpGroup::wait_bounce_slot(int slot) {
    if (slot < 0 || slot >= kStageSlots) return;
    if (!bounce_pending_[slot]) return;
    try {
        bounce_ev_[slot].wait_and_throw();
    } catch (...) {
    }
    bounce_pending_[slot] = false;
}

bool TpGroup::self_test(std::string* error) {
    auto fail = [&](const char* what) {
        if (error) *error = what;
        return false;
    };
    if (!peer_ctx_) return fail("no peer context");
    for (const size_t bytes : {size_t{4096}, size_t{20} << 20}) {
        AILA_LOG_INFO("[TP] 自检 %zu 字节: 分配", bytes);
        auto* host = static_cast<unsigned char*>(sycl::malloc_host(bytes, primary_.context()));
        auto* on_peer = static_cast<unsigned char*>(
            sycl::malloc_device(bytes, peer_ctx_->device(), peer_ctx_->context()));
        auto* on_primary = static_cast<unsigned char*>(
            sycl::malloc_device(bytes, primary_.device(), primary_.context()));
        if (!host || !on_peer || !on_primary) {
            if (host) sycl::free(host, primary_.context());
            if (on_peer) sycl::free(on_peer, peer_ctx_->context());
            if (on_primary) sycl::free(on_primary, primary_.context());
            return fail("allocation failed");
        }
        for (size_t i = 0; i < bytes; ++i) host[i] = static_cast<unsigned char>((i * 37 + 11) & 0xFF);
        AILA_LOG_INFO("[TP] 自检 %zu 字节: 主卡写入 + 清空对端", bytes);
        primary_.queue().memcpy(on_primary, host, bytes).wait_and_throw();
        peer_ctx_->queue().memset(on_peer, 0, bytes).wait_and_throw();
        AILA_LOG_INFO("[TP] 自检 %zu 字节: 主卡->卡B", bytes);
        primary_to_peer(on_primary, on_peer, bytes);
        primary_.queue().memset(on_primary, 0, bytes).wait_and_throw();
        AILA_LOG_INFO("[TP] 自检 %zu 字节: 卡B->主卡", bytes);
        peer_to_primary(on_peer, on_primary, bytes);
        primary_.queue().memcpy(host, on_primary, bytes).wait_and_throw();
        bool ok = true;
        for (size_t i = 0; i < bytes; ++i) {
            if (host[i] != static_cast<unsigned char>((i * 37 + 11) & 0xFF)) { ok = false; break; }
        }
        sycl::free(on_peer, peer_ctx_->context());
        sycl::free(on_primary, primary_.context());
        sycl::free(host, primary_.context());
        if (!ok) return fail("round-trip mismatch");
    }
    return true;
}
