// Cross-process handoff for the layer-split peer half (AILA_Q4E_LS_PIPE=4).
//
// The in-process pipeline (LS_PIPE=2) measured 1.87x slower than a single card
// because two Level Zero contexts inside one process slow each other down, while
// two processes on the same two cards showed no penalty at all (docs/Dual_GPU_TP
// 21.21.11-21.21.13).  This mailbox is the transport for the two-process variant:
// the primary writes its staged activation into a shared section and the peer
// process picks it up, runs its layer range and (for the logits-producing chunk)
// copies the result back.
//
// Layout: one control block followed by two equally sized payload slots, so the
// primary can keep one block in flight while the peer consumes the other.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace aila {

struct LsMailboxSlotMeta {
    volatile long seq = 0;      // request sequence that filled this slot
    volatile long state = 0;    // 0 free, 1 posted, 2 done
    volatile long status = 0;   // peer result: 0 ok, negative error
    long long bytes = 0;        // activation bytes in the slot
    int count = 0;              // tokens in this block
    int pos = 0;                // first position of the block
    int reply = 0;              // peer reply mode: 0 none, 1 activation, 2 argmax only, 3 verify(argmax rows + hidden4), 4 rollback ack
    int argmax = -1;            // reply==2: argmax token id chosen by the peer
    int argmax_nonfinite = 0;
    int argmax_rows = 0;        // reply==3: number of valid rows in argmax_ids
    int argmax_ids[4] = {-1, -1, -1, -1};
    int argmax_nonfinite_rows[4] = {0, 0, 0, 0};
};

struct LsMailboxControl {
    volatile long stop = 0;
    volatile long posted = 0;   // number of blocks posted so far
    volatile long attached = 0; // peer processes currently attached
    LsMailboxSlotMeta slot[2];
};

class LsMailbox {
public:
    static constexpr int kSlots = 2;

    LsMailbox() = default;
    ~LsMailbox() { close(); }
    LsMailbox(const LsMailbox&) = delete;
    LsMailbox& operator=(const LsMailbox&) = delete;

    // Primary side: create the section and publish it under `name`.
    bool create(const std::string& name, size_t slot_bytes) {
#ifdef _WIN32
        close();
        slot_bytes_ = (slot_bytes + 4095) & ~size_t(4095);
        header_bytes_ = (sizeof(LsMailboxControl) + 4095) & ~size_t(4095);
        const size_t total = header_bytes_ + slot_bytes_ * kSlots;
        map_ = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
                                  static_cast<DWORD>(total >> 32),
                                  static_cast<DWORD>(total & 0xffffffffu), MapName(name).c_str());
        if (map_ == nullptr) return false;
        base_ = static_cast<unsigned char*>(MapViewOfFile(map_, FILE_MAP_ALL_ACCESS, 0, 0, total));
        if (base_ == nullptr) { close(); return false; }
        control_ = reinterpret_cast<LsMailboxControl*>(base_);
        std::memset(control_, 0, sizeof(LsMailboxControl));
        ev_req_ = CreateEventA(nullptr, TRUE, FALSE, EventName(name, "req").c_str());
        ev_done_[0] = CreateEventA(nullptr, FALSE, FALSE, EventName(name, "d0").c_str());
        ev_done_[1] = CreateEventA(nullptr, FALSE, FALSE, EventName(name, "d1").c_str());
        if (!ev_req_ || !ev_done_[0] || !ev_done_[1]) { close(); return false; }
        primary_ = true;
        return true;
#else
        (void)name;
        (void)slot_bytes;
        return false;
#endif
    }

    // Peer side: attach to an existing section.
    bool open(const std::string& name, size_t slot_bytes) {
#ifdef _WIN32
        close();
        slot_bytes_ = (slot_bytes + 4095) & ~size_t(4095);
        header_bytes_ = (sizeof(LsMailboxControl) + 4095) & ~size_t(4095);
        const size_t total = header_bytes_ + slot_bytes_ * kSlots;
        map_ = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, MapName(name).c_str());
        if (map_ == nullptr) return false;
        base_ = static_cast<unsigned char*>(MapViewOfFile(map_, FILE_MAP_ALL_ACCESS, 0, 0, total));
        if (base_ == nullptr) { close(); return false; }
        control_ = reinterpret_cast<LsMailboxControl*>(base_);
        ev_req_ = OpenEventA(EVENT_MODIFY_STATE | SYNCHRONIZE, FALSE, EventName(name, "req").c_str());
        ev_done_[0] = OpenEventA(EVENT_MODIFY_STATE | SYNCHRONIZE, FALSE, EventName(name, "d0").c_str());
        ev_done_[1] = OpenEventA(EVENT_MODIFY_STATE | SYNCHRONIZE, FALSE, EventName(name, "d1").c_str());
        if (!ev_req_ || !ev_done_[0] || !ev_done_[1]) { close(); return false; }
        primary_ = false;
        InterlockedIncrement(&control_->attached);
        attached_ = true;
        return true;
#else
        (void)name;
        (void)slot_bytes;
        return false;
#endif
    }

    // Peer side: the section is created by the primary, and in the two-process
    // harness either side may finish loading first, so retry until it appears.
    bool open_wait(const std::string& name, size_t slot_bytes, int timeout_sec) {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(std::max(1, timeout_sec));
        for (;;) {
            if (open(name, slot_bytes)) return true;
            if (std::chrono::steady_clock::now() >= deadline) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
    }

    void close() {
#ifdef _WIN32
        if (control_ && primary_) control_->stop = 1;
        if (control_ && !primary_ && attached_) {
            InterlockedDecrement(&control_->attached);
            attached_ = false;
        }
        if (ev_req_) { SetEvent(ev_req_); }
        if (base_) { UnmapViewOfFile(base_); base_ = nullptr; }
        if (map_) { CloseHandle(map_); map_ = nullptr; }
        if (ev_req_) { CloseHandle(ev_req_); ev_req_ = nullptr; }
        for (auto& h : ev_done_) {
            if (h) { CloseHandle(h); h = nullptr; }
        }
#endif
        control_ = nullptr;
        slot_bytes_ = 0;
    }

    bool valid() const { return control_ != nullptr; }
    bool primary() const { return primary_; }
    int attached() const { return control_ ? static_cast<int>(control_->attached) : 0; }
    size_t slot_bytes() const { return slot_bytes_; }

    void* slot_host(int slot) {
        if (control_ == nullptr || slot < 0 || slot >= kSlots) return nullptr;
        return base_ + header_bytes_ + slot_bytes_ * static_cast<size_t>(slot);
    }

    // ---- primary ----
    bool post(int slot, size_t bytes, int count, int pos, int reply) {
        if (control_ == nullptr || slot < 0 || slot >= kSlots) return false;
        if (bytes > slot_bytes_) return false;
        auto& meta = control_->slot[slot];
        meta.bytes = static_cast<long long>(bytes);
        meta.count = count;
        meta.pos = pos;
        meta.reply = reply;
        meta.status = 0;
        const long seq = InterlockedIncrement(&control_->posted);
        meta.seq = seq;
        InterlockedExchange(&meta.state, 1);
#ifdef _WIN32
        SetEvent(ev_req_);
#endif
        return true;
    }

    bool wait_done(int slot, int timeout_ms) {
        if (control_ == nullptr || slot < 0 || slot >= kSlots) return false;
#ifdef _WIN32
        const DWORD wait = WaitForSingleObject(ev_done_[slot], timeout_ms < 0 ? INFINITE : static_cast<DWORD>(timeout_ms));
        if (wait != WAIT_OBJECT_0) return false;
#else
        (void)timeout_ms;
#endif
        return control_->slot[slot].state == 2;
    }

    int slot_status(int slot) const {
        if (control_ == nullptr || slot < 0 || slot >= kSlots) return -3;
        return static_cast<int>(control_->slot[slot].status);
    }

    void release_slot(int slot) {
        if (control_ == nullptr || slot < 0 || slot >= kSlots) return;
        InterlockedExchange(&control_->slot[slot].state, 0);
    }

    // ---- peer ----
    int wait_request(int timeout_ms) {
        if (control_ == nullptr) return -1;
#ifdef _WIN32
        const DWORD wait = WaitForSingleObject(ev_req_, timeout_ms < 0 ? INFINITE : static_cast<DWORD>(timeout_ms));
        if (wait != WAIT_OBJECT_0) return -1;
#endif
        int best = -1;
        long best_seq = 0;
        for (int i = 0; i < kSlots; ++i) {
            if (control_->slot[i].state != 1) continue;
            if (best < 0 || control_->slot[i].seq < best_seq) {
                best = i;
                best_seq = control_->slot[i].seq;
            }
        }
        if (best < 0) {
#ifdef _WIN32
            // Nothing pending: drop the manual-reset signal and re-check once, so a
            // post that landed between the scan and the reset is not lost.
            ResetEvent(ev_req_);
            for (int i = 0; i < kSlots; ++i) {
                if (control_->slot[i].state != 1) continue;
                if (best < 0 || control_->slot[i].seq < best_seq) {
                    best = i;
                    best_seq = control_->slot[i].seq;
                }
            }
            if (best >= 0) SetEvent(ev_req_);
#endif
        }
        if (best < 0) return -1;
        InterlockedExchange(&control_->slot[best].state, 3);
        return best;
    }

    bool publish(int slot, int status) {
        if (control_ == nullptr || slot < 0 || slot >= kSlots) return false;
        control_->slot[slot].status = status;
        InterlockedExchange(&control_->slot[slot].state, 2);
#ifdef _WIN32
        SetEvent(ev_done_[slot]);
#endif
        return true;
    }

    bool stop_requested() const { return control_ != nullptr && control_->stop != 0; }

    // ---- request metadata (either side) ----
    int slot_count(int slot) const {
        if (control_ == nullptr || slot < 0 || slot >= kSlots) return 0;
        return control_->slot[slot].count;
    }
    int slot_pos(int slot) const {
        if (control_ == nullptr || slot < 0 || slot >= kSlots) return 0;
        return control_->slot[slot].pos;
    }
    int slot_reply(int slot) const {
        if (control_ == nullptr || slot < 0 || slot >= kSlots) return 0;
        return control_->slot[slot].reply;
    }
    long long slot_bytes(int slot) const {
        if (control_ == nullptr || slot < 0 || slot >= kSlots) return 0;
        return control_->slot[slot].bytes;
    }
    void set_slot_argmax(int slot, int argmax, int nonfinite) {
        if (control_ == nullptr || slot < 0 || slot >= kSlots) return;
        control_->slot[slot].argmax = argmax;
        control_->slot[slot].argmax_nonfinite = nonfinite;
    }
    int slot_argmax(int slot) const {
        if (control_ == nullptr || slot < 0 || slot >= kSlots) return -1;
        return control_->slot[slot].argmax;
    }
    int slot_argmax_nonfinite(int slot) const {
        if (control_ == nullptr || slot < 0 || slot >= kSlots) return 0;
        return control_->slot[slot].argmax_nonfinite;
    }
    void set_slot_argmax_rows(int slot, const int* ids, const int* nonfinite, int rows) {
        if (control_ == nullptr || slot < 0 || slot >= kSlots) return;
        if (rows > 4) rows = 4;
        control_->slot[slot].argmax_rows = rows;
        for (int r = 0; r < 4; ++r) {
            control_->slot[slot].argmax_ids[r] = (r < rows && ids) ? ids[r] : -1;
            control_->slot[slot].argmax_nonfinite_rows[r] =
                (r < rows && nonfinite) ? nonfinite[r] : 0;
        }
    }
    int slot_argmax_rows(int slot) const {
        if (control_ == nullptr || slot < 0 || slot >= kSlots) return 0;
        return control_->slot[slot].argmax_rows;
    }
    int slot_argmax_row_id(int slot, int row) const {
        if (control_ == nullptr || slot < 0 || slot >= kSlots || row < 0 || row >= 4) return -1;
        return control_->slot[slot].argmax_ids[row];
    }
    int slot_argmax_row_nonfinite(int slot, int row) const {
        if (control_ == nullptr || slot < 0 || slot >= kSlots || row < 0 || row >= 4) return 0;
        return control_->slot[slot].argmax_nonfinite_rows[row];
    }
    void request_stop() {
        if (control_) control_->stop = 1;
#ifdef _WIN32
        if (ev_req_) SetEvent(ev_req_);
#endif
    }

private:
#ifdef _WIN32
    static std::string MapName(const std::string& name) {
        return std::string("Local\\AilaLsMb_") + name + "_map";
    }
    static std::string EventName(const std::string& name, const char* suffix) {
        return std::string("Local\\AilaLsMb_") + name + "_" + suffix;
    }
    HANDLE map_ = nullptr;
    HANDLE ev_req_ = nullptr;
    HANDLE ev_done_[kSlots] = {nullptr, nullptr};
#endif
    LsMailboxControl* control_ = nullptr;
    unsigned char* base_ = nullptr;
    size_t slot_bytes_ = 0;
    size_t header_bytes_ = 0;
    bool primary_ = false;
    bool attached_ = false;
};

}  // namespace aila