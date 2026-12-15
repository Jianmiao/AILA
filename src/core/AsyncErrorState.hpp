#pragma once

#include <atomic>
#include <cstdio>
#include <exception>
#include <mutex>
#include <utility>

namespace aila {

// Shared with a SYCL async_handler, whose lifetime may extend to queue teardown.
// Recording never formats/logs the error or invokes application callbacks. The
// execution boundary rethrows the original exception on its owning thread.
class AsyncErrorState final {
public:
    void Record(std::exception_ptr error) noexcept {
        if (!error) return;
        std::lock_guard<std::mutex> lock(mutex);
        if (!first) {
            first = std::move(error);
            failed.store(true, std::memory_order_release);
            // Layer split runs two devices from two threads: without a tag there
            // is no way to tell which queue reported OUT_OF_DEVICE_MEMORY.
            try {
                std::rethrow_exception(first);
            } catch (const std::exception& e) {
                if (std::FILE* f = std::fopen("C:\\Aila\\tmp\\ls_asyncerr.txt", "a")) {
                    std::fprintf(f, "asyncerr tag=%s %s\n", tag, e.what());
                    std::fclose(f);
                }
            } catch (...) {
            }
        }
    }

    void SetTag(const char* t) noexcept { tag = t ? t : "?"; }

    bool Failed() const noexcept { return failed.load(std::memory_order_acquire); }

    void Rethrow() const {
        if (!Failed()) return;
        std::exception_ptr error;
        {
            std::lock_guard<std::mutex> lock(mutex);
            error = first;
        }
        std::rethrow_exception(error);
    }

    template <typename Drain>
    void DrainAndRethrow(Drain&& drain) {
        // A known error must not bypass the drain of already submitted work.
        try {
            std::forward<Drain>(drain)();
        } catch (...) {
            Record(std::current_exception());
        }
        Rethrow();
    }

private:
    mutable std::mutex mutex;
    std::exception_ptr first;
    const char* tag = "?";
    std::atomic<bool> failed{false};
};

} // namespace aila
