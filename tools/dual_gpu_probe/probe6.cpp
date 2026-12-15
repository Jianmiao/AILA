// probe6: bisect the in-process dual-context penalty using the NF4 XMX GEMM
// (the same kernel class the engine hits, and the one probe4 already verified).
// Two processes on two A770s show zero contention (27.2s vs 26.1s measured).
// Inside ONE process the two halves slow each other ~2.4x. Here we ask whether
// that already happens for a plain heavy GEMM.
//   probe6 [M] [N] [K] [iters]
#include <sycl/sycl.hpp>
#include <aurex/context.hpp>
#include <aurex/ops.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static inline uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

struct Aligned {
    char* raw = nullptr;
    void* ptr = nullptr;
    sycl::queue* q = nullptr;
    void alloc(sycl::queue& qq, size_t n, size_t align) {
        q = &qq;
        raw = sycl::malloc_device<char>(n + align, qq);
        uintptr_t a = reinterpret_cast<uintptr_t>(raw);
        uintptr_t base = (a + align - 1) & ~(uintptr_t)(align - 1);
        ptr = raw + (base - a);
    }
    void release() { if (raw && q) { sycl::free(raw, *q); raw = nullptr; } }
};

struct Case {
    Aligned a, w, s, c;
    aurex::Context* ctx = nullptr;
    int M = 0, N = 0, K = 0;
    void build(aurex::Context& c0, int Mm, int Nn, int Kk) {
        ctx = &c0; M = Mm; N = Nn; K = Kk;
        sycl::queue& q = c0.sycl_queue();
        const size_t groups = static_cast<size_t>(K) / 64;
        std::vector<uint16_t> hA(size_t(M) * K);
        for (size_t i = 0; i < hA.size(); ++i) {
            const float col = static_cast<float>(i % static_cast<size_t>(K)) * 0.017f;
            const float row = static_cast<float>(i / static_cast<size_t>(K)) * 0.37f;
            hA[i] = to_bf16(std::sin(col + row) * 0.75f);
        }
        std::vector<uint8_t> hW(size_t(N) * (K / 2));
        uint32_t seed = 12345u;
        for (size_t i = 0; i < hW.size(); ++i) { seed = seed * 1664525u + 1013904223u; hW[i] = static_cast<uint8_t>(seed >> 24); }
        std::vector<uint16_t> hS(size_t(N) * groups);
        for (size_t i = 0; i < hS.size(); ++i) hS[i] = to_bf16(0.01f + 0.002f * static_cast<float>(i % 17));

        a.alloc(q, hA.size() * 2, 64);
        w.alloc(q, hW.size(), 64);
        s.alloc(q, hS.size() * 2, 64);
        c.alloc(q, size_t(M) * N * 2, 64);
        q.memcpy(a.ptr, hA.data(), hA.size() * 2);
        q.memcpy(w.ptr, hW.data(), hW.size());
        q.memcpy(s.ptr, hS.data(), hS.size() * 2);
        q.memset(c.ptr, 0, size_t(M) * N * 2);
        q.wait_and_throw();
    }
    void once() {
        const size_t groups = static_cast<size_t>(K) / 64;
        auto A = aurex::TensorView::make_2d(a.ptr, M, K, aurex::DType::BF16);
        auto W = aurex::TensorView::make_2d(w.ptr, N, K / 2, aurex::DType::U8);
        auto S = aurex::TensorView::make_2d(s.ptr, N, groups, aurex::DType::BF16);
        auto C = aurex::TensorView::make_2d(c.ptr, M, N, aurex::DType::BF16);
        aurex::gemm_nf4_bf16(*ctx, A, W, S, C, 64, nullptr);
    }
    double run(int iters) {
        for (int i = 0; i < 2; ++i) once();
        ctx->sycl_queue().wait_and_throw();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) once();
        ctx->sycl_queue().wait_and_throw();
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    }
    ~Case() { a.release(); w.release(); s.release(); c.release(); }
};

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int M = argc > 1 ? std::atoi(argv[1]) : 8192;
    const int N = argc > 2 ? std::atoi(argv[2]) : 2048;
    const int K = argc > 3 ? std::atoi(argv[3]) : 4096;
    const int iters = argc > 4 ? std::atoi(argv[4]) : 20;
    printf("[probe6] NF4 XMX gemm M=%d N=%d K=%d iters=%d\n", M, N, K, iters);

    try {
        std::vector<sycl::device> gpus;
        for (auto& plat : sycl::platform::get_platforms()) {
            if (plat.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
            for (auto& d : plat.get_devices()) if (d.is_gpu()) gpus.push_back(d);
        }
        printf("[probe6] level-zero GPUs: %zu\n", gpus.size());
        if (gpus.size() < 2) return 1;

        double single[2] = {0, 0};
        for (int d = 0; d < 2; ++d) {
            aurex::Context ctx(gpus[d]);
            Case c;
            c.build(ctx, M, N, K);
            single[d] = c.run(iters);
            printf("[probe6] dev%d alone      : %.2f ms/iter\n", d, single[d]);
        }

        aurex::Context ctx0(gpus[0]);
        printf("[probe6] ctx0 alive\n");
        aurex::Context ctx1(gpus[1]);
        printf("[probe6] ctx1 alive (both coexist)\n");
        Case c0, c1;
        c0.build(ctx0, M, N, K);
        c1.build(ctx1, M, N, K);
        c0.run(2); c1.run(2);

        double per[2] = {0, 0};
        auto t0 = std::chrono::steady_clock::now();
        std::thread th0([&] { per[0] = c0.run(iters); });
        std::thread th1([&] { per[1] = c1.run(iters); });
        th0.join(); th1.join();
        auto t1 = std::chrono::steady_clock::now();
        const double wall = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        printf("[probe6] concurrent wall : %.2f ms/iter (dev0 %.2f, dev1 %.2f)\n", wall, per[0], per[1]);
        printf("[probe6] slowdown dev0=%.2fx dev1=%.2fx\n", per[0] / single[0], per[1] / single[1]);
    } catch (const std::exception& e) {
        printf("[probe6] EXCEPTION: %s\n", e.what());
        return 2;
    }
    return 0;
}