// probe5: does a second A770 actually add throughput?
// Runs the same bf16 GEMM on dev0 only, dev1 only, then both concurrently from two
// host threads, and reports per-run milliseconds. If concurrent ~= single, the two
// devices serialize (driver submission lock) and layer-split can never beat one card.
//   probe5 [M] [N] [K] [iters] [mode]   mode 0: all three phases, 1: concurrent only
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

struct Buf {
    void* p = nullptr;
    size_t bytes = 0;
    sycl::queue* q = nullptr;
    void alloc(sycl::queue& qq, size_t n) { q = &qq; bytes = n; p = sycl::malloc_device(n, qq); }
    void release() { if (p && q) { sycl::free(p, *q); p = nullptr; } }
};

struct Case {
    Buf a, b, c;
    aurex::Context* ctx = nullptr;
    int M = 0, N = 0, K = 0;
    void build(aurex::Context& c0, int Mm, int Nn, int Kk) {
        ctx = &c0; M = Mm; N = Nn; K = Kk;
        sycl::queue& q = c0.sycl_queue();
        a.alloc(q, size_t(M) * K * 2);
        b.alloc(q, size_t(K) * N * 2);
        c.alloc(q, size_t(M) * N * 2);
        std::vector<uint16_t> hb(size_t(K) * N);
        for (size_t i = 0; i < hb.size(); ++i) hb[i] = to_bf16(0.01f);
        q.memset(a.p, 0, a.bytes);
        q.memcpy(b.p, hb.data(), b.bytes).wait();
        q.memset(c.p, 0, c.bytes);
        q.wait();
    }
    // returns milliseconds per iteration
    double run(int iters) {
        sycl::queue& q = ctx->sycl_queue();
        auto A = aurex::TensorView::make_2d(a.p, M, K, aurex::DType::BF16);
        auto B = aurex::TensorView::make_2d(b.p, K, N, aurex::DType::BF16);
        auto C = aurex::TensorView::make_2d(c.p, M, N, aurex::DType::BF16);
        aurex::gemm_bf16(*ctx, A, B, C, 1.0f, 0.0f);  // warm up / JIT
        q.wait_and_throw();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) aurex::gemm_bf16(*ctx, A, B, C, 1.0f, 0.0f);
        q.wait_and_throw();
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    }
    ~Case() { a.release(); b.release(); c.release(); }
};

int main(int argc, char** argv) {
    const int M = argc > 1 ? std::atoi(argv[1]) : 8192;
    const int N = argc > 2 ? std::atoi(argv[2]) : 2048;
    const int K = argc > 3 ? std::atoi(argv[3]) : 2048;
    const int iters = argc > 4 ? std::atoi(argv[4]) : 8;

    std::vector<sycl::device> gpus;
    for (auto& plat : sycl::platform::get_platforms()) {
        if (plat.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
        for (auto& d : plat.get_devices()) if (d.is_gpu()) gpus.push_back(d);
    }
    if (gpus.size() < 2) { printf("need 2 L0 GPUs, got %zu\n", gpus.size()); return 1; }
    printf("M=%d N=%d K=%d iters=%d\n", M, N, K, iters);

    double single[2] = {0, 0}, concurrent = 0;
    for (int d = 0; d < 2; ++d) {
        aurex::Context ctx(gpus[d]);
        Case c;
        c.build(ctx, M, N, K);
        single[d] = c.run(iters);
        printf("dev%d alone: %.2f ms/iter\n", d, single[d]);
        fflush(stdout);
    }
    {
        aurex::Context ctx0(gpus[0]);
        aurex::Context ctx1(gpus[1]);
        Case c0, c1;
        c0.build(ctx0, M, N, K);
        c1.build(ctx1, M, N, K);
        // warm both so JIT is out of the measurement
        c0.run(1); c1.run(1);
        double per[2] = {0, 0};
        auto t0 = std::chrono::steady_clock::now();
        std::thread t0th([&] { per[0] = c0.run(iters); });
        std::thread t1th([&] { per[1] = c1.run(iters); });
        t0th.join(); t1th.join();
        auto t1 = std::chrono::steady_clock::now();
        concurrent = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        printf("concurrent: wall %.2f ms/iter (dev0 %.2f, dev1 %.2f)\n", concurrent, per[0], per[1]);
        printf("speedup vs best single: %.2fx\n",
               (single[0] < single[1] ? single[0] : single[1]) / concurrent);
    }
    return 0;
}