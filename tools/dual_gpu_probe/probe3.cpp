// Dual-GPU probe v3: does a device allocation in a SECOND Level Zero context
// wedge the PRIMARY's kernels later?  The primary keeps a sustained kernel loop
// running while the peer allocates, so the "allocation while the other card is
// mid-flight" window is actually exercised.
//   probe3 <mode> [peer_mb] [alloc_at_seconds]
//   mode 1: no peer allocation (control)
//   mode 2: peer allocation before the loop starts
//   mode 3: peer allocation once the loop has been running alloc_at_seconds
//   mode 4: peer allocation + memset + sync at alloc_at_seconds
#include <sycl/sycl.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

using clk = std::chrono::high_resolution_clock;
static double secs(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

int main(int argc, char** argv) {
    const int mode = argc > 1 ? std::atoi(argv[1]) : 1;
    const size_t peer_mb = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 256;
    const double alloc_at = argc > 3 ? std::atof(argv[3]) : 1.0;

    std::vector<sycl::device> gpus;
    for (auto& plat : sycl::platform::get_platforms()) {
        if (plat.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
        for (auto& d : plat.get_devices()) if (d.is_gpu()) gpus.push_back(d);
    }
    if (gpus.size() < 2) { printf("need 2 L0 GPUs, got %zu\n", gpus.size()); return 1; }

    sycl::context pctx(gpus[0]);
    sycl::queue pq(pctx, gpus[0], sycl::property::queue::in_order{});
    sycl::context sctx(gpus[1]);
    sycl::queue sq(sctx, gpus[1], sycl::property::queue::in_order{});
    printf("mode=%d peer_mb=%zu alloc_at=%.2fs\n", mode, peer_mb, alloc_at);

    const size_t N = 65536;
    const int inner = 512;
    float* pbuf = sycl::malloc_device<float>(N, pq);
    pq.memset(pbuf, 0, N * sizeof(float)).wait();

    float* sbuf = nullptr;
    auto peer_alloc = [&]() {
        try {
            const size_t bytes = peer_mb * 1024ull * 1024ull;
            sbuf = sycl::malloc_device<float>(bytes / sizeof(float), sq);
            printf("peer alloc %zuMB ok ptr=%p\n", peer_mb, (void*)sbuf);
            if (mode == 5) {
                sq.parallel_for(sycl::range<1>(1024), [=](sycl::id<1> i) { sbuf[i] = 1.0f; });
                sq.wait_and_throw();
                printf("peer first kernel ok`n");
            }
            if (mode == 4) {
                sq.memset(sbuf, 1, bytes).wait();
                printf("peer memset+sync ok\n");
            }
        } catch (const std::exception& e) {
            printf("peer alloc failed: %s\n", e.what());
        }
    };

    if (mode == 2) peer_alloc();

    const auto t0 = clk::now();
    bool alloc_done = (mode == 1 || mode == 2);
    int bad = 0;
    double worst = 0.0;
    int iters = 0;
    while (secs(t0, clk::now()) < 4.0) {
        if (!alloc_done && secs(t0, clk::now()) >= alloc_at) { peer_alloc(); alloc_done = true; }
        const auto a = clk::now();
        try {
            pq.parallel_for(sycl::range<1>(N), [=](sycl::id<1> i) {
                float x = pbuf[i];
                for (int k = 0; k < inner; ++k) x = sycl::fma(x, 1.0000001f, 1e-7f);
                pbuf[i] = x;
            });
            pq.wait_and_throw();
        } catch (const std::exception& e) {
            printf("FAIL at it=%d t=%.3fs: %s\n", iters, secs(t0, clk::now()), e.what());
            bad = 1;
            break;
        }
        const double d = secs(a, clk::now());
        if (d > worst) worst = d;
        ++iters;
    }
    if (!bad) printf("ran %d iterations in %.2fs, worst=%.3fs\n", iters, secs(t0, clk::now()), worst);
    sycl::free(pbuf, pq);
    if (sbuf) sycl::free(sbuf, sq);
    return bad;
}
