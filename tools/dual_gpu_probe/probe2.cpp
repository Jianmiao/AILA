// Dual-GPU probe v2: shared context, cross-card latency/bandwidth via host staging,
// sustained dual-card compute (power/thermal), simultaneous H2D.
#include <sycl/sycl.hpp>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>
#include <algorithm>

using clk = std::chrono::high_resolution_clock;
static double secs(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}
static void alu_work(sycl::queue& q, float* p, int iters, size_t n) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        float x = p[i];
        for (int k = 0; k < iters; ++k) x = sycl::fma(x, 1.0000001f, 1e-7f);
        p[i] = x;
    });
}

int main() {
    // two distinct L0 GPUs
    std::vector<sycl::device> gpus;
    for (auto& plat : sycl::platform::get_platforms()) {
        if (plat.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
        for (auto& d : plat.get_devices()) if (d.is_gpu()) gpus.push_back(d);
    }
    if (gpus.size() < 2) { printf("need 2 L0 GPUs, got %zu\n", gpus.size()); return 1; }
    printf("L0 GPUs: %zu\n", gpus.size());
    for (size_t i = 0; i < gpus.size(); ++i)
        printf("  [%zu] pci=%s\n", i, gpus[i].get_info<sycl::ext::intel::info::device::pci_address>().c_str());

    sycl::context ctx({gpus[0], gpus[1]});
    sycl::queue q0(ctx, gpus[0], sycl::property::queue::in_order{});
    sycl::queue q1(ctx, gpus[1], sycl::property::queue::in_order{});
    printf("shared context OK, devices in ctx = %zu\n", ctx.get_devices().size());

    const size_t KB = 1024ull, MB = 1024ull * KB;

    // ---------- 1. 4KB cross-card hop latency (one ping-pong = 2 hops) ----------
    for (int rep = 0; rep < 2; ++rep) {
        const size_t sz = 4 * KB;
        unsigned char* h = (unsigned char*)sycl::malloc_host(sz, ctx);
        unsigned char* d0 = (unsigned char*)sycl::malloc_device(sz, gpus[0], ctx);
        unsigned char* d1 = (unsigned char*)sycl::malloc_device(sz, gpus[1], ctx);
        memset(h, 1, sz);
        q0.memcpy(d0, h, sz).wait();
        q1.memcpy(d1, h, sz).wait();
        const int N = 500;
        auto t0 = clk::now();
        for (int i = 0; i < N; ++i) {
            q0.memcpy(h, d0, sz);   // dev0 -> host
            q1.memcpy(d1, h, sz);   // host -> dev1
            q1.memcpy(h, d1, sz);   // dev1 -> host
            q0.memcpy(d0, h, sz);   // host -> dev0
        }
        q0.wait(); q1.wait();
        auto t1 = clk::now();
        double us = secs(t0, t1) / N * 1e6;
        printf("[cross] 4KB 4-hop round trip %.1f us  -> %.1f us per hop\n", us, us / 4.0);
        sycl::free(h, ctx); sycl::free(d0, ctx); sycl::free(d1, ctx);
    }

    // ---------- 2. big cross-card copy, serial vs double-buffered ----------
    const size_t big = 256 * MB;
    const size_t chunk = 8 * MB;
    unsigned char* hb = (unsigned char*)sycl::malloc_host(big, ctx);
    unsigned char* a0 = (unsigned char*)sycl::malloc_device(big, gpus[0], ctx);
    unsigned char* a1 = (unsigned char*)sycl::malloc_device(big, gpus[1], ctx);
    memset(hb, 2, big);
    q0.memcpy(a0, hb, big).wait();
    // serial: whole-buffer through host
    auto t0 = clk::now();
    q0.memcpy(hb, a0, big); q0.wait();
    q1.memcpy(a1, hb, big); q1.wait();
    auto t1 = clk::now();
    printf("[cross] 256MB dev0->host->dev1 serial: %.3f s -> %.2f GB/s effective\n",
           secs(t0, t1), big / secs(t0, t1) / 1e9);
    // chunked interleaved
    t0 = clk::now();
    for (size_t off = 0; off < big; off += chunk) {
        q0.memcpy(hb + off, a0 + off, chunk);
        q1.memcpy(a1 + off, hb + off, chunk);
    }
    q0.wait(); q1.wait();
    t1 = clk::now();
    printf("[cross] 256MB chunked(8MB) : %.3f s -> %.2f GB/s effective\n",
           secs(t0, t1), big / secs(t0, t1) / 1e9);

    // ---------- 3. simultaneous H2D to both ----------
    {
        size_t sz = 512 * MB;
        unsigned char* hh = (unsigned char*)sycl::malloc_host(sz, ctx);
        unsigned char* b0 = (unsigned char*)sycl::malloc_device(sz, gpus[0], ctx);
        unsigned char* b1 = (unsigned char*)sycl::malloc_device(sz, gpus[1], ctx);
        memset(hh, 3, sz);
        q0.memcpy(b0, hh, sz).wait();
        auto s0 = clk::now(); q0.memcpy(b0, hh, sz); q0.wait(); auto s1 = clk::now();
        printf("[simul] dev0 alone H2D 512MB %.2f GB/s\n", sz / secs(s0, s1) / 1e9);
        auto s2 = clk::now();
        q0.memcpy(b0, hh, sz);
        q1.memcpy(b1, hh, sz);
        q0.wait(); q1.wait();
        auto s3 = clk::now();
        printf("[simul] both H2D 512MB each: %.3f s -> %.2f GB/s aggregate\n",
               secs(s2, s3), 2.0 * sz / secs(s2, s3) / 1e9);
        sycl::free(hh, ctx); sycl::free(b0, ctx); sycl::free(b1, ctx);
    }

    // ---------- 4. sustained dual ALU (~10s each) ----------
    {
        const size_t n = 4096 * 128;
        const int iters = 200000;
        auto run = [&](size_t i, int reps) {
            sycl::queue& q = (i == 0) ? q0 : q1;
            float* p = sycl::malloc_device<float>(n, gpus[i], ctx);
            q.fill(p, 1.0f, n).wait();
            alu_work(q, p, iters / 20, n); q.wait();
            auto s = clk::now();
            for (int r = 0; r < reps; ++r) alu_work(q, p, iters, n);
            q.wait();
            auto e = clk::now();
            sycl::free(p, ctx);
            return secs(s, e);
        };
        double solo0 = run(0, 40);
        double solo1 = run(1, 40);
        double r0 = 0, r1 = 0;
        auto s = clk::now();
        std::thread th([&] { r1 = run(1, 40); });
        r0 = run(0, 40);
        th.join();
        auto e = clk::now();
        double work = (double)n * iters * 40;
        printf("[sustain] solo dev0 %.2f s (%.2f TFMA/s) | solo dev1 %.2f s (%.2f TFMA/s)\n",
               solo0, work / solo0 / 1e12, solo1, work / solo1 / 1e12);
        printf("[sustain] concurrent dev0 %.2f s (%.2f TFMA/s) dev1 %.2f s (%.2f TFMA/s) wall %.2f s\n",
               r0, work / r0 / 1e12, r1, work / r1 / 1e12, secs(s, e));
        printf("[sustain] keep = %.2f / %.2f  -> aggregate %.2fx\n",
               solo0 / r0, solo1 / r1, (work / r0 + work / r1) / (work / std::max(solo0, solo1)));
    }
    return 0;
}
