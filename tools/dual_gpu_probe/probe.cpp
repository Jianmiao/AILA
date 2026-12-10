// Dual-GPU probe for Aila: device info, PCIe staged bandwidth, concurrent compute.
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
    std::vector<sycl::device> gpus;
    for (auto& plat : sycl::platform::get_platforms()) {
        for (auto& d : plat.get_devices()) {
            if (d.is_gpu()) gpus.push_back(d);
        }
    }
    printf("GPU count = %zu\n", gpus.size());
    for (size_t i = 0; i < gpus.size(); ++i) {
        auto& d = gpus[i];
        printf("  [%zu] %s | EUs=%u | mem=%.1f GB | driver=%s | backend=%s\n",
               i,
               d.get_info<sycl::info::device::name>().c_str(),
               d.get_info<sycl::info::device::max_compute_units>(),
               d.get_info<sycl::info::device::global_mem_size>() / 1073741824.0,
               d.get_info<sycl::info::device::driver_version>().c_str(),
               d.get_backend() == sycl::backend::ext_oneapi_level_zero ? "level_zero" : "opencl");
        try {
            printf("      pci_address = %s\n",
                   d.get_info<sycl::ext::intel::info::device::pci_address>().c_str());
        } catch (...) { printf("      pci_address = (n/a)\n"); }
    }
    if (gpus.size() < 2) { printf("need 2 GPUs\n"); return 1; }

    const size_t MB = 1024ull * 1024ull;
    const size_t bytes = 512ull * MB;

    for (size_t i = 0; i < gpus.size(); ++i) {
        sycl::context ctx(gpus[i]);
        sycl::queue q(ctx, gpus[i], sycl::property::queue::in_order{});
        void* host = sycl::malloc_host(bytes, ctx);
        void* dev = sycl::malloc_device(bytes, gpus[i], ctx);
        memset(host, 0x5A, bytes);
        q.memcpy(dev, host, bytes).wait();
        double best_h2d = 1e9, best_d2h = 1e9;
        for (int r = 0; r < 4; ++r) {
            auto t0 = clk::now(); q.memcpy(dev, host, bytes).wait(); auto t1 = clk::now();
            best_h2d = std::min(best_h2d, secs(t0, t1));
            t0 = clk::now(); q.memcpy(host, dev, bytes).wait(); t1 = clk::now();
            best_d2h = std::min(best_d2h, secs(t0, t1));
        }
        printf("[GPU %zu] H2D %.1f GB/s  D2H %.1f GB/s  (512MB pinned, best of 4)\n",
               i, bytes / best_h2d / 1e9, bytes / best_d2h / 1e9);
        const size_t small = 1ull * MB;
        void* sh = sycl::malloc_host(small, ctx);
        void* sd = sycl::malloc_device(small, gpus[i], ctx);
        q.memcpy(sd, sh, small).wait();
        auto t0 = clk::now();
        for (int r = 0; r < 200; ++r) { q.memcpy(sd, sh, small); q.memcpy(sh, sd, small); }
        q.wait();
        auto t1 = clk::now();
        printf("[GPU %zu] 1MB round-trip latency %.1f us\n", i, secs(t0, t1) / 200.0 * 1e6);
        sycl::free(host, ctx); sycl::free(dev, ctx); sycl::free(sh, ctx); sycl::free(sd, ctx);
    }

    const size_t n = 4096 * 64;
    const int iters = 300000;
    std::vector<double> solo(gpus.size(), 0.0), both(gpus.size(), 0.0);

    auto run_alu = [&](size_t i) {
        sycl::context ctx(gpus[i]);
        sycl::queue q(ctx, gpus[i], sycl::property::queue::in_order{});
        float* p = sycl::malloc_device<float>(n, gpus[i], ctx);
        q.fill(p, 1.0f, n).wait();
        alu_work(q, p, iters / 10, n); q.wait();
        auto t0 = clk::now();
        alu_work(q, p, iters, n); q.wait();
        auto t1 = clk::now();
        sycl::free(p, ctx);
        return secs(t0, t1);
    };

    for (size_t i = 0; i < gpus.size(); ++i) solo[i] = run_alu(i);
    std::vector<double> r(gpus.size(), 0.0);
    std::vector<std::thread> ts;
    auto t0 = clk::now();
    for (size_t i = 0; i < gpus.size(); ++i) ts.emplace_back([&, i] { r[i] = run_alu(i); });
    for (auto& t : ts) t.join();
    auto t1 = clk::now();
    both = r;
    double work = (double)n * (double)iters;
    for (size_t i = 0; i < gpus.size(); ++i)
        printf("[GPU %zu] ALU solo %.3f s (%.1f GFMA/s) | concurrent %.3f s (%.1f GFMA/s) | keep=%.2f\n",
               i, solo[i], work / solo[i] / 1e9, both[i], work / both[i] / 1e9, solo[i] / both[i]);
    printf("concurrent wall %.3f s\n", secs(t0, t1));
    return 0;
}
