// probe4: standalone reproducer for the peer-context NF4 GEMM.
// Builds the same dispatch the model hits for linear_o_proj (M rows, N=2048, K=4096,
// BF16 absmax, group_size 64) on each A770 separately and byte-compares the outputs.
//   probe4 [M] [N] [K] [order]   order 0: dev0 then dev1, 1: dev1 then dev0
#include <sycl/sycl.hpp>
#include <aurex/context.hpp>
#include <aurex/ops.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>

static inline uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}
static inline float from_bf16(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Aligned {
    char* raw = nullptr;
    void* ptr = nullptr;
    size_t bytes = 0;
    sycl::queue* q = nullptr;
    void alloc(sycl::queue& qq, size_t n, size_t align) {
        q = &qq;
        bytes = n;
        raw = sycl::malloc_device<char>(n + align, qq);
        uintptr_t a = reinterpret_cast<uintptr_t>(raw);
        uintptr_t base = (a + align - 1) & ~(uintptr_t)(align - 1);
        ptr = raw + (base - a);
    }
    void free_mem() { if (raw && q) sycl::free(raw, *q); raw = nullptr; }
};

int main(int argc, char** argv) {
    const int M = argc > 1 ? std::atoi(argv[1]) : 1001;
    const int N = argc > 2 ? std::atoi(argv[2]) : 2048;
    const int K = argc > 3 ? std::atoi(argv[3]) : 4096;
    const int order = argc > 4 ? std::atoi(argv[4]) : 0;

    std::vector<sycl::device> gpus;
    std::vector<sycl::device> others;
    for (auto& plat : sycl::platform::get_platforms()) {
        const bool is_l0 = plat.get_backend() == sycl::backend::ext_oneapi_level_zero;
        for (auto& d : plat.get_devices()) {
            if (!d.is_gpu()) continue;
            (is_l0 ? gpus : others).push_back(d);
        }
    }
    for (auto& d : others) { if (gpus.size() >= 2) break; gpus.push_back(d); }
    if (gpus.size() < 2) {
        printf("need 2 L0 GPUs, got %zu\n", gpus.size());
        for (auto& plat : sycl::platform::get_platforms()) {
            printf("platform: %s backend=%d\n", plat.get_info<sycl::info::platform::name>().c_str(),
                   static_cast<int>(plat.get_backend()));
            for (auto& d : plat.get_devices()) {
                printf("  dev: %s gpu=%d\n", d.get_info<sycl::info::device::name>().c_str(),
                       static_cast<int>(d.is_gpu()));
            }
        }
        return 1;
    }
    printf("M=%d N=%d K=%d order=%d\n", M, N, K, order);

    // host-side deterministic inputs
    std::vector<uint16_t> hA(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < hA.size(); ++i) {
        const float col = static_cast<float>(i % static_cast<size_t>(K)) * 0.017f;
        const float row = static_cast<float>(i / static_cast<size_t>(K)) * 0.37f;
        hA[i] = to_bf16(std::sin(col + row) * 0.75f);
    }
    std::vector<uint8_t> hW(static_cast<size_t>(N) * (K / 2));
    uint32_t s = 12345u;
    for (size_t i = 0; i < hW.size(); ++i) { s = s * 1664525u + 1013904223u; hW[i] = static_cast<uint8_t>(s >> 24); }
    const int groups = K / 64;
    std::vector<uint16_t> hS(static_cast<size_t>(N) * groups);
    for (size_t i = 0; i < hS.size(); ++i) hS[i] = to_bf16(0.01f + 0.002f * static_cast<float>(i % 17));

    std::vector<std::vector<uint16_t>> outC(2);

    int devs[2] = {0, 1};
    if (order == 1) { devs[0] = 1; devs[1] = 0; }

    for (int step = 0; step < 2; ++step) {
        const int di = devs[step];
        try {
            aurex::Context ctx(gpus[di]);
            sycl::queue& q = ctx.sycl_queue();
            Aligned a, w, sc, c;
            a.alloc(q, hA.size() * 2, 64);
            w.alloc(q, hW.size(), 64);
            sc.alloc(q, hS.size() * 2, 64);
            c.alloc(q, static_cast<size_t>(M) * N * 2, 64);
            q.memcpy(a.ptr, hA.data(), hA.size() * 2);
            q.memcpy(w.ptr, hW.data(), hW.size());
            q.memcpy(sc.ptr, hS.data(), hS.size() * 2);
            q.wait();
            printf("dev%d (%s) A=%p W=%p S=%p C=%p\n", di,
                   gpus[di].get_info<sycl::info::device::name>().c_str(),
                   a.ptr, w.ptr, sc.ptr, c.ptr);
            auto A = aurex::TensorView::make_2d(a.ptr, M, K, aurex::DType::BF16);
            auto W = aurex::TensorView::make_2d(w.ptr, N, K / 2, aurex::DType::U8);
            auto S = aurex::TensorView::make_2d(sc.ptr, N, groups, aurex::DType::BF16);
            auto C = aurex::TensorView::make_2d(c.ptr, M, N, aurex::DType::BF16);
            aurex::gemm_nf4_bf16(ctx, A, W, S, C, 64, nullptr);
            q.wait_and_throw();
            outC[step].resize(static_cast<size_t>(M) * N);
            q.memcpy(outC[step].data(), c.ptr, outC[step].size() * 2).wait();
            printf("dev%d gemm ok\n", di);
            a.free_mem(); w.free_mem(); sc.free_mem(); c.free_mem();
        } catch (const std::exception& e) {
            printf("dev%d FAILED: %s\n", di, e.what());
        }
    }

    const int ref = (order == 0) ? 0 : 1;   // primary is always device 0's result
    const int oth = (order == 0) ? 1 : 0;
    if (outC[ref].empty() || outC[oth].empty()) { printf("missing outputs\n"); return 1; }
    size_t ndiff = 0, first = SIZE_MAX;
    std::vector<int> bad_rows(M, 0);
    for (int r = 0; r < M; ++r) {
        for (int k = 0; k < N; ++k) {
            size_t idx = static_cast<size_t>(r) * N + k;
            if (outC[ref][idx] != outC[oth][idx]) {
                ++ndiff; ++bad_rows[r];
                if (first == SIZE_MAX) first = idx;
            }
        }
    }
    int rows_bad = 0;
    for (int r = 0; r < M; ++r) if (bad_rows[r]) ++rows_bad;
    printf("elems=%zu ndiff=%zu first=%zu rows_bad=%d/%d\n",
           outC[ref].size(), ndiff, first, rows_bad, M);
    printf("row0 equal=%d\n", std::memcmp(outC[ref].data(), outC[oth].data(), static_cast<size_t>(N) * 2) == 0);
    // sample values
    printf("ref[0..3]=%.4f %.4f %.4f %.4f\n", from_bf16(outC[ref][0]), from_bf16(outC[ref][1]),
           from_bf16(outC[ref][2]), from_bf16(outC[ref][3]));
    printf("oth[0..3]=%.4f %.4f %.4f %.4f\n", from_bf16(outC[oth][0]), from_bf16(outC[oth][1]),
           from_bf16(outC[oth][2]), from_bf16(outC[oth][3]));
    if (M > 1) {
        size_t o = static_cast<size_t>(N);
        printf("ref row1[0..3]=%.4f %.4f %.4f %.4f\n", from_bf16(outC[ref][o]), from_bf16(outC[ref][o+1]),
               from_bf16(outC[ref][o+2]), from_bf16(outC[ref][o+3]));
        printf("oth row1[0..3]=%.4f %.4f %.4f %.4f\n", from_bf16(outC[oth][o]), from_bf16(outC[oth][o+1]),
               from_bf16(outC[oth][o+2]), from_bf16(outC[oth][o+3]));
    }
    return ndiff ? 2 : 0;
}
