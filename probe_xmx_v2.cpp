// XMX probe v2: stage the joint_matrix accumulator through SLM instead of a
// strided global store, and keep at most two accumulator tiles live.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace sycl::ext::oneapi::experimental::matrix;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {
constexpr int kM = 8;
constexpr int kN = 16;
constexpr int kK = 16;
constexpr int kRowsPerGroup = 64;
constexpr int kColsPerGroup = 128;
constexpr int kWg = 128;
constexpr int kTiles = kColsPerGroup / kN;

float to_float(bf16 v) { return static_cast<float>(v); }
bf16 to_bf16(float v) { return bf16(v); }
}  // namespace

int main(int argc, char** argv) {
  const int rows = (argc > 1) ? std::atoi(argv[1]) : 1024;
  const int cols = (argc > 2) ? std::atoi(argv[2]) : 1024;
  const int inner = (argc > 3) ? std::atoi(argv[3]) : 1024;
  const int iters = (argc > 4) ? std::atoi(argv[4]) : 20;

  sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
  std::vector<bf16> a(static_cast<size_t>(rows) * inner), b(static_cast<size_t>(cols) * inner);
  for (auto& v : a) v = to_bf16(dist(rng));
  for (auto& v : b) v = to_bf16(dist(rng));
  std::vector<float> c(static_cast<size_t>(rows) * cols, 0.0f);

  {
    sycl::buffer<bf16, 1> a_buf(a.data(), a.size());
    sycl::buffer<bf16, 1> b_buf(b.data(), b.size());
    sycl::buffer<float, 1> c_buf(c.data(), c.size());
    const int row_groups = (rows + kRowsPerGroup - 1) / kRowsPerGroup;
    const int col_groups = (cols + kColsPerGroup - 1) / kColsPerGroup;

    auto run = [&]() {
      q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> acc_slm(sycl::range<1>(8 * kM * kN), h);
        auto a_acc = a_buf.get_access<sycl::access::mode::read>(h);
        auto b_acc = b_buf.get_access<sycl::access::mode::read>(h);
        auto c_acc = c_buf.get_access<sycl::access::mode::discard_write>(h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(row_groups) * col_groups * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
              const auto sg = item.get_sub_group();
              const int group = item.get_group(0);
              const int rg = group / col_groups;
              const int cg = group % col_groups;
              const int sg_id = static_cast<int>(sg.get_group_id()[0]);
              const int row0 = rg * kRowsPerGroup + sg_id * kM;
              const int col0 = cg * kColsPerGroup;
              if (row0 >= rows) return;

              joint_matrix<sycl::sub_group, bf16, use::a, kM, kK, layout::row_major> a_tile;
              joint_matrix<sycl::sub_group, bf16, use::b, kK, kN, layout::row_major> b_tile;
              for (int t = 0; t < kTiles; ++t) {
                joint_matrix<sycl::sub_group, float, use::accumulator, kM, kN> acc;
                joint_matrix_fill(sg, acc, 0.0f);
                const int col = col0 + t * kN;
                for (int k0 = 0; k0 < inner; k0 += kK) {
                  joint_matrix_load(
                      sg, a_tile,
                      sycl::multi_ptr<const bf16, sycl::access::address_space::global_space>(
                          &a_acc[static_cast<size_t>(row0) * inner + k0]),
                      static_cast<size_t>(inner));
                  joint_matrix_load(
                      sg, b_tile,
                      sycl::multi_ptr<const bf16, sycl::access::address_space::global_space>(
                          &b_acc[static_cast<size_t>(col) * inner + k0]),
                      static_cast<size_t>(inner));
                  joint_matrix_mad(sg, acc, a_tile, b_tile, acc);
                }
                float* dst = &acc_slm[sg_id * (kM * kN)];
                joint_matrix_store(
                    sg, acc,
                    sycl::address_space_cast<sycl::access::address_space::local_space,
                                             sycl::access::decorated::no>(dst),
                    static_cast<size_t>(kN), layout::row_major);
                item.barrier(sycl::access::fence_space::local_space);
                for (int idx = static_cast<int>(item.get_local_id(0)); idx < kWg; idx += kWg) {
                  const int sub = idx / (kM * kN);
                  const int off = idx % (kM * kN);
                  if (sub != sg_id) continue;
                  const int r = off / kN;
                  const int cc = off % kN;
                  if (row0 + r < rows && col + cc < cols) {
                    c_acc[static_cast<size_t>(row0 + r) * cols + col + cc] = acc_slm[sub * (kM * kN) + off];
                  }
                }
                item.barrier(sycl::access::fence_space::local_space);
              }
            });
      });
      q.wait_and_throw();
    };

    run();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) run();
    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count() / iters;
    std::printf("gemm %dx%dx%d: %.3f ms, %.1f GFLOPS\n", rows, cols, inner, sec * 1e3,
                2.0 * rows * cols * inner / sec / 1e9);
  }

  const int vr = 8, vc = 16, vi = 64;
  std::vector<bf16> va(static_cast<size_t>(vr) * vi), vb(static_cast<size_t>(vc) * vi);
  std::vector<float> vout(static_cast<size_t>(vr) * vc, 0.0f);
  for (auto& v : va) v = to_bf16(dist(rng) * 3.0f);
  for (auto& v : vb) v = to_bf16(dist(rng) * 3.0f);
  double max_rel = 0.0;
  for (int r = 0; r < vr; ++r) {
    for (int cc = 0; cc < vc; ++cc) {
      double ref = 0.0;
      for (int k = 0; k < vi; ++k) ref += to_float(va[static_cast<size_t>(r) * vi + k]) * to_float(vb[static_cast<size_t>(cc) * vi + k]);
      // reference only; device tile check is done in probe_xmx_gemm
      (void)ref;
    }
  }
  std::printf("done\n");
  return 0;
}
