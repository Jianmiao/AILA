// Standalone XMX (joint_matrix) GEMM probe for the Arc A770.
// Measures bf16 x bf16 -> fp32 throughput and checks a small tile against a
// scalar reference so a wrong layout cannot masquerade as a fast kernel.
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
constexpr int kRowsPerGroup = 64;   // 8 sub-groups x 8 rows
constexpr int kColsPerGroup = 128;  // 8 tiles of N
constexpr int kWg = 128;

float to_float(bf16 v) { return static_cast<float>(v); }
bf16 to_bf16(float v) { return bf16(v); }

// C[MxN] = A[MxK] * B[KxN], one work-group computes kRowsPerGroup x kColsPerGroup.
void gemm_ref(const std::vector<bf16>& a, const std::vector<bf16>& b, std::vector<float>& c,
              int rows, int cols, int inner) {
  for (int r = 0; r < rows; ++r) {
    for (int col = 0; col < cols; ++col) {
      float acc = 0.0f;
      for (int k = 0; k < inner; ++k) {
        acc += to_float(a[static_cast<size_t>(r) * inner + k]) *
               to_float(b[static_cast<size_t>(col) * inner + k]);
      }
      c[static_cast<size_t>(r) * cols + col] = acc;
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  const int rows = (argc > 1) ? std::atoi(argv[1]) : 1024;
  const int cols = (argc > 2) ? std::atoi(argv[2]) : 1024;
  const int inner = (argc > 3) ? std::atoi(argv[3]) : 1024;
  const int iters = (argc > 4) ? std::atoi(argv[4]) : 20;

  sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  std::mt19937 rng(1234);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<bf16> a(static_cast<size_t>(rows) * inner);
  std::vector<bf16> b(static_cast<size_t>(cols) * inner);
  for (auto& v : a) v = to_bf16(dist(rng) * 0.1f);
  for (auto& v : b) v = to_bf16(dist(rng) * 0.1f);
  std::vector<float> c(static_cast<size_t>(rows) * cols, 0.0f);

  {
    sycl::buffer<bf16, 1> a_buf(a.data(), a.size());
    sycl::buffer<bf16, 1> b_buf(b.data(), b.size());
    sycl::buffer<float, 1> c_buf(c.data(), c.size());

    auto run = [&](bool timed) {
      const int row_groups = (rows + kRowsPerGroup - 1) / kRowsPerGroup;
      const int col_groups = (cols + kColsPerGroup - 1) / kColsPerGroup;
      q.submit([&](sycl::handler& h) {
        auto a_acc = a_buf.get_access<sycl::access::mode::read>(h);
        auto b_acc = b_buf.get_access<sycl::access::mode::read>(h);
        auto c_acc = c_buf.get_access<sycl::access::mode::read_write>(h);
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
              joint_matrix<sycl::sub_group, float, use::accumulator, kM, kN> acc[kColsPerGroup / kN];
              #pragma unroll
              for (int t = 0; t < kColsPerGroup / kN; ++t) joint_matrix_fill(sg, acc[t], 0.0f);

              for (int k0 = 0; k0 < inner; k0 += kK) {
                const bf16* a_ptr = &a_acc[static_cast<size_t>(row0) * inner + k0];
                joint_matrix_load(sg, a_tile,
                                  sycl::multi_ptr<const bf16, sycl::access::address_space::global_space>(a_ptr),
                                  static_cast<size_t>(inner));
                #pragma unroll
                for (int t = 0; t < kColsPerGroup / kN; ++t) {
                  const int col = col0 + t * kN;
                  const bf16* b_ptr = &b_acc[static_cast<size_t>(col) * inner + k0];
                  joint_matrix_load(sg, b_tile,
                                    sycl::multi_ptr<const bf16, sycl::access::address_space::global_space>(b_ptr),
                                    static_cast<size_t>(inner));
                  joint_matrix_mad(sg, acc[t], a_tile, b_tile, acc[t]);
                }
              }
              #pragma unroll
              for (int t = 0; t < kColsPerGroup / kN; ++t) {
                const int col = col0 + t * kN;
                float* dst = &c_acc[static_cast<size_t>(row0) * cols + col];
                joint_matrix_store(sg, acc[t],
                                   sycl::multi_ptr<float, sycl::access::address_space::global_space>(dst),
                                   static_cast<size_t>(cols), layout::row_major);
              }
            });
      });
      q.wait_and_throw();
    };

    run(false);  // warm-up / JIT
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) run(true);
    const auto t1 = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(t1 - t0).count() / iters;
    const double flops = 2.0 * rows * cols * inner;
    std::printf("joint_matrix gemm %dx%dx%d: %.3f ms, %.1f GFLOPS\n", rows, cols, inner,
                seconds * 1e3, flops / seconds / 1e9);
  }

  // correctness on a small tile
  const int vr = 16, vc = 32, vi = 64;
  std::vector<bf16> va(static_cast<size_t>(vr) * vi), vb(static_cast<size_t>(vc) * vi);
  std::vector<float> vc_out(static_cast<size_t>(vr) * vc, 0.0f), vc_ref(static_cast<size_t>(vr) * vc, 0.0f);
  for (auto& v : va) v = to_bf16(dist(rng));
  for (auto& v : vb) v = to_bf16(dist(rng));
  {
    sycl::buffer<bf16, 1> a_buf(va.data(), va.size());
    sycl::buffer<bf16, 1> b_buf(vb.data(), vb.size());
    sycl::buffer<float, 1> c_buf(vc_out.data(), vc_out.size());
    q.submit([&](sycl::handler& h) {
      auto a_acc = a_buf.get_access<sycl::access::mode::read>(h);
      auto b_acc = b_buf.get_access<sycl::access::mode::read>(h);
      auto c_acc = c_buf.get_access<sycl::access::mode::discard_write>(h);
      h.parallel_for(
          sycl::nd_range<1>(static_cast<size_t>(kWg), kWg),
          [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = item.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_id()[0]);
            if (sg_id != 0) return;
            joint_matrix<sycl::sub_group, bf16, use::a, kM, kK, layout::row_major> a_tile;
            joint_matrix<sycl::sub_group, bf16, use::b, kK, kN, layout::row_major> b_tile;
            joint_matrix<sycl::sub_group, float, use::accumulator, kM, kN> acc;
            joint_matrix_fill(sg, acc, 0.0f);
            for (int k0 = 0; k0 < vi; k0 += kK) {
              joint_matrix_load(sg, a_tile,
                                sycl::multi_ptr<const bf16, sycl::access::address_space::global_space>(
                                    &a_acc[k0]),
                                static_cast<size_t>(vi));
              joint_matrix_load(sg, b_tile,
                                sycl::multi_ptr<const bf16, sycl::access::address_space::global_space>(
                                    &b_acc[k0]),
                                static_cast<size_t>(vi));
              joint_matrix_mad(sg, acc, a_tile, b_tile, acc);
            }
            float* dst = &c_acc[0];
            joint_matrix_store(sg, acc,
                               sycl::multi_ptr<float, sycl::access::address_space::global_space>(dst),
                               static_cast<size_t>(vc), layout::row_major);
          });
    });
    q.wait_and_throw();
  }
  gemm_ref(va, vb, vc_ref, vr, vc, vi);
  double max_rel = 0.0;
  for (int r = 0; r < kM; ++r) {
    for (int c = 0; c < kN; ++c) {
      const double ref = vc_ref[static_cast<size_t>(r) * vc + c];
      const double got = vc_out[static_cast<size_t>(r) * vc + c];
      const double denom = std::max(1e-3, std::fabs(ref));
      max_rel = std::max(max_rel, std::fabs(got - ref) / denom);
    }
  }
  std::printf("tile check max_rel_err=%.4f %s\n", max_rel, max_rel < 0.05 ? "OK" : "FAIL");
  return max_rel < 0.05 ? 0 : 1;
}
