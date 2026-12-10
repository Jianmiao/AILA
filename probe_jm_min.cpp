// Minimal joint_matrix tile: C[8][16] = A[8][128] * B[16][128]^T, one sub-group.
// Used to find a shape/pattern that this IGC accepts on dg2 without the
// "Internal Compiler Error: Divide by zero" seen with the wider probe.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace sycl::ext::oneapi::experimental::matrix;
using bf16 = sycl::ext::oneapi::bfloat16;

int main() {
  sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  constexpr int M = 8, N = 16, K = 128;
  std::mt19937 rng(11);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<bf16> a(M * K), b(N * K);
  for (auto& v : a) v = bf16(dist(rng));
  for (auto& v : b) v = bf16(dist(rng));
  std::vector<float> c(M * N, 0.0f), ref(M * N, 0.0f);

  {
    sycl::buffer<bf16, 1> a_buf(a.data(), a.size());
    sycl::buffer<bf16, 1> b_buf(b.data(), b.size());
    sycl::buffer<float, 1> c_buf(c.data(), c.size());
    q.submit([&](sycl::handler& h) {
      auto a_acc = a_buf.get_access<sycl::access::mode::read>(h);
      auto b_acc = b_buf.get_access<sycl::access::mode::read>(h);
      auto c_acc = c_buf.get_access<sycl::access::mode::discard_write>(h);
      h.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        const auto sg = item.get_sub_group();
        joint_matrix<sycl::sub_group, bf16, use::a, M, 16, layout::row_major> a_t;
        joint_matrix<sycl::sub_group, bf16, use::b, 16, N, layout::col_major> b_t;
        joint_matrix<sycl::sub_group, float, use::accumulator, M, N> acc;
        joint_matrix_fill(sg, acc, 0.0f);
        for (int k0 = 0; k0 < K; k0 += 16) {
          joint_matrix_load(sg, a_t,
                            sycl::multi_ptr<const bf16, sycl::access::address_space::global_space>(
                                &a_acc[k0]),
                            static_cast<size_t>(K));
          joint_matrix_load(sg, b_t,
                            sycl::multi_ptr<const bf16, sycl::access::address_space::global_space>(
                                &b_acc[k0]),
                            static_cast<size_t>(K));
          joint_matrix_mad(sg, acc, a_t, b_t, acc);
        }
        joint_matrix_store(sg, acc,
                           sycl::multi_ptr<float, sycl::access::address_space::global_space>(&c_acc[0]),
                           static_cast<size_t>(N), layout::row_major);
      });
    });
    q.wait_and_throw();
  }

  for (int r = 0; r < M; ++r) {
    for (int col = 0; col < N; ++col) {
      float s = 0.0f;
      for (int k = 0; k < K; ++k) s += static_cast<float>(a[r * K + k]) * static_cast<float>(b[col * K + k]);
      ref[r * N + col] = s;
    }
  }
  double max_rel = 0.0;
  for (int i = 0; i < M * N; ++i) {
    const double denom = std::max(1.0, std::fabs((double)ref[i]));
    max_rel = std::max(max_rel, std::fabs((double)c[i] - ref[i]) / denom);
  }
  std::printf("max_rel_err=%.4f %s\n", max_rel, max_rel < 0.05 ? "OK" : "FAIL");
  return max_rel < 0.05 ? 0 : 1;
}
