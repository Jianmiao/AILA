// oneDNN bf16 matmul probe: oneDNN's GPU kernels lower to XMX (DPAS) on dg2,
// so this measures the throughput a "gather + oneDNN GEMM" attention path
// could reach without touching joint_matrix.
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>

#include <sycl/sycl.hpp>

#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

using namespace dnnl;

int main(int argc, char** argv) {
  const int M = (argc > 1) ? std::atoi(argv[1]) : 1024;
  const int N = (argc > 2) ? std::atoi(argv[2]) : 1024;
  const int K = (argc > 3) ? std::atoi(argv[3]) : 1024;
  const int iters = (argc > 4) ? std::atoi(argv[4]) : 20;

  sycl::queue q{sycl::gpu_selector_v};
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  engine eng(engine::kind::gpu, 0);
  stream stm(eng);

  auto a_md = memory::desc({M, K}, memory::data_type::bf16, memory::format_tag::ab);
  auto b_md = memory::desc({K, N}, memory::data_type::bf16, memory::format_tag::ab);
  auto c_md = memory::desc({M, N}, memory::data_type::f32, memory::format_tag::ab);

  auto a_mem = sycl_interop::make_memory(a_md, eng, sycl_interop::memory_kind::usm,
                                         sycl::malloc_device<sycl::ext::oneapi::bfloat16>(
                                             static_cast<size_t>(M) * K, q));
  auto b_mem = sycl_interop::make_memory(b_md, eng, sycl_interop::memory_kind::usm,
                                         sycl::malloc_device<sycl::ext::oneapi::bfloat16>(
                                             static_cast<size_t>(K) * N, q));
  auto c_mem = sycl_interop::make_memory(c_md, eng, sycl_interop::memory_kind::usm,
                                         sycl::malloc_device<float>(static_cast<size_t>(M) * N, q));

  {
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
    std::vector<sycl::ext::oneapi::bfloat16> ha(static_cast<size_t>(M) * K), hb(static_cast<size_t>(K) * N);
    for (auto& v : ha) v = sycl::ext::oneapi::bfloat16(dist(rng));
    for (auto& v : hb) v = sycl::ext::oneapi::bfloat16(dist(rng));
    q.memcpy(a_mem.get_data_handle(), ha.data(), ha.size() * sizeof(ha[0]));
    q.memcpy(b_mem.get_data_handle(), hb.data(), hb.size() * sizeof(hb[0]));
    q.wait();
  }

  primitive_attr attr;
  attr.set_scratchpad_mode(scratchpad_mode::user);
  matmul::primitive_desc pd(eng, a_md, b_md, c_md, attr);
  matmul prim(pd);
  memory scratchpad(pd.scratchpad_desc(), eng);
  std::printf("impl: %s\n", pd.impl_info_str());

  auto run = [&]() {
    prim.execute(stm, {{DNNL_ARG_SRC, a_mem}, {DNNL_ARG_WEIGHTS, b_mem}, {DNNL_ARG_DST, c_mem},
                       {DNNL_ARG_SCRATCHPAD, scratchpad}});
    stm.wait();
  };

  run();
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) run();
  const auto t1 = std::chrono::steady_clock::now();
  const double sec = std::chrono::duration<double>(t1 - t0).count() / iters;
  std::printf("dnnl matmul %dx%dx%d: %.3f ms, %.1f GFLOPS\n", M, N, K, sec * 1e3,
              2.0 * M * N * K / sec / 1e9);
  return 0;
}
