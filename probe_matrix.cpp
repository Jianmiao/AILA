#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

using namespace sycl::ext::oneapi::experimental::matrix;
using bf16 = sycl::ext::oneapi::bfloat16;

extern "C" void probe_kernel(sycl::queue& q, const bf16* q_ptr, const bf16* ck_ptr,
                             float* scores_ptr, int query_count, int max_blocks,
                             int start_pos, int compress_ratio) {
    constexpr int kHeadDim = 128;
    constexpr int kHeads = 4;
    constexpr int M = 8;
    constexpr int N = 16;
    constexpr int K = 16;
    constexpr int kRowsPerWg = 64;
    constexpr int kWg = 128;
    constexpr float kScale = 0.08838834764831845f;
    const int row_tiles = (query_count + kRowsPerWg - 1) / kRowsPerWg;
    const int block_tiles = (max_blocks + N - 1) / N;
    if (query_count <= 0 || block_tiles <= 0) return;

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> acc_slm(sycl::range<1>(kRowsPerWg * N * kHeads), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(row_tiles) * block_tiles * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const auto sg = item.get_sub_group();
                const int group = item.get_group(0);
                const int rt = group / block_tiles;
                const int bt = group % block_tiles;
                const int sg_id = static_cast<int>(sg.get_group_id()[0]);
                const int row0 = rt * kRowsPerWg + sg_id * M;
                const int b0 = bt * N;
                const int row_base = std::min(row0, std::max(0, query_count - M));
                const int blk_base = std::min(b0, std::max(0, max_blocks - N));

                joint_matrix<sycl::sub_group, bf16, use::a, M, K, layout::row_major> a_tiles[kHeads];
                joint_matrix<sycl::sub_group, bf16, use::b, K, N, layout::col_major> b_tile;
                joint_matrix<sycl::sub_group, float, use::accumulator, M, N> acc[kHeads];

                #pragma unroll
                for (int h = 0; h < kHeads; ++h) joint_matrix_fill(sg, acc[h], 0.0f);

                #pragma unroll
                for (int k0 = 0; k0 < kHeadDim; k0 += K) {
                    const sycl::multi_ptr<const bf16, sycl::access::address_space::global_space> b_src(
                        ck_ptr + static_cast<size_t>(blk_base) * kHeadDim + k0);
                    joint_matrix_load(sg, b_tile, b_src, static_cast<size_t>(kHeadDim));
                    #pragma unroll
                    for (int h = 0; h < kHeads; ++h) {
                        const sycl::multi_ptr<const bf16, sycl::access::address_space::global_space> a_src(
                            q_ptr + static_cast<size_t>(row_base) * (kHeads * kHeadDim) + h * kHeadDim + k0);
                        joint_matrix_load(sg, a_tiles[h], a_src, static_cast<size_t>(kHeads * kHeadDim));
                        joint_matrix_mad(sg, acc[h], a_tiles[h], b_tile, acc[h]);
                    }
                }

                #pragma unroll
                for (int h = 0; h < kHeads; ++h) {
                    float* dst = &acc_slm[0] + sg_id * (M * N * kHeads) + h * N;
                    joint_matrix_store(
                        sg, acc[h],
                        sycl::address_space_cast<sycl::access::address_space::local_space,
                                                 sycl::access::decorated::no>(dst),
                        static_cast<size_t>(N * kHeads), layout::row_major);
                }
                item.barrier(sycl::access::fence_space::local_space);

                for (int idx = static_cast<int>(item.get_local_id(0)); idx < M * N; idx += kWg) {
                    const int r = idx / N;
                    const int c = idx % N;
                    const int row = row0 + r;
                    if (row >= query_count) continue;
                    const int b = b0 + c;
                    const int visible_blocks = (start_pos + row + 1) / compress_ratio;
                    float v;
                    if (b >= max_blocks || b >= visible_blocks) {
                        v = -1e30f;
                    } else {
                        const int base = sg_id * (M * N * kHeads) + r * (N * kHeads) + c;
                        v = 0.0f;
                        #pragma unroll
                        for (int h = 0; h < kHeads; ++h) v += sycl::fmax(0.0f, acc_slm[base + h * N]);
                        v *= kScale;
                    }
                    scores_ptr[static_cast<size_t>(row) * max_blocks + b] = v;
                }
            });
    });
}
