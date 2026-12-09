$p = 'E:\Aila-src\src\ops\QsaIndexerOps.cpp'
$t = Get-Content $p -Raw

$startMarker = "// XMX (joint_matrix / DPAS) block scoring."
$start = $t.IndexOf($startMarker)
if ($start -lt 0) { throw "start marker not found" }
$nsStart = $t.LastIndexOf("namespace {", $start)
$end = $t.IndexOf("void qsa_compute_block_scores_compressed_batched(", $start)
if ($end -lt 0) { throw "end marker not found" }

$newBlock = @'
namespace {

// Multi-query block scoring: one lane owns one compressed block and four
// queries, so the 128-wide K row is loaded once and reused four times. All dots
// are plain fp32 FMA with no sub-group reductions.
void qsa_scores_mq_launch(Context& ctx, const bf16* q_ptr, const bf16* ck_ptr,
                          float* scores_ptr, int query_count, int max_blocks,
                          int start_pos, int compress_ratio) {
    constexpr int kHeadDim = 128;
    constexpr int kHeads = 4;
    constexpr int kQueries = 4;
    constexpr int kBlocksPerWg = 128;
    constexpr int kWg = 128;
    constexpr float kScale = 0.08838834764831845f;
    const int q_groups = (query_count + kQueries - 1) / kQueries;
    const int block_tiles = (max_blocks + kBlocksPerWg - 1) / kBlocksPerWg;
    if (q_groups <= 0 || block_tiles <= 0) return;

    ctx.queue().submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> q_slm(sycl::range<1>(kQueries * kHeads * kHeadDim), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(q_groups) * block_tiles * kWg, kWg),
            [=](sycl::nd_item<1> item) {
                const int group = item.get_group(0);
                const int qg = group / block_tiles;
                const int bt = group % block_tiles;
                const int lid = static_cast<int>(item.get_local_id(0));
                const int row0 = qg * kQueries;
                const int b = bt * kBlocksPerWg + lid;

                for (int i = lid; i < kQueries * kHeads * kHeadDim; i += kWg) {
                    const int qi = i / (kHeads * kHeadDim);
                    const int rest = i % (kHeads * kHeadDim);
                    const int row = std::min(row0 + qi, query_count - 1);
                    q_slm[i] = static_cast<float>(q_ptr[static_cast<size_t>(row) * (kHeads * kHeadDim) + rest]);
                }
                item.barrier(sycl::access::fence_space::local_space);

                if (b >= max_blocks) return;

                const auto kv = reinterpret_cast<const sycl::vec<bf16, 8>*>(
                    ck_ptr + static_cast<size_t>(b) * kHeadDim);

                float acc[kQueries][kHeads];
                #pragma unroll
                for (int qi = 0; qi < kQueries; ++qi) {
                    #pragma unroll
                    for (int h = 0; h < kHeads; ++h) acc[qi][h] = 0.0f;
                }

                #pragma unroll
                for (int t = 0; t < kHeadDim / 8; ++t) {
                    const auto k8 = kv[t];
                    const int d = t * 8;
                    float kf[8];
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) kf[u] = static_cast<float>(k8[u]);
                    #pragma unroll
                    for (int qi = 0; qi < kQueries; ++qi) {
                        if (row0 + qi >= query_count) continue;
                        #pragma unroll
                        for (int h = 0; h < kHeads; ++h) {
                            const int base = (qi * kHeads + h) * kHeadDim + d;
                            float s = 0.0f;
                            #pragma unroll
                            for (int u = 0; u < 8; ++u) s += q_slm[base + u] * kf[u];
                            acc[qi][h] += s;
                        }
                    }
                }

                #pragma unroll
                for (int qi = 0; qi < kQueries; ++qi) {
                    const int row = row0 + qi;
                    if (row >= query_count) break;
                    const int visible_blocks = (start_pos + row + 1) / compress_ratio;
                    float v = -1e30f;
                    if (b < visible_blocks) {
                        v = 0.0f;
                        #pragma unroll
                        for (int h = 0; h < kHeads; ++h) v += sycl::fmax(0.0f, acc[qi][h]);
                        v *= kScale;
                    }
                    scores_ptr[static_cast<size_t>(row) * max_blocks + b] = v;
                }
            });
    });
}

} // namespace

'@

$t = $t.Substring(0, $nsStart) + $newBlock + $t.Substring($end)
$t = $t.Replace("#include <sycl/ext/oneapi/matrix/matrix.hpp>`r`n", "")
$t = $t.Replace("#include <sycl/ext/oneapi/matrix/matrix.hpp>`n", "")
$t = $t.Replace('static const bool s_scores_xmx = aila::env::read_flag("AILA_QSA_SCORES_XMX", false);
    if (s_scores_xmx && compress_ratio == 4 && max_complete_blocks >= 16) {
        qsa_scores_xmx_launch(ctx, q_ptr, comp_k_ptr, scores_ptr, query_count,
                              max_complete_blocks, start_pos, compress_ratio);
        return;
    }', 'static const bool s_scores_mq = aila::env::read_flag("AILA_QSA_SCORES_MQ", false);
    if (s_scores_mq && compress_ratio == 4) {
        qsa_scores_mq_launch(ctx, q_ptr, comp_k_ptr, scores_ptr, query_count,
                             max_complete_blocks, start_pos, compress_ratio);
        return;
    }')
Set-Content -LiteralPath $p -Value $t -Encoding UTF8 -NoNewline
Select-String -Path $p -Pattern 'qsa_scores_mq_launch|AILA_QSA_SCORES_MQ|joint_matrix|matrix/matrix.hpp' | ForEach-Object { "$($_.LineNumber): $($_.Line.Trim())" }