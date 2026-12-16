#include "server/EnvCatalog.hpp"

#include "runtime/ChildEnvironment.hpp"

#ifdef _WIN32
#include <Windows.h>
#endif
#include <json/json.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <set>
#include <vector>

namespace aila::server {
namespace {

#ifdef _WIN32
std::wstring Utf8ToWide(std::string_view value) {
    if (value.empty()) return {};
    const int needed = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(),
                                           static_cast<int>(value.size()), nullptr, 0);
    if (needed <= 0) return {};
    std::wstring out(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(),
                        static_cast<int>(value.size()), out.data(), needed);
    return out;
}

std::string WideToUtf8(std::wstring_view value) {
    if (value.empty()) return {};
    const int needed = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value.data(),
                                           static_cast<int>(value.size()), nullptr, 0, nullptr, nullptr);
    if (needed <= 0) return {};
    std::string out(static_cast<size_t>(needed), '\0');
    WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value.data(),
                        static_cast<int>(value.size()), out.data(), needed, nullptr, nullptr);
    return out;
}
#endif

std::string LowerAscii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (const unsigned char ch : s) out.push_back(static_cast<char>(std::tolower(ch)));
    return out;
}

} // namespace

const std::vector<EnvVarSpec>& GetEnvCatalog() {
    static const std::vector<EnvVarSpec> kCatalog = {
        // 1. General & Logging
        {"AILA_LOG_LEVEL", "General & Logging", "string", "info",
         "Minimum log level: verbose (-1), debug (0), info (1), warning (2), error (3).", ""},
        {"AILA_INIT_WARMUP", "General & Logging", "int", "-1",
         "Init warmup: 0=skip, 1=force, -1=auto.", ""},
        {"AILA_INIT_WARMUP_ROWS", "General & Logging", "int", "16",
         "Row count of Qwen4Exp load-time warmup chunk.", ""},
        {"AILA_INIT_WARMUP_BATCH", "General & Logging", "int", "1",
         "Decode batch size warmed up at model load (1..4).", ""},
        {"AILA_DEVICE_SAMPLING", "General & Logging", "bool", "1",
         "Allow GPU device-side sampling (0=force host fallback, 1=GPU).", ""},
        {"AILA_TP_ATTN", "General & Logging", "int", "0",
         "Dual-GPU attention split: 0/1=single device, 2=split QSA attention across two A770s.", ""},
        {"AILA_TP_DEBUG", "General & Logging", "bool", "0",
         "Log per-call TP attention sanity sums (debug only).", ""},

        // 2. KV Quantization
        {"AILA_KV_QUANT", "KV Quantization", "bool", "0",
         "Global KV cache quantization fallback for model backends.", ""},
        {"AILA_ASR_KV_QUANT", "KV Quantization", "bool", "",
         "ASR-specific KV quantization override (empty inherits global).", ""},
        {"AILA_TTS_KV_QUANT", "KV Quantization", "bool", "",
         "TTS-specific KV quantization override (talker & predictor).", ""},
        {"AILA_VLM_KV_QUANT", "KV Quantization", "bool", "",
         "Qwen3.5 VLM-specific KV quantization override.", ""},

        // 3. BNB4 & Aurex Prefill
        {"AILA_BNB4_FUSED_PREFILL", "BNB4 & Aurex Prefill", "int", "-1",
         "Prefill GEMM mode: 1=fused NF4, 0=dequant+Aurex GEMM, -1=auto.", ""},
        {"AILA_BNB4_GEMM_XMX", "BNB4 & Aurex Prefill", "bool", "",
         "Process-wide override for Aurex ESIMD NF4 GEMM (empty=auto).", ""},
        {"AILA_BNB4_ONEDNN_MIN_M", "BNB4 & Aurex Prefill", "int", "128",
         "Minimum sequence length M to route dense NF4 projections to dequant+Aurex GEMM.", ""},

        // 4. Decode Attention
        {"AILA_Q3_DECODE_GRAPH", "Decode Attention", "bool", "1",
         "Enable native Level Zero Aurex decode graph for single-row Qwen3 NF4/BF16 decode.", ""},
        {"AILA_ATTN_DECODE_ROWS", "Decode Attention", "int", "1",
         "Merge eligible decode rows into batched attention launch (1=on, 0=per-row).", ""},
        {"AILA_ATTN_DECODE_WG", "Decode Attention", "int", "512",
         "Decode attention work-group size.", ""},
        {"AILA_ATTN_DECODE_WINDOW", "Decode Attention", "int", "0",
         "Decode sliding window size (0=full context).",
         "Positive values trade quality for throughput at long context."},
        {"AILA_ATTN_DECODE_WINDOW_START", "Decode Attention", "int", "-1",
         "Context length threshold to activate decode window (-1=auto).", ""},
        {"AILA_ATTN_DECODE_SINK", "Decode Attention", "int", "-1",
         "Prefix sink tokens kept with decode window (-1=auto).", ""},

        // 5. Qwen3.5 Hybrid & Vision
        {"AILA_Q35_DECODE_GRAPH", "Qwen3.5 Hybrid & Vision", "bool", "1",
         "Enable native Level Zero Aurex decode graph for single-row Qwen3.5 Hybrid text decode.", ""},
        {"AILA_Q35_LINEAR_DELTA", "Qwen3.5 Hybrid & Vision", "bool", "1",
         "Use GPU DeltaNet recurrent path for Qwen3.5 linear attention.", ""},
        {"AILA_Q35_PREFILL_CHUNK", "Qwen3.5 Hybrid & Vision", "int", "512",
         "Prompt prefill chunk size (8192 for Qwen4Exp, 512 for Qwen3.5).", ""},
        {"AILA_Q35_PREFILL_STEP", "Qwen3.5 Hybrid & Vision", "int", "64",
         "DeltaNet recurrent-state checkpoint interval.", ""},
        {"AILA_Q35_PREFILL_XMX", "Qwen3.5 Hybrid & Vision", "bool", "",
         "Qwen3.5 prefill dense-NF4 XMX Joint Matrix GEMM (empty=auto).", ""},
        {"AILA_Q35_DIRECT_TIED_LM_HEAD", "Qwen3.5 Hybrid & Vision", "bool", "0",
         "Force direct tied LM head without transposed copy.", ""},
        {"AILA_Q35_HOST_EMBED", "Qwen3.5 Hybrid & Vision", "bool", "",
         "Keep Qwen3.5 embed_tokens on host mmap instead of VRAM (empty=auto for >=9B/27B).", ""},
        {"AILA_Q35_LM_HEAD_Q8", "Qwen3.5 Hybrid & Vision", "bool", "",
         "Stream-quantize standalone BF16 LM head to block-64 INT8 (empty=auto for >=9B/27B).", ""},
        {"AILA_Q35_KV_OFFLOAD", "Qwen3.5 Hybrid & Vision", "bool", "",
         "Offload full-attention KV cache to pinned host RAM with 2-slot async prefetch (empty=auto by VRAM budget).", ""},
        {"AILA_Q35_VRAM_RESERVE_MB", "Qwen3.5 Hybrid & Vision", "int", "1400",
         "VRAM headroom (MiB) reserved before auto-enabling Qwen3.5 host KV offload.", ""},
        {"AILA_Q35_SKIP_VISION", "Qwen3.5 Hybrid & Vision", "bool", "0",
         "Skip loading Qwen3.5 vision encoder weights (saves ~234 MB VRAM for text-only runs).", ""},
        {"AILA_Q35_VISION_THREADS", "Qwen3.5 Hybrid & Vision", "int", "0",
         "CPU threads for vision preprocessing (0=auto).", ""},
        {"AILA_Q35_VISION_MIN_TOKENS", "Qwen3.5 Hybrid & Vision", "int", "",
         "Override minimum vision tokens.", ""},
        {"AILA_Q35_VISION_MAX_TOKENS", "Qwen3.5 Hybrid & Vision", "int", "",
         "Override maximum vision tokens.", ""},
        {"AILA_Q35_VISION_MIN_PIXELS", "Qwen3.5 Hybrid & Vision", "int", "",
         "Override minimum vision pixels.", ""},
        {"AILA_Q35_VISION_MAX_PIXELS", "Qwen3.5 Hybrid & Vision", "int", "",
         "Override maximum vision pixels.", ""},

        // 6. Qwen3.8-Flash-Next
        {"AILA_Q4E_EXPERT_CACHE_MB", "Qwen3.8-Flash-Next", "int", "0",
         "GPU expert slot pool budget in MiB (0=auto).", ""},
        {"AILA_Q4E_PREFILL_EXPERT_XMX_MAX_M", "Qwen3.8-Flash-Next", "int", "256",
         "Max rows per XMX expert GEMM band in prefill.", ""},
        {"AILA_Q4E_PREFILL_EXPERT_XMX_MIN_M", "Qwen3.8-Flash-Next", "int", "192",
         "Min rows before an XMX expert GEMM band is padded up.", ""},
        {"AILA_Q4E_PREFILL_EXPERT_XMX_ROWS", "Qwen3.8-Flash-Next", "int", "4096",
         "Rows per XMX expert GEMM launch.", ""},
        {"AILA_Q4E_PREFILL_EXPERT_XMX_GATE_ROWS", "Qwen3.8-Flash-Next", "int", "1024",
         "Minimum token rows before the prefill XMX expert path is used.", ""},
        {"AILA_Q4E_VRAM_RESERVE_MB", "Qwen3.8-Flash-Next", "int", "1400",
         "VRAM headroom reserved by auto expert cache (MiB).",
         "Lowering below 1200 MiB risks WDDM paging stalls on 16 GB A770."},
        {"AILA_Q4E_MAX_GPU_SLOTS", "Qwen3.8-Flash-Next", "int", "3456",
         "Max resident expert slots in GPU VRAM (3072 with MTP).", ""},
        {"AILA_Q4E_LM_HEAD_Q8", "Qwen3.8-Flash-Next", "bool", "1",
         "Quantize [248320, 2560] LM head to block-64 INT8 at load.", ""},
        {"AILA_Q4E_STAGING_SLOTS", "Qwen3.8-Flash-Next", "int", "16",
         "Number of expert slots per GPU staging bank.", ""},
        {"AILA_Q4E_KV_STREAM", "Qwen3.8-Flash-Next", "bool", "",
         "Enable QSA KV streaming (empty=auto at >=64K BF16 / >=128K INT8).", ""},
        {"AILA_Q4E_KV_RESIDENT_TOKENS", "Qwen3.8-Flash-Next", "int", "",
         "Logical KV tokens kept in VRAM pool when KV streaming is enabled.", ""},
        {"AILA_Q4E_KV_HOST_SEGMENT_TOKENS", "Qwen3.8-Flash-Next", "int", "16384",
         "Tokens per pinned host USM KV segment.", ""},
        {"AILA_Q4E_PROFILE_QSA", "Qwen3.8-Flash-Next", "bool", "0",
         "Serialize and time the QSA prefill stages (kv stage / score / select / attn).", ""},
        {"AILA_QSA_SELECTOR", "Qwen3.8-Flash-Next", "int", "",
         "Force the QSA block selector mode (0 generic, 2/3/4 radix variants).", ""},
        {"AILA_Q4E_MT_PROBE", "Qwen3.8-Flash-Next", "int", "0",
         "Measure empty-kernel submit throughput on one queue vs two threads/two queues at load.", ""},
        {"AILA_Q4E_ABLATE_QSA_SCORES", "Qwen3.8-Flash-Next", "bool", "0",
         "Ablation: zero the QSA block-score tile instead of computing it.", ""},
        {"AILA_Q4E_ABLATE_STAGE", "Qwen3.8-Flash-Next", "int", "0",
         "Ablation bitmask: 1=skip full attention, 2=skip grouped experts.", ""},
        {"AILA_Q4E_LS_SEG_TIME", "Qwen3.8-Flash-Next", "bool", "0",
         "Drain per intra-layer segment and log honest attn/route/exp/tail ms.", ""},
        {"AILA_QSA_SCORES_DNNL", "Qwen3.8-Flash-Next", "bool", "1",
         "Compute QSA indexer block scores with oneDNN bf16 matmul instead of the MQ SIMD kernel.", ""},
        {"AILA_QSA_SCORES_MQ", "Qwen3.8-Flash-Next", "bool", "0",
         "Force the MQ SIMD kernel for QSA indexer block scores (overrides the oneDNN path).", ""},
        {"AILA_QSA_KV_STAGE_SKIP", "Qwen3.8-Flash-Next", "bool", "0",
         "Diagnostic: skip the per-chunk host-to-device KV stage copy (wrong outputs, timing bound only).", ""},
        {"AILA_Q4E_PROFILE_MOE", "Qwen3.8-Flash-Next", "bool", "0",
         "Diagnostic: serialise expert NF4 dequant and XMX GEMM per chunk and log the split.", ""},
        {"AILA_Q4E_PROFILE_GDN", "Qwen3.8-Flash-Next", "bool", "0",
         "Diagnostic: serialise each gated DeltaNet prefill call and log accumulated time.", ""},
        {"AILA_Q4E_LAYER_SPLIT", "Qwen3.8-Flash-Next", "int", "0",
         "Diagnostic: the peer GPU hosts the upper half of the transformer stack (first peer layer index; 0 = disabled). Requires two visible GPUs."},
        {"AILA_Q4E_LAYER_SPLIT_SEPCTX", "Qwen3.8-Flash-Next", "int", "1",
     "Diagnostic: layer split builds a per-device sycl::context (1) instead of the "
     "multi-device shared context (0). AOT/ESIMD kernel images are registered on the "
     "default context, so a standalone single-device context cannot launch them."},
    {"AILA_Q4E_PEER_SLOTS", "Qwen3.8-Flash-Next", "int", "0",
         "Diagnostic: cap the peer GPU expert resident slots under layer split (0 = every expert of the peer layers)."},
        {"AILA_Q4E_PEER_KV", "Qwen3.8-Flash-Next", "int", "1",
         "Diagnostic: keep the peer layers' KV/GDN state on the peer device under layer split (0 = keep it on the primary)."},
        {"AILA_Q4E_PEER_BUFS", "Qwen3.8-Flash-Next", "int", "1",
         "Diagnostic: allocate the peer runtime workspace under layer split (0 = primary only, peer kernels will fault)."},
        {"AILA_Q4E_PEER_EXEC", "Qwen3.8-Flash-Next", "int", "1",
         "Diagnostic: actually run layers >= split on the peer device (0 = keep the peer only as an allocation holder)."},
        {"AILA_Q4E_PEER_WEIGHTS", "Qwen3.8-Flash-Next", "int", "1",
         "Diagnostic: place layers >= split weight tensors on the peer device (0 = keep every weight on the primary)."},
        {"AILA_Q4E_GDN_GQA_FASTPATH", "Qwen3.8-Flash-Next", "int", "1",
         "Diagnostic: allow the grouped GQA delta-net prefill kernel (0 = per-token decode fallback)."},
        {"AILA_Q4E_GDN_TRACE", "Qwen3.8-Flash-Next", "int", "0",
         "Diagnostic: serialise the per-token delta-net fallback and log each step."},
        {"AILA_Q4E_PEER_OFF", "Qwen3.8-Flash-Next", "int", "0",
         "Diagnostic: never build the second GPU context (layer-split code paths run on the primary alone)."},
        {"AILA_Q4E_GDN_FUSED_SCAN", "Qwen3.8-Flash-Next", "int", "1",
         "Diagnostic: use the fused Aurex chunk_scan kernel (0 = per-chunk solve_chunk/product_f32)."},
        {"AILA_Q4E_TP_SPLIT", "Qwen3.8-Flash-Next", "int", "1",
         "Diagnostic: keep AILA_TP_ATTN's per-head state split (0 = second GPU present but full state on the primary)."},
        {"AILA_Q4E_PEER_ARENA", "Qwen3.8-Flash-Next", "int", "1",
         "Diagnostic: build the peer expert arena at load (0 = peer device holds no arena at all)."},
        {"AILA_Q4E_PEER_ALLOC_MASK", "Qwen3.8-Flash-Next", "int", "15",
         "Diagnostic bisect mask for the peer buffer pass: 1 buf tensors, 2 pinned host arrays,"
         " 4 device scratch, 8 xmx plan (15 = allocate everything)."},
        {"AILA_Q4E_MOE_TRACE", "Qwen3.8-Flash-Next", "bool", "0",
         "Diagnostic: log every expert-dispatch copy with a queue sync so the failing op names itself."},
        {"AILA_Q4E_LS_PTR_ALL", "Qwen3.8-Flash-Next", "bool", "0",
         "Diagnostic: log every layer-split layer as a probe layer and dump raw scratch addresses."},
        {"AILA_Q4E_PEER_TABLE_FINISH", "Qwen3.8-Flash-Next", "int", "1",
         "Diagnostic: upload the peer expert table at load (0 = skip it and let the peer layers fill it on first use)."},
        {"AILA_Q4E_PEER_SYNC", "Qwen3.8-Flash-Next", "int", "1",
         "Diagnostic: keep the load-time peer-context synchronise calls (0 = never touch the peer queue)."},
        {"AILA_Q4E_PEER_CTX", "Qwen3.8-Flash-Next", "int", "1",
         "Diagnostic: attach the peer device context under layer split (0 = layer-split"
         " bookkeeping with every layer running on the primary)."},
        {"AILA_Q4E_LS_STAGE_SYNC", "Qwen3.8-Flash-Next", "bool", "0",
         "Diagnostic: synchronise the layer-split queue after every sub-stage so the first"
         " faulting kernel is identified by the last [LSSync] line."},
        {"AILA_Q4E_LS_LAYER_SYNC", "Qwen3.8-Flash-Next", "bool", "0",
         "Diagnostic: drain the active device queue after every layer. Forces the two"
         " shards back into lockstep, so leave it off when measuring the pipeline."},
        {"AILA_Q4E_LS_PIPE_STATS", "Qwen3.8-Flash-Next", "bool", "0",
         "Diagnostic: per-chunk timing of the layer-split halves (primary submit+sync,"
         " peer half, return copy) on one [LSPipe] line."},
        {"AILA_Q4E_LS_NULL_AUDIT", "Qwen3.8-Flash-Next", "bool", "0",
         "Diagnostic: log which per-shard scratch members are still null when a forward"
         " pass starts on the serving thread."},
        {"AILA_Q4E_LS_PIPE", "Qwen3.8-Flash-Next", "int", "0",
         "Layer-split prefill pipeline. 0 keeps the in-line handoff (default); 1 drives"
         " every non-final chunk as a primary half followed by a peer half."},
        {"AILA_PROFILE_Q4E_STAGES", "Qwen3.8-Flash-Next", "bool", "0",
         "Diagnostic: synchronise at every Q4E stage boundary and log the per-stage break"
         "down (PLE/HC/LinearAttn/FullAttn/Router/Experts/Shared/Head).", ""},
        {"AILA_Q4E_DXGI_BUDGET", "Qwen3.8-Flash-Next", "bool", "1",
         "Query DXGI LocalBudget - OtherProcessUsage at load.", ""},
        {"AILA_Q4E_AUTO_DECODE_TRIM", "Qwen3.8-Flash-Next", "bool", "1",
         "Trim phase_scratch to 64 rows post-prefill when DXGI headroom is low.", ""},
        {"AILA_Q4E_DECODE_TRIM_TRIGGER_MB", "Qwen3.8-Flash-Next", "int", "2048",
         "DXGI available VRAM trigger threshold (MiB) for auto decode trim.", ""},
        {"AILA_Q4E_CPU_OVERLAP", "Qwen3.8-Flash-Next", "bool", "1",
         "Enable CPU/GPU heterogeneous decode MoE execution.", ""},
        {"AILA_Q4E_WORK_SUMMARY", "Qwen3.8-Flash-Next", "bool", "0",
         "Emit the per-chunk [Q4E AdaptiveWork] host/device split line.", ""},
        {"AILA_Q4E_PREFILL_EXPERT_TIMING", "Qwen3.8-Flash-Next", "bool", "0",
         "Log per-expert-chunk gemm_host_ms vs stage_host_ms during prefill.", ""},
        {"AILA_Q4E_CPU_THREADS", "Qwen3.8-Flash-Next", "int", "",
         "CpuTilePool worker thread count (empty=clamp(cores/2, 1, 8)).", ""},
        {"AILA_Q4E_CPU_POOL_PIN", "Qwen3.8-Flash-Next", "bool", "1",
         "Pin decode, PLE, CpuWorker, and CpuTilePool threads to physical cores.", ""},
        {"AILA_Q4E_CPU_POOL_SPIN_US", "Qwen3.8-Flash-Next", "int", "500",
         "Spin duration in microseconds before CpuTilePool workers sleep.", ""},
        {"AILA_Q4E_CPU_HANDOFF_SPIN_US", "Qwen3.8-Flash-Next", "int", "500",
         "Spin duration in microseconds for CpuWorker job handoff before CV wait.", ""},
        {"AILA_Q4E_PLE_HOST_RAM", "Qwen3.8-Flash-Next", "bool", "0",
         "Offload PLE N-gram lookup shards into host RAM (unmaps PLE safetensors, requires +4 GiB RAM headroom).", ""},
        {"AILA_Q4E_DECODE_DEFER_CPU_JOIN", "Qwen3.8-Flash-Next", "bool", "1",
         "Defer CPU cold-expert join from layer L to layer L+1.", ""},
        {"AILA_Q4E_ADAPTIVE_SWAP_FREQ", "Qwen3.8-Flash-Next", "int", "8",
         "Decode token interval for online hot-expert cache swaps.", ""},
        {"AILA_Q4E_MAX_SWAPS", "Qwen3.8-Flash-Next", "int", "4",
         "Max expert swaps executed per swap interval.", ""},
        {"AILA_Q4E_SERVER_MTP", "Qwen3.8-Flash-Next", "bool", "0",
         "Enable speculative MTP draft/verify runtime on Qwen4Exp.", ""},
        {"AILA_Q4E_MTP_WIDTH", "Qwen3.8-Flash-Next", "int", "2",
         "Maximum MTP speculative window width (2..4).", ""},
        {"AILA_Q4E_MTP_MAX_CONTEXT", "Qwen3.8-Flash-Next", "int", "1048576",
         "Max context length tracked by MTP before T1 fallback.", ""},
        {"AILA_DFLASH2_MODEL", "Qwen3.8-Flash-Next", "string", "",
         "Opt-in DFlash 2 speculative drafter directory (text-only greedy; supports Qwen4Exp and Qwen3.5).", ""},
        {"AILA_DFLASH2_QUANT", "Qwen3.8-Flash-Next", "string", "nf4",
         "DFlash 2 drafter weight precision: nf4/q2 (default, saves ~360-725 MiB VRAM), bf16, q1, q3.", ""},
        {"AILA_DFLASH2_GPU_CODEBOOKS", "Qwen3.8-Flash-Next", "bool", "0",
         "Keep DFlash 2 selector codebooks (~242.5 MiB) in VRAM instead of host RAM.", ""},
        {"AILA_Q4E_GDN_CHUNK_MODE", "Qwen3.8-Flash-Next", "int", "1",
         "GDN prefill mode: 0=recurrent, 1=fused FP32 chunk_scan.", ""},
        {"AILA_Q4E_HOST_EMBED", "Qwen3.8-Flash-Next", "bool", "1",
         "Gather input embeddings from host RAM instead of 1.3 GB VRAM.", ""},
        {"AILA_Q4E_EMBED_LARGE_PAGES", "Qwen3.8-Flash-Next", "bool", "0",
         "Lock host embed_tokens in MEM_LARGE_PAGES.", ""},
        {"AILA_Q4E_L0_DECODE", "Qwen3.8-Flash-Next", "bool", "1",
         "Enable single-queue native Level Zero per-layer decode replay on Qwen4Exp (dense KV phase).", ""},

        // 7. ASR / TTS / YOLO / DiffusionGemma
        {"AILA_BF16_GEMV", "ASR / TTS / YOLO / DiffusionGemma", "int", "1",
         "Native BF16 GEMV kernel for BF16 linear decode & TTS (0=fallback).", ""},
        {"AILA_YOLO_DUMP_DIR", "ASR / TTS / YOLO / DiffusionGemma", "path", "",
         "Directory to dump YOLO debug visualizations and predictions.", ""},
        {"AILA_NO_MROPE", "ASR / TTS / YOLO / DiffusionGemma", "bool", "0",
         "Disable multimodal rotary position IDs in ASR/Align media workers (debug/compatibility).", ""},
        {"AILA_DIFFUSION_STEPS", "ASR / TTS / YOLO / DiffusionGemma", "int", "25",
         "Override DiffusionGemma max denoising steps per 256-token canvas.", ""},
        {"AILA_DG_RELEASE_VISION", "ASR / TTS / YOLO / DiffusionGemma", "bool", "0",
         "Free DiffusionGemma vision tower weights at load (text-only mode, saves VRAM).", ""},
        {"AILA_DG_MOE_BATCHED", "ASR / TTS / YOLO / DiffusionGemma", "int", "1",
         "DiffusionGemma batched MoE transfer path.", ""},
        {"AILA_DG_MOE_GPU", "ASR / TTS / YOLO / DiffusionGemma", "bool", "0",
         "GPU-resident MoE output accumulation for DiffusionGemma.", ""},

        // 8. Device & Runtime Passthrough
        {"ONEAPI_DEVICE_SELECTOR", "Device & Runtime Passthrough", "string", "",
         "Select SYCL backend/device (e.g. level_zero:0).", ""},
        {"ZE_AFFINITY_MASK", "Device & Runtime Passthrough", "string", "",
         "Level Zero GPU affinity mask (e.g. 0 or 0.0).", ""},
        {"ZE_FLAT_DEVICE_HIERARCHY", "Device & Runtime Passthrough", "string", "",
         "Level Zero device hierarchy mode (COMPOSITE or FLAT).", ""},
        {"AILA_WORKER_ENV_PASSTHROUGH", "Device & Runtime Passthrough", "string", "",
         "Semicolon-separated scrubbed runtime var names to forward to Worker.",
         "Scrubbed keys in config env are auto-appended here at startup."},
        {"AILA_KEEP_SYCL_CACHE_PERSISTENT", "Device & Runtime Passthrough", "bool", "0",
         "Keep inherited SYCL_CACHE_PERSISTENT instead of forcing 0.",
         "DANGEROUS: SYCL_CACHE_PERSISTENT=1 crashes the bundled DPC++ runtime (issue #4)."},
        {"UR_L0_BATCH_SIZE", "Device & Runtime Passthrough", "int", "64",
         "Unified Runtime Level Zero batch size.",
         "Scrubbed runtime variable; auto-forwarded via AILA_WORKER_ENV_PASSTHROUGH."},
        {"UR_L0_USE_COPY_ENGINE", "Device & Runtime Passthrough", "bool", "1",
         "Enable Level Zero dedicated copy engine.",
         "Scrubbed runtime variable; auto-forwarded via AILA_WORKER_ENV_PASSTHROUGH."},
        {"UR_L0_USE_IMMEDIATE_COMMANDLISTS", "Device & Runtime Passthrough", "bool", "0",
         "Enable Level Zero immediate command lists.",
         "Scrubbed runtime variable; auto-forwarded via AILA_WORKER_ENV_PASSTHROUGH."},
        {"SYCL_CACHE_PERSISTENT", "Device & Runtime Passthrough", "bool", "0",
         "DPC++ persistent kernel cache.",
         "DANGEROUS: Setting 1 crashes bundled oneAPI runtime unless runtime bug is fixed (issue #4)."},

        // 9. Profiling & Debug
        {"AILA_SERVER_TOOL_DIAGNOSTICS", "Profiling & Debug", "bool", "0",
         "Log invalid tool-call blocks at WARN in AilaServer.", ""},
        {"AILA_SERVER_PREFIX_DIAG", "Profiling & Debug", "bool", "0",
         "Log prefix-cache take/keep/truncate diagnostics at WARN.", ""},
        {"AILA_PROFILE_Q4E_DECODE", "Profiling & Debug", "bool", "0",
         "Per-forward Qwen4Exp decode timing and cache/DMA summary.", ""},
        {"AILA_PROFILE_Q35_PREFILL", "Profiling & Debug", "bool", "0",
         "Profile Qwen3.5 prefill operations.", ""},
        {"AILA_PROFILE_Q35_DECODE", "Profiling & Debug", "bool", "0",
         "Profile Qwen3.5 decode steps.", ""},
        {"AILA_PROFILE_Q3_PREFILL", "Profiling & Debug", "bool", "0",
         "Profile Qwen3 / Qwen3-ASR prefill operations.", ""},
        {"AILA_PROFILE_Q3_DECODE", "Profiling & Debug", "bool", "0",
         "Profile Qwen3 / Qwen3-ASR decode operations.", ""},
        {"AILA_TTS_PROFILE", "Profiling & Debug", "bool", "0",
         "Enable detailed TTS stage profiling (talker, mimi, text proj).", ""},
        {"AILA_EXECUTION_TRACE_DIR", "Profiling & Debug", "path", "",
         "Directory for per-domain JSONL execution traces.",
         "Diagnostic only; alters host timing."},
    };
    return kCatalog;
}

#ifndef _WIN32
bool IsScrubbedRuntimeEnvKey(std::string_view key) {
    if (key.empty()) return false;
    const std::wstring wkey(key.begin(), key.end());
    return aila::runtime::is_scrubbed_runtime_variable(wkey);
}

std::optional<std::string> ReadProcessEnvUtf8(std::string_view key) {
    if (key.empty()) return std::nullopt;
    const char* value = std::getenv(std::string(key).c_str());
    if (value == nullptr) return std::nullopt;
    return std::string(value);
}

bool SetProcessEnvUtf8(std::string_view key, std::string_view value) {
    if (key.empty() || key.find('=') != std::string_view::npos) return false;
    return ::setenv(std::string(key).c_str(), std::string(value).c_str(), 1) == 0;
}
#else
bool IsScrubbedRuntimeEnvKey(std::string_view key) {
    const std::wstring wkey = Utf8ToWide(key);
    if (wkey.empty()) return false;
    return aila::runtime::is_scrubbed_runtime_variable(wkey);
}

std::optional<std::string> ReadProcessEnvUtf8(std::string_view key) {
    const std::wstring wkey = Utf8ToWide(key);
    if (wkey.empty()) return std::nullopt;
    SetLastError(ERROR_SUCCESS);
    const DWORD needed = GetEnvironmentVariableW(wkey.c_str(), nullptr, 0);
    if (needed == 0) {
        if (GetLastError() == ERROR_ENVVAR_NOT_FOUND) {
            return std::nullopt;
        }
        return std::string{};
    }
    std::wstring buf(needed, L'\0');
    const DWORD copied = GetEnvironmentVariableW(wkey.c_str(), buf.data(), needed);
    if (copied == 0 && GetLastError() == ERROR_ENVVAR_NOT_FOUND) {
        return std::nullopt;
    }
    buf.resize(copied);
    return WideToUtf8(buf);
}

bool SetProcessEnvUtf8(std::string_view key, std::string_view value) {
    const std::wstring wkey = Utf8ToWide(key);
    if (wkey.empty()) return false;
    const std::wstring wval = Utf8ToWide(value);
    if (!value.empty() && wval.empty()) return false;
    return _wputenv_s(wkey.c_str(), wval.c_str()) == 0;
}
#endif

Json::Value EnvCatalogToJson() {
    Json::Value arr(Json::arrayValue);
    for (const auto& spec : GetEnvCatalog()) {
        Json::Value item(Json::objectValue);
        item["key"] = std::string(spec.key);
        item["group"] = std::string(spec.group);
        item["type"] = std::string(spec.type);
        item["default_val"] = std::string(spec.defaultVal);
        item["description"] = std::string(spec.description);
        item["safety_note"] = std::string(spec.safetyNote);
        item["scrubbed"] = IsScrubbedRuntimeEnvKey(spec.key);
        arr.append(std::move(item));
    }
    return arr;
}

Json::Value BuildActiveEnvEffectiveJson(const std::map<std::string, std::string>& activeEnv,
                                        const std::map<std::string, std::string>& savedEnv) {
    std::set<std::string> keys;
    for (const auto& spec : GetEnvCatalog()) {
        keys.emplace(spec.key);
    }
    for (const auto& [k, _] : activeEnv) keys.insert(k);
    for (const auto& [k, _] : savedEnv) keys.insert(k);

    Json::Value obj(Json::objectValue);
    for (const auto& k : keys) {
        if (const auto val = ReadProcessEnvUtf8(k)) {
            obj[k] = *val;
        }
    }
    return obj;
}

size_t ApplyStartupEnvOverrides(const std::map<std::string, std::string>& configEnv,
                                const std::map<std::string, std::string>& cliEnv) {
    size_t applied = 0;
    std::vector<std::string> scrubbedKeys;

    for (const auto& [key, val] : configEnv) {
        if (cliEnv.find(key) != cliEnv.end()) {
            continue; // --env overrides config
        }
        // Pre-existing OS env vars take precedence over config env.
        if (!ReadProcessEnvUtf8(key).has_value()) {
            if (SetProcessEnvUtf8(key, val)) {
                ++applied;
            }
        }
        if (IsScrubbedRuntimeEnvKey(key)) {
            scrubbedKeys.push_back(key);
        }
    }

    for (const auto& [key, val] : cliEnv) {
        if (SetProcessEnvUtf8(key, val)) {
            ++applied;
        }
        if (IsScrubbedRuntimeEnvKey(key)) {
            scrubbedKeys.push_back(key);
        }
    }

    if (!scrubbedKeys.empty()) {
        std::string currentPassthrough = ReadProcessEnvUtf8("AILA_WORKER_ENV_PASSTHROUGH").value_or("");
        std::set<std::string> seenLower;
        size_t offset = 0;
        while (offset <= currentPassthrough.size()) {
            size_t sep = currentPassthrough.find(';', offset);
            if (sep == std::string::npos) sep = currentPassthrough.size();
            std::string_view part(currentPassthrough.data() + offset, sep - offset);
            while (!part.empty() && (part.front() == ' ' || part.front() == '\t')) part.remove_prefix(1);
            while (!part.empty() && (part.back() == ' ' || part.back() == '\t')) part.remove_suffix(1);
            if (!part.empty()) seenLower.insert(LowerAscii(part));
            offset = sep + 1;
        }
        bool modified = false;
        for (const auto& k : scrubbedKeys) {
            const std::string lower = LowerAscii(k);
            if (seenLower.insert(lower).second) {
                if (!currentPassthrough.empty() && currentPassthrough.back() != ';') {
                    currentPassthrough.push_back(';');
                }
                currentPassthrough.append(k);
                modified = true;
            }
        }
        if (modified) {
            SetProcessEnvUtf8("AILA_WORKER_ENV_PASSTHROUGH", currentPassthrough);
        }
    }

    return applied;
}

} // namespace aila::server
