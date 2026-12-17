param(
  [ValidateSet('ls','sc')] [string]$mode = 'ls',
  [string]$tag = 'dec',
  [int]$ctx = 4096,
  [int]$repeat = 100,
  [int]$maxNew = 64,
  [string]$promptSuffix = '',
  [int]$chunk = 8192,
  [int]$readySec = 600,
  [int]$reqSec = 600,
  [int]$split = 24,
  [double]$temp = 0,
  [string]$pport = '8080',
  [string]$qport = '8090',
  [switch]$mtp,
  [switch]$overlap,
  [switch]$mbtiming,
  [switch]$tsEvents,
  [switch]$mtpAgg,
  [int]$reserveMb = 0,
  [int]$mbBounceMax = 0,
  [int]$peerSlots = 0,
  [switch]$keepPeerHostArena,
  [int]$mtpWidth = 0,
  [int]$reuseRows = 0,
  [switch]$workSummary,
  [switch]$profileQsa,
  [switch]$profileStages,
  [switch]$selectSingle,
  [switch]$selectFused,
  [switch]$selectRadix11,
  [switch]$selectRadix16,
  [switch]$selectLocal,
  [switch]$ablateSelect,
  [switch]$ablateScoreOnly,
  [switch]$scoreGemm,
  [switch]$scoreQsum,
  [switch]$scoreSkipPost,
  [switch]$noScoreRelu,
  [switch]$noScoreDnnl,
  [switch]$scoreMq,
  [switch]$scoreEsimd,
  [switch]$sparseCompact,
  [switch]$prefillSg16,
  [switch]$ablateSdpa,
  [switch]$ablateKvCopy,
  [int]$kvTokens = 0,
  [int]$kvGrowTokens = 0,
  [switch]$decodeDiag,
  [int]$logitsMb = 0
)
# Decode throughput probe for the two-process layer split (mode=ls) or single card (mode=sc).
# Uses streaming SSE so TTFT and per-token decode rate are measured separately.
$ErrorActionPreference = 'Stop'
$env:AILA_Q4E_PREFILL_EXPERT_TIMING = '0'
$env:AILA_Q4E_PROFILE_MOE = '0'
if ($reserveMb -gt 0) { $env:AILA_Q4E_VRAM_RESERVE_MB = "$reserveMb" } else { Remove-Item Env:AILA_Q4E_VRAM_RESERVE_MB -ErrorAction SilentlyContinue }
if ($mbBounceMax -gt 0) { $env:AILA_Q4E_MB_BOUNCE_MAX_MB = "$mbBounceMax" } else { Remove-Item Env:AILA_Q4E_MB_BOUNCE_MAX_MB -ErrorAction SilentlyContinue }
if ($peerSlots -gt 0) { $env:AILA_Q4E_PEER_SLOTS = "$peerSlots" } else { Remove-Item Env:AILA_Q4E_PEER_SLOTS -ErrorAction SilentlyContinue }
if ($keepPeerHostArena) { $env:AILA_Q4E_PEER_RELEASE_HOST_ARENA = '0' } else { Remove-Item Env:AILA_Q4E_PEER_RELEASE_HOST_ARENA -ErrorAction SilentlyContinue }
if ($mtpWidth -gt 0) { $env:AILA_Q4E_MTP_WIDTH = "$mtpWidth" } else { Remove-Item Env:AILA_Q4E_MTP_WIDTH -ErrorAction SilentlyContinue }
if ($workSummary) { $env:AILA_Q4E_WORK_SUMMARY = '1' } else { Remove-Item Env:AILA_Q4E_WORK_SUMMARY -ErrorAction SilentlyContinue }
if ($tsEvents) { $env:AILA_Q4E_TS_EVENTS = '1' } else { Remove-Item Env:AILA_Q4E_TS_EVENTS -ErrorAction SilentlyContinue }
if ($mtpAgg) { $env:AILA_Q4E_MTP_AGG = '1' } else { Remove-Item Env:AILA_Q4E_MTP_AGG -ErrorAction SilentlyContinue }
if ($reuseRows -gt 0) { $env:AILA_QSA_BATCH_REUSE_ROWS = "$reuseRows" } else { Remove-Item Env:AILA_QSA_BATCH_REUSE_ROWS -ErrorAction SilentlyContinue }
if ($profileQsa) { $env:AILA_Q4E_PROFILE_QSA = '1' } else { Remove-Item Env:AILA_Q4E_PROFILE_QSA -ErrorAction SilentlyContinue }
if ($profileStages) { $env:AILA_PROFILE_Q4E_DECODE = '1'; $env:AILA_PROFILE_Q4E_STAGES = '1' } else { Remove-Item Env:AILA_PROFILE_Q4E_DECODE -ErrorAction SilentlyContinue; Remove-Item Env:AILA_PROFILE_Q4E_STAGES -ErrorAction SilentlyContinue }
if ($selectSingle) { $env:AILA_QSA_SELECT_SINGLE = '1' } else { Remove-Item Env:AILA_QSA_SELECT_SINGLE -ErrorAction SilentlyContinue }
if ($selectFused) { $env:AILA_QSA_SELECT_FUSED = '1' } else { Remove-Item Env:AILA_QSA_SELECT_FUSED -ErrorAction SilentlyContinue }
if ($selectRadix11) { $env:AILA_QSA_SELECT_RADIX11 = '1' } else { Remove-Item Env:AILA_QSA_SELECT_RADIX11 -ErrorAction SilentlyContinue }
if ($selectRadix16) { $env:AILA_QSA_SELECT_RADIX16 = '1' } else { Remove-Item Env:AILA_QSA_SELECT_RADIX16 -ErrorAction SilentlyContinue }
if ($selectLocal) { $env:AILA_QSA_SELECT_LOCAL = '1' } else { Remove-Item Env:AILA_QSA_SELECT_LOCAL -ErrorAction SilentlyContinue }
if ($ablateSelect) { $env:AILA_QSA_ABLATE_SELECT = '1' } else { Remove-Item Env:AILA_QSA_ABLATE_SELECT -ErrorAction SilentlyContinue }
if ($ablateScoreOnly) { $env:AILA_QSA_ABLATE_SCORE_ONLY = '1' } else { Remove-Item Env:AILA_QSA_ABLATE_SCORE_ONLY -ErrorAction SilentlyContinue }
if ($scoreGemm) { $env:AILA_QSA_SCORE_GEMM = '1' } else { Remove-Item Env:AILA_QSA_SCORE_GEMM -ErrorAction SilentlyContinue }
if ($scoreQsum) { $env:AILA_QSA_SCORES_QSUM = '1' } else { Remove-Item Env:AILA_QSA_SCORES_QSUM -ErrorAction SilentlyContinue }
if ($scoreSkipPost) { $env:AILA_QSA_SCORES_SKIP_POST = '1' } else { Remove-Item Env:AILA_QSA_SCORES_SKIP_POST -ErrorAction SilentlyContinue }
if ($noScoreRelu) { $env:AILA_QSA_SCORES_RELU = '0' } else { Remove-Item Env:AILA_QSA_SCORES_RELU -ErrorAction SilentlyContinue }
if ($noScoreDnnl) { $env:AILA_QSA_SCORES_DNNL = '0' } else { Remove-Item Env:AILA_QSA_SCORES_DNNL -ErrorAction SilentlyContinue }
if ($scoreMq) { $env:AILA_QSA_SCORES_MQ = '1' } else { Remove-Item Env:AILA_QSA_SCORES_MQ -ErrorAction SilentlyContinue }
if ($scoreEsimd) { $env:AILA_QSA_SCORES_ESIMD = '1' } else { Remove-Item Env:AILA_QSA_SCORES_ESIMD -ErrorAction SilentlyContinue }
if ($sparseCompact) { $env:AILA_QSA_SPARSE_COMPACT_STAGE = '1' } else { Remove-Item Env:AILA_QSA_SPARSE_COMPACT_STAGE -ErrorAction SilentlyContinue }
if ($prefillSg16) { $env:AILA_QSA_PREFILL_SG16 = '1' } else { Remove-Item Env:AILA_QSA_PREFILL_SG16 -ErrorAction SilentlyContinue }
if ($ablateSdpa) { $env:AILA_QSA_ABLATE_SDPA = '1' } else { Remove-Item Env:AILA_QSA_ABLATE_SDPA -ErrorAction SilentlyContinue }
if ($ablateKvCopy) { $env:AILA_QSA_ABLATE_KV_COPY = '1' } else { Remove-Item Env:AILA_QSA_ABLATE_KV_COPY -ErrorAction SilentlyContinue }
if ($kvTokens -gt 0) { $env:AILA_Q4E_KV_RESIDENT_TOKENS = "$kvTokens" } else { Remove-Item Env:AILA_Q4E_KV_RESIDENT_TOKENS -ErrorAction SilentlyContinue }
if ($kvGrowTokens -gt 0) { $env:AILA_Q4E_KV_GROW_TOKENS = "$kvGrowTokens" } else { Remove-Item Env:AILA_Q4E_KV_GROW_TOKENS -ErrorAction SilentlyContinue }
if ($decodeDiag) { $env:AILA_Q4E_DECODE_DIAG = '1' } else { Remove-Item Env:AILA_Q4E_DECODE_DIAG -ErrorAction SilentlyContinue }
if ($logitsMb -gt 0) { $env:AILA_QSA_LOGITS_BUDGET_BYTES = "$($logitsMb * 1048576)" } else { Remove-Item Env:AILA_QSA_LOGITS_BUDGET_BYTES -ErrorAction SilentlyContinue }
$out = "C:\Aila\src\cc-$tag.txt"
"start $(Get-Date -Format 'HH:mm:ss') mode=$mode split=$split ctx=$ctx maxNew=$maxNew" | Out-File -FilePath $out -Encoding utf8
$common = @(
  '--model','C:\Aila\models\Qwen4-35B-A3B-BNB-NF4',
  '--worker','C:\Aila\src\build\AilaWorker.exe',
  '--context',"$ctx",'--prefill-chunk-size',"$chunk",'--sessions','1',
  '--max-body-bytes','33554432','--host','127.0.0.1','--log-level','info'
)
if ($mtp) { $common += '--mtp' } else { $common += '--no-mtp' }
function Stop-Aila {
  Get-Process AilaServer,AilaWorker -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}
try {
  Stop-Aila
  Start-Sleep -Seconds 2
  if ($mode -eq 'ls') {
    $env:ONEAPI_DEVICE_SELECTOR = 'level_zero:1'
    $env:AILA_Q4E_LAYER_SPLIT = "$split"
    $env:AILA_Q4E_CPU_OVERLAP = if ($overlap) { '1' } else { '0' }
    $env:AILA_Q4E_LS_PIPE = '4'
    $env:AILA_Q4E_LS_MAILBOX = 'mb0'
    $env:AILA_Q4E_PEER_ROLE = '1'
    $env:AILA_Q4E_LS_MB_TIMING = if ($mbtiming) { '1' } else { '0' }
    $env:AILA_INIT_WARMUP = '0'
    $null = Start-Process -FilePath 'C:\Aila\src\build-server\AilaServer.exe' `
          -ArgumentList ($common + @('--port', $qport)) `
          -RedirectStandardOutput "C:\Aila\src\cc-$tag-q.out" -RedirectStandardError "C:\Aila\src\cc-$tag-q.err" `
          -PassThru -WindowStyle Hidden
    Start-Sleep -Seconds 5
    $env:ONEAPI_DEVICE_SELECTOR = 'level_zero:0'
    Remove-Item Env:AILA_Q4E_PEER_ROLE -ErrorAction SilentlyContinue
    Remove-Item Env:AILA_INIT_WARMUP -ErrorAction SilentlyContinue
    Remove-Item Env:AILA_Q4E_LS_SEG_TIME -ErrorAction SilentlyContinue
    $p = Start-Process -FilePath 'C:\Aila\src\build-server\AilaServer.exe' `
          -ArgumentList ($common + @('--port', $pport, '--ple-host-ram')) `
          -RedirectStandardOutput "C:\Aila\src\cc-$tag-p.out" -RedirectStandardError "C:\Aila\src\cc-$tag-p.err" `
          -PassThru -WindowStyle Hidden
  } else {
    # single card: same server flags as lsrun.ps1 (PLE host RAM on)
    $env:ONEAPI_DEVICE_SELECTOR = 'level_zero:0'
    Remove-Item Env:AILA_Q4E_LAYER_SPLIT -ErrorAction SilentlyContinue
    Remove-Item Env:AILA_Q4E_PEER_ROLE -ErrorAction SilentlyContinue
    Remove-Item Env:AILA_Q4E_LS_MAILBOX -ErrorAction SilentlyContinue
    Remove-Item Env:AILA_Q4E_LS_MB_TIMING -ErrorAction SilentlyContinue
    $p = Start-Process -FilePath 'C:\Aila\src\build-server\AilaServer.exe' `
          -ArgumentList ($common + @('--port', $pport, '--ple-host-ram')) `
          -RedirectStandardOutput "C:\Aila\src\cc-$tag-p.out" -RedirectStandardError "C:\Aila\src\cc-$tag-p.err" `
          -PassThru -WindowStyle Hidden
  }
  $ready = $false
  for ($i = 0; $i -lt $readySec; $i++) {
    Start-Sleep -Seconds 1
    if ($p.HasExited) { break }
    try {
      if ((Invoke-WebRequest -Uri "http://127.0.0.1:$pport/v1/models" -TimeoutSec 2 -UseBasicParsing).StatusCode -eq 200) { $ready = $true; break }
    } catch {}
  }
  if (-not $ready) { "primary not ready" | Out-File $out -Append -Encoding utf8; throw 'primary not ready' }
  "primary ready $(Get-Date -Format 'HH:mm:ss')" | Out-File $out -Append -Encoding utf8

  $filler = ("The old clockmaker lived in a northern valley and wiped every clock each morning, listening to the many rhythms of ticking. " * $repeat)
  $prompt = $filler + $(if ($promptSuffix) { $promptSuffix } else { "`nSummarize the passage above in ONE sentence that names the clockmaker and his habit." })
  $warm = @{ model='Qwen4-35B-A3B-BNB-NF4'; messages=@(@{role='user'; content='Hello'}); max_tokens=4; temperature=0 } | ConvertTo-Json -Depth 6
  $null = Invoke-RestMethod -Uri "http://127.0.0.1:$pport/v1/chat/completions" -Method Post -Body ([Text.Encoding]::UTF8.GetBytes($warm)) -ContentType 'application/json; charset=utf-8' -TimeoutSec $reqSec

  $body = @{
    model = 'Qwen4-35B-A3B-BNB-NF4'
    messages = @(@{ role = 'user'; content = $prompt })
    max_tokens = $maxNew
    stream = $true
    temperature = $temp
    stream_options = @{ include_usage = $true }
  } | ConvertTo-Json -Depth 6 -Compress

  $sw = [Diagnostics.Stopwatch]::StartNew()
  $firstTokenMs = -1
  $chunks = 0
  $usage = $null
  $sb = New-Object Text.StringBuilder
  $req = [System.Net.HttpWebRequest]::Create("http://127.0.0.1:$pport/v1/chat/completions")
  $req.Method = 'POST'
  $req.ContentType = 'application/json'
  $req.Timeout = ($reqSec * 1000)
  $req.ReadWriteTimeout = ($reqSec * 1000)
  $bytes = [Text.Encoding]::UTF8.GetBytes($body)
  $req.ContentLength = $bytes.Length
  $s = $req.GetRequestStream(); $s.Write($bytes, 0, $bytes.Length); $s.Close()
  $resp = $req.GetResponse()
  $reader = New-Object IO.StreamReader($resp.GetResponseStream(), [Text.Encoding]::UTF8)
  while (($line = $reader.ReadLine()) -ne $null) {
    if ($line -like 'data: *') {
      $payload = $line.Substring(6)
      if ($payload.Trim() -eq '[DONE]') { break }
      try { $obj = $payload | ConvertFrom-Json } catch { continue }
      if ($obj.usage) { $usage = $obj.usage }
      if ($obj.choices -and $obj.choices[0].delta.content) {
        $chunks++
        if ($firstTokenMs -lt 0) { $firstTokenMs = $sw.Elapsed.TotalMilliseconds }
        [void]$sb.Append($obj.choices[0].delta.content)
      }
    }
  }
  $reader.Close(); $resp.Close()
  $sw.Stop()
  $totalS = $sw.Elapsed.TotalSeconds
  $ct = if ($usage) { $usage.completion_tokens } else { $chunks }
  $pt = if ($usage) { $usage.prompt_tokens } else { 0 }
  $decS = $totalS - ($firstTokenMs / 1000.0)
  $tps = if ($ct -gt 1 -and $decS -gt 0) { [math]::Round(($ct - 1) / $decS, 2) } else { 0 }
  "mode=$mode split=$split prompt=$pt out=$ct ttft_s=$([math]::Round($firstTokenMs/1000.0,2)) total_s=$([math]::Round($totalS,2)) decode_s=$([math]::Round($decS,2)) decode_tps=$tps" | Out-File $out -Append -Encoding utf8
  "TEXT>>>" | Out-File $out -Append -Encoding utf8
  $sb.ToString() | Out-File $out -Append -Encoding utf8
  "<<<TEXT" | Out-File $out -Append -Encoding utf8
} catch {
  "error: $($_.Exception.Message)" | Out-File $out -Append -Encoding utf8
} finally {
  Stop-Aila
}