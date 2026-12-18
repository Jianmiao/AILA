param(
  [string]$tag = 'mb',
  [int]$ctx = 65536,
  [int]$repeat = 2600,
  [int]$maxNew = 1,
  [int]$chunk = 8192,
  [int]$readySec = 900,
  [int]$reqSec = 1800,
  [int]$split = 24,
  [string]$pport = '8080',
  [string]$qport = '8090',
  [switch]$segt,
  [switch]$segtAll
)
# Two-process layer split: the peer process (AILA_Q4E_PEER_ROLE=1) owns layers
# >= split on its own card, the primary owns the rest, and the staged activation
# travels through the shared-memory mailbox. The peer is started FIRST: the
# primary creates the section at the end of its load and then waits for the peer
# before running its warmup forward.
$ErrorActionPreference = 'Stop'
# Diagnostic side-file timers off by default: PROFILE_MOE serialises dequant vs
# GEMM per chunk, which distorts timing runs. Set to '1' only for diagnosis.
$env:AILA_Q4E_PREFILL_EXPERT_TIMING = '0'
$env:AILA_Q4E_PROFILE_MOE = '0'
$out = "C:\Aila\src\cc-$tag.txt"
"start $(Get-Date -Format 'HH:mm:ss') split=$split ctx=$ctx" | Out-File -FilePath $out -Encoding utf8
$common = @(
  '--model','C:\Aila\models\Qwen4-35B-A3B-BNB-NF4',
  '--worker','C:\Aila\src\build\AilaWorker.exe',
  '--context',"$ctx",'--prefill-chunk-size',"$chunk",'--sessions','1','--no-mtp',
  '--max-body-bytes','33554432','--host','127.0.0.1','--log-level','info'
)
$p = $null
$q = $null
function Stop-Aila {
  Get-Process AilaServer,AilaWorker -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}
try {
  Stop-Aila
  Start-Sleep -Seconds 2

  # ---- peer (device 1, serves layers >= split) ----
  $env:ONEAPI_DEVICE_SELECTOR = 'level_zero:1'
  $env:AILA_Q4E_LAYER_SPLIT = "$split"
  $env:AILA_Q4E_CPU_OVERLAP = '0'
  $env:AILA_Q4E_LS_PIPE = '4'
  $env:AILA_Q4E_LS_MAILBOX = 'mb0'
  $env:AILA_Q4E_PEER_ROLE = '1'
  $env:AILA_Q4E_LS_MB_TIMING = '1'
  $env:AILA_INIT_WARMUP = '0'
  if ($segt) { $env:AILA_Q4E_LS_SEG_TIME = '1' }
  $q = Start-Process -FilePath 'C:\Aila\src\build-server\AilaServer.exe' `
        -ArgumentList ($common + @('--port', $qport)) `
        -RedirectStandardOutput "C:\Aila\src\cc-$tag-q.out" -RedirectStandardError "C:\Aila\src\cc-$tag-q.err" `
        -PassThru -WindowStyle Hidden
  # The peer blocks in open_wait until the primary publishes the section, which
  # the primary does at the end of its own load, so the two must overlap.
  Start-Sleep -Seconds 5

  # ---- primary (device 0, owns layers < split, serves the request) ----
  $env:ONEAPI_DEVICE_SELECTOR = 'level_zero:0'
  Remove-Item Env:AILA_Q4E_PEER_ROLE -ErrorAction SilentlyContinue
  Remove-Item Env:AILA_INIT_WARMUP -ErrorAction SilentlyContinue
  if ($segtAll) { $env:AILA_Q4E_LS_SEG_TIME = '1' } else { Remove-Item Env:AILA_Q4E_LS_SEG_TIME -ErrorAction SilentlyContinue }
  $env:AILA_Q4E_LS_MB_TIMING = '1'
  $p = Start-Process -FilePath 'C:\Aila\src\build-server\AilaServer.exe' `
        -ArgumentList ($common + @('--port', $pport, '--ple-host-ram')) `
        -RedirectStandardOutput "C:\Aila\src\cc-$tag-p.out" -RedirectStandardError "C:\Aila\src\cc-$tag-p.err" `
        -PassThru -WindowStyle Hidden
  $ready = $false
  for ($i = 0; $i -lt $readySec; $i++) {
    Start-Sleep -Seconds 1
    if ($p.HasExited) { break }
    try {
      if ((Invoke-WebRequest -Uri "http://127.0.0.1:$pport/v1/models" -TimeoutSec 2 -UseBasicParsing).StatusCode -eq 200) { $ready = $true; break }
    } catch {}
  }
  if (-not $ready) { "primary not ready" | Out-File $out -Append -Encoding utf8; throw 'primary not ready' }
  if (-not (Select-String -Path "C:\Aila\src\cc-$tag-q.err" -Pattern 'peer serve loop up' -Quiet)) {
    "peer never reported serving" | Out-File $out -Append -Encoding utf8
  }
  "primary ready $(Get-Date -Format 'HH:mm:ss')" | Out-File $out -Append -Encoding utf8

  # ---- request through the primary ----
  $filler = ("The old clockmaker lived in a northern valley and wiped every clock each morning, listening to the many rhythms of ticking. " * $repeat)
  $prompt = $filler + "`nSummarize the passage above in ONE sentence that names the clockmaker and his habit."
  $warm = @{ model='Qwen4-35B-A3B-BNB-NF4'; messages=@(@{role='user'; content='Hello'}); max_tokens=4; temperature=0 } | ConvertTo-Json -Depth 6
  $null = Invoke-RestMethod -Uri "http://127.0.0.1:$pport/v1/chat/completions" -Method Post -Body ([Text.Encoding]::UTF8.GetBytes($warm)) -ContentType 'application/json; charset=utf-8' -TimeoutSec $reqSec
  $payload = @{ model='Qwen4-35B-A3B-BNB-NF4'; messages=@(@{role='user'; content=$prompt}); max_tokens=$maxNew; temperature=0 } | ConvertTo-Json -Depth 6
  $t0 = Get-Date
  $r = Invoke-RestMethod -Uri "http://127.0.0.1:$pport/v1/chat/completions" -Method Post -Body ([Text.Encoding]::UTF8.GetBytes($payload)) -ContentType 'application/json; charset=utf-8' -TimeoutSec $reqSec
  $dt = ((Get-Date) - $t0).TotalSeconds
  "sec=$([math]::Round($dt,2)) prompt=$($r.usage.prompt_tokens) out=$($r.usage.completion_tokens)" | Out-File $out -Append -Encoding utf8
  "TEXT>>>" | Out-File $out -Append -Encoding utf8
  $r.choices[0].message.content | Out-File $out -Append -Encoding utf8
  "<<<TEXT" | Out-File $out -Append -Encoding utf8
} catch {
  "error: $($_.Exception.Message)" | Out-File $out -Append -Encoding utf8
} finally {
  Stop-Aila
}