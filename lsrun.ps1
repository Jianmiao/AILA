param(
  [string]$tag = 'ls',
  [int]$ctx = 4096,
  [int]$repeat = 100,
  [int]$maxNew = 1,
  [int]$readySec = 120,
  [int]$reqSec = 90,
  [int]$chunk = 8192
)
# Hard-timeout harness: every stage is bounded and the server is always killed,
# so a wedged GPU/driver can never hold the agent channel hostage.
$ErrorActionPreference = 'Stop'
$out = "C:\Aila\src\cc-$tag.txt"
"start $(Get-Date -Format 'HH:mm:ss')" | Out-File -FilePath $out -Encoding utf8
try {
  Get-Process AilaServer,AilaWorker -ErrorAction SilentlyContinue | Stop-Process -Force
  Start-Sleep -Seconds 2
  $sargs = @(
    '--model','C:\Aila\models\Qwen4-35B-A3B-BNB-NF4',
    '--worker','C:\Aila\src\build\AilaWorker.exe',
    '--context',"$ctx",'--prefill-chunk-size',"$chunk",'--sessions','1','--no-mtp','--ple-host-ram',
    '--max-body-bytes','33554432',
    '--host','127.0.0.1','--port','8080','--log-level','info'
  )
  $p = Start-Process -FilePath 'C:\Aila\src\build-server\AilaServer.exe' -ArgumentList $sargs `
        -RedirectStandardOutput "C:\Aila\src\cc-$tag.out" -RedirectStandardError "C:\Aila\src\cc-$tag.err" `
        -PassThru -WindowStyle Hidden
  $ready = $false
  for ($i = 0; $i -lt $readySec; $i++) {
    Start-Sleep -Seconds 1
    if ($p.HasExited) { "server exited" | Out-File $out -Append -Encoding utf8; break }
    try {
      if ((Invoke-WebRequest -Uri 'http://127.0.0.1:8080/v1/models' -TimeoutSec 2 -UseBasicParsing).StatusCode -eq 200) { $ready = $true; break }
    } catch {}
  }
  if (-not $ready) { "not ready" | Out-File $out -Append -Encoding utf8 }
  else {
    $filler = ("The old clockmaker lived in a northern valley and wiped every clock each morning, listening to the many rhythms of ticking. " * $repeat)
    $prompt = $filler + "`nSummarize the passage above in ONE sentence that names the clockmaker and his habit."
    $warm = @{ model='Qwen4-35B-A3B-BNB-NF4'; messages=@(@{role='user'; content='Hello'}); max_tokens=4; temperature=0 } | ConvertTo-Json -Depth 6
    $null = Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -Body ([Text.Encoding]::UTF8.GetBytes($warm)) -ContentType 'application/json; charset=utf-8' -TimeoutSec $reqSec
    $payload = @{ model='Qwen4-35B-A3B-BNB-NF4'; messages=@(@{role='user'; content=$prompt}); max_tokens=$maxNew; temperature=0 } | ConvertTo-Json -Depth 6
    $t0 = Get-Date
    $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -Body ([Text.Encoding]::UTF8.GetBytes($payload)) -ContentType 'application/json; charset=utf-8' -TimeoutSec $reqSec
    $dt = ((Get-Date) - $t0).TotalSeconds
    "sec=$([math]::Round($dt,2)) prompt=$($r.usage.prompt_tokens) out=$($r.usage.completion_tokens)" | Out-File $out -Append -Encoding utf8
    "TEXT>>>" | Out-File $out -Append -Encoding utf8
    $r.choices[0].message.content | Out-File $out -Append -Encoding utf8
    "<<<TEXT" | Out-File $out -Append -Encoding utf8
  }
} catch {
  "error: $($_.Exception.Message)" | Out-File $out -Append -Encoding utf8
} finally {
  Get-Process AilaServer,AilaWorker -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}
