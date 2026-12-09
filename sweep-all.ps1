param([string]$Summary = 'E:\Alia-src\sweep-summary.json')
$ErrorActionPreference = 'Stop'
$exe = 'E:\Alia-src\build-test-server\AliaServer.exe'
$worker = 'E:\Alia-src\build-test\AliaWorker.exe'
$model = 'E:\Alia\models\Qwen4-35B-A3B-BNB-NF4'
$ctx = 524288
$repeat = 2100

$variants = @(
  @{ tag = 'A-baseline';   env = @{} },
  @{ tag = 'B-reserve256'; env = @{ ALIA_Q4E_VRAM_RESERVE_MB = '256' } },
  @{ tag = 'C-kvres64k';   env = @{ ALIA_Q4E_VRAM_RESERVE_MB = '256'; ALIA_Q4E_KV_RESIDENT_TOKENS = '65536' } },
  @{ tag = 'D-kvres128k';  env = @{ ALIA_Q4E_VRAM_RESERVE_MB = '256'; ALIA_Q4E_KV_RESIDENT_TOKENS = '131072' } }
)

$results = @()
foreach ($v in $variants) {
  Get-Process -Name 'AliaServer','AliaWorker' -ErrorAction SilentlyContinue | Stop-Process -Force
  Start-Sleep -Seconds 8
  foreach ($k in $v.env.Keys) { Set-Item -Path ("env:" + $k) -Value $v.env[$k] }
  $out = "E:\Alia-src\sweep-$($v.tag).out"
  $err = "E:\Alia-src\sweep-$($v.tag).err"
  $args = @('--model',$model,'--worker',$worker,'--context',"$ctx",'--sessions','1','--no-mtp','--ple-host-ram','--host','127.0.0.1','--port','8080','--log-level','info')
  $p = Start-Process -FilePath $exe -ArgumentList $args -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -WindowStyle Hidden
  $ready = $false
  for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Seconds 4
    if (Test-Path $out) {
      $txt = Get-Content $out -Raw -ErrorAction SilentlyContinue
      if ($txt -match '"event":"ready"') { $ready = $true; break }
    }
  }
  if (-not $ready) {
    $results += [ordered]@{ tag = $v.tag; ok = $false; stage = 'startup' }
    continue
  }
  $benchOut = "E:\Alia-src\bench-$($v.tag).json"
  if (Test-Path $benchOut) { Remove-Item $benchOut -Force }
  & "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File 'E:\Alia-src\bench-decode.ps1' -Repeat $repeat -MaxTokens 96 -Out $benchOut
  $bench = $null
  if (Test-Path $benchOut) { $bench = Get-Content $benchOut -Raw | ConvertFrom-Json }
  $kvLine = (Select-String -Path $err -Pattern 'KV Streaming AutoTier' | Select-Object -Last 1).Line
  $trimLine = (Select-String -Path $err -Pattern 'DecodeTrim' | Select-Object -Last 1).Line
  if ($bench) {
    $results += [ordered]@{
      tag = $v.tag
      ok = $bench.ok
      prompt_tokens = $bench.prompt_tokens
      ttft_s = $bench.ttft_s
      prefill_tps = $bench.prefill_tps
      decode_tps = $bench.decode_tps
      kv = $kvLine
      trim = $trimLine
    }
  } else {
    $results += [ordered]@{ tag = $v.tag; ok = $false; stage = 'bench'; kv = $kvLine; trim = $trimLine }
  }
  Get-Process -Name 'AliaServer','AliaWorker' -ErrorAction SilentlyContinue | Stop-Process -Force
  Start-Sleep -Seconds 6
  foreach ($k in $v.env.Keys) { Remove-Item -Path ("env:" + $k) -ErrorAction SilentlyContinue }
  $results | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $Summary -Encoding UTF8
}
$results | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $Summary -Encoding UTF8
