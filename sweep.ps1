param(
  [string]$Tag = 'baseline',
  [int]$Context = 524288,
  [int]$Repeat = 1200,
  [int]$MaxTokens = 96,
  [string]$ExtraEnv = ''
)
# 启动一个带指定环境变量的 AilaServer，跑一次 6 万 token 级别的 prefill+decode 测量，然后关掉。
$ErrorActionPreference = 'Stop'
Get-Process -Name 'AilaServer','AilaWorker' -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 6
if ($ExtraEnv) {
  foreach ($pair in $ExtraEnv.Split(';')) {
    if ($pair -match '^\s*([^=]+)=(.*)$') { Set-Item -Path ("env:" + $matches[1].Trim()) -Value $matches[2].Trim() }
  }
}
$out = "C:\Aila\src\server-sweep-$Tag.out"
$err = "C:\Aila\src\server-sweep-$Tag.err"
$args = @('--model','C:\Aila\models\Qwen4-35B-A3B-BNB-NF4','--worker','C:\Aila\src\build-test\AilaWorker.exe',
  '--context',"$Context",'--no-mtp','--ple-host-ram','--host','127.0.0.1','--port','8080','--log-level','info')
$p = Start-Process -FilePath 'C:\Aila\src\build-test-server\AilaServer.exe' -ArgumentList $args -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -WindowStyle Hidden
$ready = $false
for ($i = 0; $i -lt 40; $i++) {
  Start-Sleep -Seconds 5
  if ((Get-Content $out -Raw -ErrorAction SilentlyContinue) -match '"event":"ready"') { $ready = $true; break }
}
if (-not $ready) { "启动失败，见 $err"; exit 1 }
& pwsh -NoProfile -File 'C:\Aila\src\bench-decode.ps1' -Repeat $Repeat -MaxTokens $MaxTokens -Out "C:\Aila\src\bench-$Tag.json"
Get-Process -Name 'AilaServer','AilaWorker' -ErrorAction SilentlyContinue | Stop-Process -Force
"== $Tag 结果 =="; Get-Content "C:\Aila\src\bench-$Tag.json" -Raw
"== DecodeTrim/KV 日志 =="; Select-String -Path $err -Pattern 'DecodeTrim|KV Streaming AutoTier|expert_mmap_fallback' | Select-Object -ExpandProperty Line
