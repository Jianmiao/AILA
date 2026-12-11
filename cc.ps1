param([string]$tag='r',[string]$sel='',[int]$ctx=278528,[int]$repeat=11100,[int]$maxNew=8,[int]$chunk=0,[int]$prof=0)
$ErrorActionPreference='Stop'
Get-Process AilaServer,AilaWorker -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 2
if($sel -ne ''){ $env:AILA_QSA_SELECTOR=$sel } else { Remove-Item Env:AILA_QSA_SELECTOR -ErrorAction SilentlyContinue }
Remove-Item Env:AILA_Q4E_PROFILE_QSA -ErrorAction SilentlyContinue
if($prof -eq 1){ $env:AILA_Q4E_PROFILE_QSA='1' }
Remove-Item Env:AILA_TP_ATTN -ErrorAction SilentlyContinue
$out="C:\Aila\src\cc-$tag.txt"
"start $(Get-Date -Format 'HH:mm:ss')" | Out-File -FilePath $out -Encoding utf8
$sargs=@(
 '--model','C:\Aila\models\Qwen4-35B-A3B-BNB-NF4','--worker','C:\Aila\src\build\AilaWorker.exe',
 '--context',"$ctx",'--sessions','1','--no-mtp','--ple-host-ram','--host','127.0.0.1','--port','8080','--log-level','info'
)
if($chunk -gt 0){ $sargs += @('--prefill-chunk-size',"$chunk") }
$p=Start-Process -FilePath 'C:\Aila\src\build-server\AilaServer.exe' -ArgumentList $sargs -RedirectStandardOutput "C:\Aila\src\cc-$tag.out" -RedirectStandardError "C:\Aila\src\cc-$tag.err" -PassThru -WindowStyle Hidden
$ready=$false
for($i=0;$i -lt 180;$i++){ Start-Sleep -Seconds 1; if($p.HasExited){ "server exited" | Out-File $out -Append -Encoding utf8; break }; try{ if((Invoke-WebRequest -Uri 'http://127.0.0.1:8080/v1/models' -TimeoutSec 2 -UseBasicParsing).StatusCode -eq 200){$ready=$true;break} }catch{} }
if(-not $ready){ "not ready" | Out-File $out -Append -Encoding utf8; exit 1 }
$filler = ("The old clockmaker lived in a northern valley and wiped every clock each morning, listening to the many rhythms of ticking. " * $repeat)
$prompt = $filler + "`nSummarize the passage above in ONE sentence that names the clockmaker and his habit."
$warm = @{ model='Qwen4-35B-A3B-BNB-NF4'; messages=@(@{role='user'; content='Hello'}); max_tokens=4; temperature=0 } | ConvertTo-Json -Depth 6
$null = Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -Body ([Text.Encoding]::UTF8.GetBytes($warm)) -ContentType 'application/json; charset=utf-8' -TimeoutSec 600
$payload = @{ model='Qwen4-35B-A3B-BNB-NF4'; messages=@(@{role='user'; content=$prompt}); max_tokens=$maxNew; temperature=0 } | ConvertTo-Json -Depth 6
$t0=Get-Date
$r=Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -Body ([Text.Encoding]::UTF8.GetBytes($payload)) -ContentType 'application/json; charset=utf-8' -TimeoutSec 3600
$dt=((Get-Date)-$t0).TotalSeconds
"sec=$([math]::Round($dt,2)) prompt=$($r.usage.prompt_tokens) out=$($r.usage.completion_tokens)" | Out-File $out -Append -Encoding utf8
"TEXT>>>" | Out-File $out -Append -Encoding utf8
$r.choices[0].message.content | Out-File $out -Append -Encoding utf8
"<<<TEXT" | Out-File $out -Append -Encoding utf8
Get-Process AilaServer,AilaWorker -ErrorAction SilentlyContinue | Stop-Process -Force
