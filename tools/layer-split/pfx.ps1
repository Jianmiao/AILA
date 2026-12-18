param([string]$tag='pfx',[int]$ctx=131072,[int]$repeat=5200,[int]$maxNew=4)
# Prefix-reuse probe: send the same long prompt twice in one server process and
# report wall time plus usage.prompt_tokens_details.cached_tokens for both runs.
# Needs --reuse-sessions 1 (server default) so the second send can hit Truncate(N-1).
$ErrorActionPreference='Stop'
Get-Process AilaServer,AilaWorker -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 2
foreach($v in 'AILA_QSA_SELECTOR','AILA_Q4E_PROFILE_QSA','AILA_TP_ATTN','AILA_PROFILE_Q4E_STAGES','AILA_PROFILE_Q4E_DECODE'){
  Remove-Item "Env:$v" -ErrorAction SilentlyContinue
}
$out="C:\Aila\src\pfx-$tag.txt"
"start $(Get-Date -Format 'HH:mm:ss')" | Out-File -FilePath $out -Encoding utf8
$sargs=@(
 '--model','C:\Aila\models\Qwen4-35B-A3B-BNB-NF4','--worker','C:\Aila\src\build\AilaWorker.exe',
 '--context',"$ctx",'--sessions','1','--no-mtp','--ple-host-ram','--host','127.0.0.1','--port','8080',
 '--log-level','info','--reuse-sessions','1'
)
$p=Start-Process -FilePath 'C:\Aila\src\build-server\AilaServer.exe' -ArgumentList $sargs -RedirectStandardOutput "C:\Aila\src\pfx-$tag.out" -RedirectStandardError "C:\Aila\src\pfx-$tag.err" -PassThru -WindowStyle Hidden
$ready=$false
for($i=0;$i -lt 180;$i++){ Start-Sleep -Seconds 1; if($p.HasExited){ "server exited" | Out-File $out -Append -Encoding utf8; break }; try{ if((Invoke-WebRequest -Uri 'http://127.0.0.1:8080/v1/models' -TimeoutSec 2 -UseBasicParsing).StatusCode -eq 200){$ready=$true;break} }catch{} }
if(-not $ready){ "not ready" | Out-File $out -Append -Encoding utf8; exit 1 }
$filler = ("The old clockmaker lived in a northern valley and wiped every clock each morning, listening to the many rhythms of ticking. " * $repeat)
$prompt = $filler + "`nSummarize the passage above in ONE sentence that names the clockmaker and his habit."
$payload = @{ model='Qwen4-35B-A3B-BNB-NF4'; messages=@(@{role='user'; content=$prompt}); max_tokens=$maxNew; temperature=0 } | ConvertTo-Json -Depth 6
foreach($n in 1,2){
  $t0=Get-Date
  $r=Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -Body ([Text.Encoding]::UTF8.GetBytes($payload)) -ContentType 'application/json; charset=utf-8' -TimeoutSec 3600
  $dt=((Get-Date)-$t0).TotalSeconds
  "run$n sec=$([math]::Round($dt,2)) prompt=$($r.usage.prompt_tokens) cached=$($r.usage.prompt_tokens_details.cached_tokens) out=$($r.usage.completion_tokens)" | Out-File $out -Append -Encoding utf8
  "run$n TEXT: $($r.choices[0].message.content)" | Out-File $out -Append -Encoding utf8
}
Get-Process AilaServer,AilaWorker -ErrorAction SilentlyContinue | Stop-Process -Force
