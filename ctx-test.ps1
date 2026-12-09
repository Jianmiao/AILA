param(
  [int]$Repeat = 500,
  [string]$Out = 'E:\Aila-src\ctx-test.json',
  [int]$MaxTokens = 32,
  [string]$Uri = 'http://127.0.0.1:8080/v1/chat/completions'
)
$para = '长上下文推理测试段落。这里放置一些普通叙述文本，用于占用上下文窗口。模型需要在很长的输入中保持注意力，随后回答末尾提出的问题。'
$filler = $para * $Repeat
$question = "以上文本重复了同一个段落很多遍。请只回答一个问题：这段文字里反复出现的主题词是什么？"
$content = $filler + "`n`n" + $question
$body = @{
  model = 'Qwen4-35B-A3B-BNB-NF4'
  messages = @(@{ role = 'user'; content = $content })
  max_tokens = $MaxTokens
  stream = $false
  temperature = 0
} | ConvertTo-Json -Depth 6 -Compress
$sw = [Diagnostics.Stopwatch]::StartNew()
try {
  $r = Invoke-RestMethod -Uri $Uri -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 14400
  $sw.Stop()
  $result = [ordered]@{
    ok = $true
    chars = $content.Length
    seconds = [math]::Round($sw.Elapsed.TotalSeconds, 1)
    prompt_tokens = $r.usage.prompt_tokens
    completion_tokens = $r.usage.completion_tokens
    prefill_tps = if ($r.usage.prompt_tokens -gt 0) { [math]::Round($r.usage.prompt_tokens / $sw.Elapsed.TotalSeconds, 1) } else { 0 }
    answer = $r.choices[0].message.content
  }
} catch {
  $sw.Stop()
  $result = [ordered]@{ ok = $false; chars = $content.Length; seconds = [math]::Round($sw.Elapsed.TotalSeconds, 1); error = $_.Exception.Message; detail = $_.ErrorDetails.Message }
}
$result | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $Out -Encoding UTF8

