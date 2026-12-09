param(
  [int]$Repeat = 800,
  [int]$MaxTokens = 96,
  [string]$Out = 'E:\Aila-src\decode-bench.json',
  [string]$Uri = 'http://127.0.0.1:8080/v1/chat/completions'
)
$para = 'Long context decode benchmark filler paragraph. This text occupies context window so the model must attend over many tokens before answering. '
$content = ($para * $Repeat) + "`n`nSummarize the repeated filler in one short sentence."
$body = @{
  model = 'Qwen4-35B-A3B-BNB-NF4'
  messages = @(@{ role = 'user'; content = $content })
  max_tokens = $MaxTokens
  stream = $true
  temperature = 0
  stream_options = @{ include_usage = $true }
} | ConvertTo-Json -Depth 6 -Compress

$sw = [Diagnostics.Stopwatch]::StartNew()
$firstTokenMs = -1
$chunks = 0
$usage = $null
try {
  $req = [System.Net.HttpWebRequest]::Create($Uri)
  $req.Method = 'POST'
  $req.ContentType = 'application/json'
  $req.Timeout = 7200000
  $req.ReadWriteTimeout = 7200000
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
      }
    }
  }
  $reader.Close(); $resp.Close()
  $sw.Stop()
  $result = [ordered]@{
    ok = $true
    prompt_chars = $content.Length
    prompt_tokens = if ($usage) { $usage.prompt_tokens } else { $null }
    completion_tokens = if ($usage) { $usage.completion_tokens } else { $chunks }
    ttft_s = [math]::Round($firstTokenMs / 1000.0, 2)
    total_s = [math]::Round($sw.Elapsed.TotalSeconds, 2)
    prefill_tps = if ($usage -and $firstTokenMs -gt 0) { [math]::Round($usage.prompt_tokens / ($firstTokenMs / 1000.0), 1) } else { $null }
    decode_tps = if ($usage -and $sw.Elapsed.TotalMilliseconds -gt $firstTokenMs -and $usage.completion_tokens -gt 1) {
      [math]::Round(($usage.completion_tokens - 1) / (($sw.Elapsed.TotalMilliseconds - $firstTokenMs) / 1000.0), 2)
    } else { $null }
  }
} catch {
  $sw.Stop()
  $result = [ordered]@{ ok = $false; prompt_chars = $content.Length; error = $_.Exception.Message }
}
$result | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $Out -Encoding UTF8
