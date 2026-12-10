import json, sys, time, urllib.request

prompt = sys.argv[1] if len(sys.argv) > 1 else "请写一段约四百字的短文，介绍长江的源头、流经省份和入海口。"
max_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 256
out = sys.argv[3] if len(sys.argv) > 3 else r"C:\Aila\src\decode.json"

body = {
    "model": "Qwen4-35B-A3B-BNB-NF4",
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": max_tokens,
    "stream": True,
    "temperature": 0,
}
data = json.dumps(body).encode("utf-8")
req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=data,
                             headers={"Content-Type": "application/json"})

result = {}
t0 = time.time()
t_first = None
chunks = 0
text = []
try:
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            ev = json.loads(payload)
            delta = ev.get("choices", [{}])[0].get("delta", {}).get("content")
            if delta:
                if t_first is None:
                    t_first = time.time()
                chunks += 1
                text.append(delta)
    t_end = time.time()
    ttft = (t_first - t0) if t_first else None
    decode_s = (t_end - t_first) if t_first else 0.0
    n = max(0, chunks - 1)
    result.update(ok=True, ttft_s=round(ttft, 3) if ttft else None,
                  decode_tokens=chunks, decode_seconds=round(decode_s, 2),
                  decode_tps=round(n / decode_s, 1) if decode_s > 0 and n > 0 else 0,
                  total_seconds=round(t_end - t0, 2),
                  answer="".join(text)[:120])
except Exception as e:
    result.update(ok=False, seconds=round(time.time() - t0, 1), error=repr(e))

with open(out, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print(json.dumps(result, ensure_ascii=False))
