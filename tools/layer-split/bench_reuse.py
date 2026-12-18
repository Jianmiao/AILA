import json, sys, time, urllib.request

repeat = int(sys.argv[1]) if len(sys.argv) > 1 else 500
out = sys.argv[2] if len(sys.argv) > 2 else r"C:\Aila\src\ctx-reuse.json"

para = "长上下文推理测试段落。这里放置一些普通叙述文本，用于占用上下文窗口。模型需要在很长的输入中保持注意力，随后回答末尾提出的问题。"
question = "以上文本重复了同一个段落很多遍。请只回答一个问题：这段文字里反复出现的主题词是什么？"
content = para * repeat + "\n\n" + question

body = {
    "model": "Qwen4-35B-A3B-BNB-NF4",
    "messages": [{"role": "user", "content": content}],
    "max_tokens": 32,
    "stream": False,
    "temperature": 0,
}
data = json.dumps(body).encode("utf-8")
req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=data,
                             headers={"Content-Type": "application/json"})
t0 = time.time()
result = {"chars": len(content)}
try:
    with urllib.request.urlopen(req, timeout=14400) as r:
        payload = json.loads(r.read().decode("utf-8"))
    dt = time.time() - t0
    usage = payload.get("usage", {})
    pt = usage.get("prompt_tokens", 0)
    result.update(ok=True, seconds=round(dt, 1), prompt_tokens=pt,
                  completion_tokens=usage.get("completion_tokens", 0),
                  prefill_tps=round(pt / dt, 1) if pt else 0,
                  answer=payload["choices"][0]["message"]["content"])
except Exception as e:
    result.update(ok=False, seconds=round(time.time() - t0, 1), error=repr(e))

with open(out, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print(json.dumps(result, ensure_ascii=False))
