import json, sys, time, urllib.request, threading, os

# usage: dual_bench.py <port> <repeat> <out.json> [solo|pair]
port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
repeat = int(sys.argv[2]) if len(sys.argv) > 2 else 300
out = sys.argv[3] if len(sys.argv) > 3 else rf"E:\Aila-src\dual-{port}.json"
mode = sys.argv[4] if len(sys.argv) > 4 else "solo"

para = "长上下文推理测试段落。这里放置一些普通叙述文本，用于占用上下文窗口。模型需要在很长的输入中保持注意力，随后回答末尾提出的问题。"
question = "以上文本重复了同一个段落很多遍。请只回答一个问题：这段文字里反复出现的主题词是什么？"
nonce = os.urandom(8).hex()
content = nonce + " " + para * repeat + "\n\n" + question

body = {
    "model": "Qwen4-35B-A3B-BNB-NF4",
    "messages": [{"role": "user", "content": content}],
    "max_tokens": 32,
    "stream": False,
    "temperature": 0,
}
data = json.dumps(body).encode("utf-8")


def run(port, out, holder, key):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=data,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    r = {"chars": len(content), "port": port}
    try:
        with urllib.request.urlopen(req, timeout=14400) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        dt = time.time() - t0
        usage = payload.get("usage", {})
        pt = usage.get("prompt_tokens", 0)
        r.update(ok=True, seconds=round(dt, 1), prompt_tokens=pt,
                 prefill_tps=round(pt / dt, 1) if pt else 0)
    except Exception as e:
        r.update(ok=False, seconds=round(time.time() - t0, 1), error=repr(e))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(r, f, ensure_ascii=False, indent=2)
    holder[key] = r


if mode == "solo":
    h = {}
    run(port, out, h, "a")
    print(json.dumps(h["a"], ensure_ascii=False))
else:
    h = {}
    t0 = time.time()
    th = threading.Thread(target=run, args=(8081, out.replace(".json", "-b.json"), h, "b"))
    th.start()
    run(8080, out, h, "a")
    th.join()
    wall = time.time() - t0
    tot = sum(x.get("prompt_tokens", 0) for x in h.values())
    print(json.dumps({"wall": round(wall, 1), "a": h.get("a"), "b": h.get("b"),
                      "aggregate_prefill_tps": round(tot / wall, 1) if tot else 0},
                     ensure_ascii=False))
