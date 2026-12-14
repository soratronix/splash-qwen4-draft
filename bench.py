"""Same prompts against a Splash server; prints server-side decode tok/s and end-to-end tok/s.
usage: python3 bench.py PORT [effort]"""
import json, sys, time, urllib.request

PORT = sys.argv[1]
EFFORT = sys.argv[2] if len(sys.argv) > 2 else "low"
BASE = f"http://127.0.0.1:{PORT}/v1"
PROMPTS = {
    "code": "Write a Python function that returns the first n primes, with a short docstring.",
    "explain": "Explain how TCP congestion control works, in about 300 words.",
    "refactor": "Refactor this into idiomatic Python and explain each change:\n"
                + "def f(l):\n  r=[]\n  for i in range(len(l)):\n    if l[i]%2==0:\n      r.append(l[i]*l[i])\n  return r\n" * 3,
}

def post(body):
    req = urllib.request.Request(BASE + "/chat/completions", json.dumps(body).encode(),
                                 {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))

model = json.load(urllib.request.urlopen(BASE + "/models"))["data"][0]["id"]
print(f"model={model} effort={EFFORT}")
post({"model": model, "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]})  # warm-up
for name, p in PROMPTS.items():
    t = time.time()
    d = post({"model": model, "reasoning_effort": EFFORT, "max_tokens": 1024,
              "messages": [{"role": "user", "content": p}]})
    wall = time.time() - t
    u, m = d["usage"], d.get("metrics", {})
    s = m.get("speculation", {})
    n = u["completion_tokens"]
    cyc = s.get("cycles") or 0
    print(f"{name:9} out={n:5}  decode={d['timings']['predicted_per_second']:6.1f} tok/s  "
          f"end-to-end={n / wall:6.1f} tok/s  ttft={m['request_latency']['ttft_ms']:6.0f}ms  "
          f"tokens/cycle={n / cyc if cyc else 0:4.2f}")
