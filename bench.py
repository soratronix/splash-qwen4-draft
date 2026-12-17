"""Same prompts against a Splash server; prints server-side decode tok/s and end-to-end tok/s.
usage: python3 bench.py PORT [effort]
       python3 bench.py 8000 suite                  all five tests, 3 runs each, Markdown tables
       python3 bench.py 8000 suite length start     only those tests (effort, length, task, parallel, start)
       python3 bench.py 1234 lmstudio MODEL [effort]   same 3 prompts on LM Studio's own engine, to compare without a draft
       python3 bench.py PORT stream [effort]   same 3 prompts, timed from the client over a stream, on any OpenAI-compatible server
The suite unloads the model during the start test; run nothing else on the server meanwhile."""
import json, sys, time, urllib.request, uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from statistics import median

PROMPTS = {
    "code": "Write a Python function that returns the first n primes, with a short docstring.",
    "explain": "Explain how TCP congestion control works, in about 300 words.",
    "refactor": "Refactor this into idiomatic Python and explain each change:\n"
                + "def f(l):\n  r=[]\n  for i in range(len(l)):\n    if l[i]%2==0:\n      r.append(l[i]*l[i])\n  return r\n" * 3,
}
HEAT = ["nominal", "fair", "serious", "critical"]
COLOURS = ["red", "blue", "green", "amber", "white", "black"]


def get(base, path):
    return json.load(urllib.request.urlopen(base + path, timeout=60))


def post(base, path, body):
    req = urllib.request.Request(base + path, json.dumps(body).encode(),
                                 {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))


def unique():
    return f"Run {uuid.uuid4().hex}"


def filler(tokens, tag):
    n = round(tokens / 15.7)
    return "\n".join([tag] + [f"Entry {i}: the {COLOURS[i % 6].upper()} crate moved to bay {i % 9 + 1}."
                              for i in range(1, n + 1)])


def ratio(a, b):
    return a / b if a is not None and b else None


def to_row(test, case, d, thermal):
    u, lat = d["usage"], d["metrics"]["request_latency"]
    spec = d["metrics"].get("speculation", {})
    prompt, cached = u["prompt_tokens"], u["prompt_tokens_details"]["cached_tokens"]
    out, thinking = u["completion_tokens"], u["completion_tokens_details"]["reasoning_tokens"]
    tps = lat.get("stream_tokens_per_second")
    think_s = ratio(thinking, tps)
    return {
        "test": test, "case": case, "thermal": thermal, "prompt": prompt, "cached": cached,
        "out": out, "thinking": thinking, "finish": d["choices"][0]["finish_reason"],
        "queue_ms": lat["queue_to_start_ms"], "ttft_ms": lat["ttft_ms"], "wall_ms": lat["wall_ms"],
        "read_tps": ratio((prompt - cached) * 1000, lat["start_to_first_token_ms"]),
        "tps": tps,
        "per_cycle": ratio(out, spec.get("cycles")),
        "accepted": ratio(spec.get("accepted_draft_tokens"), spec.get("drafted_tokens")),
        "answer_ms": None if think_s is None else lat["ttft_ms"] + think_s * 1000,
    }


def worse(a, b):
    return max(a, b, key=lambda s: HEAT.index(s) if s in HEAT else len(HEAT))


def spread(values, digits=0, scale=1):
    v = sorted(x * scale for x in values if x is not None)
    if not v:
        return "–"
    f = lambda x: f"{x:.{digits}f}"
    lo, mid, hi = f(v[0]), f(median(v)), f(v[-1])
    return mid if lo == hi else f"{mid} ({lo}–{hi})"


def table(rows, first, cols, flag_cut=False):
    cases = {}
    for r in rows:
        cases.setdefault(r["case"], []).append(r)
    cut = flag_cut and any(r["finish"] == "length" for r in rows)
    heads = [first] + [c[0] for c in cols] + (["Cut off"] if cut else [])
    lines = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    for case, rs in cases.items():
        cells = [case] + [spread([r[key] for r in rs], digits, scale) for _, key, digits, scale in cols]
        if cut:
            cells.append(f"{sum(r['finish'] == 'length' for r in rs)} of {len(rs)}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def wait_cool(base, limit=540, pause=10):
    start = time.monotonic()
    while True:
        state = get(base, "/status")["thermal_state"]
        left = limit - (time.monotonic() - start)
        if state == "nominal" or left <= 0:
            return state
        time.sleep(min(pause, left))


PARAGRAPH = (
    "On a grey Tuesday in Marrow Bay, the harbour master Tamsin Ardle noticed that the morning ferry had not "
    "arrived. She walked to the end of the pier, where Oskar the net mender told her that the ferry had left "
    "the far island at six but turned back after a loose cable caught in its propeller. By nine o'clock the "
    "whole town knew. The baker sent warm rolls to the dock for the stranded passengers, the school moved its "
    "trip from Wednesday to Friday, and the market stall owners agreed to stay open late on Thursday evening "
    "to make up for the lost customers. When the ferry finally limped in at noon on 14 March, nobody was "
    "angry. The captain apologised twice, the mechanic promised a full repair by the weekend, and Tamsin wrote "
    "the whole story into the harbour log, adding a note that the town should buy a spare cable before spring."
)
TASKS = {
    "code": "Write a Python function that merges overlapping time intervals, with a short docstring and two examples.",
    "prose": "Write a short story of about 300 words about a lighthouse keeper who finds a message in a bottle.",
    "summary": "Summarise this paragraph in three sentences.\n\n" + PARAGRAPH,
    "JSON": "Extract the people, places and dates from this paragraph as JSON with the keys people, places and dates.\n\n" + PARAGRAPH,
    "translation": "Translate this paragraph into French.\n\n" + PARAGRAPH,
}
PUZZLES = {
    "puzzle": "Four crews (A, B, C and D) each use the single loading dock for one hour, starting on the hour between "
              "08:00 and 11:00. A cannot start before 09:00. B must finish before C starts. D must start immediately "
              "after A finishes. C cannot go last. Give one valid order with start times and check it against every rule.",
    "compare": "A small bakery must choose one oven. Option 1 costs 4800 and uses 6 units of power a day. Option 2 costs "
               "6500 and uses 4 units. Option 3 costs 9000 and uses 3 units. A unit of power costs 12 and the bakery "
               "runs 300 days a year. Compare the three options over five years, show the arithmetic and recommend one.",
}
TOPICS = ["a bakery at dawn", "the history of tea", "a mountain train journey", "how bridges stay up"]


def ask(base, model, text, effort, max_tokens):  # text: one user message, or a list of messages
    messages = [{"role": "user", "content": text}] if isinstance(text, str) else text
    return post(base, "/v1/chat/completions", {"model": model, "reasoning_effort": effort, "max_tokens": max_tokens,
                                              "messages": messages})


def one(model, text, effort, max_tokens):
    return lambda base: [ask(base, model, text, effort, max_tokens)]


# Each test builds its (case, step) list fresh every round, so every round has new prompts.
# A step takes the base URL and returns the response dicts of one case.
def effort_cases(model):
    return [(f"{name}, {e}", one(model, f"{unique()}\n{text}", e, 16000))
            for name, text in PUZZLES.items() for e in ("low", "high", "xhigh")]


def length_cases(model):
    ask_for = "\n\nSummarise what happened to the crates in about 150 words."
    return [(name, one(model, filler(n, unique()) + ask_for, "low", 300))
            for name, n in (("1K", 1000), ("8K", 8000), ("32K", 32000), ("128K", 128000))]


def task_cases(model):
    return [(name, one(model, f"{unique()}\n{text}", "low", 8192)) for name, text in TASKS.items()]


def parallel_cases(model):
    def batch(n):
        def step(base):
            with ThreadPoolExecutor(n) as pool:
                return list(pool.map(lambda t: ask(base, model, f"{unique()}\nWrite about 800 words on {t}.",
                                                   "low", 512), TOPICS[:n]))
        return step
    return [(str(n), batch(n)) for n in (1, 2, 4)]


def start_cases(model):
    def unload(base):
        post(base, "/v1/memory/release", {})
        return [ask(base, model, f"{unique()}\nSay hello in one short sentence.", "low", 64)]
    text = filler(8000, unique())  # shared by the last three cases of this round only
    q1 = text + "\n\nWhat colour was the crate in the first entry?"
    q2 = "Which bay did the crate in the second entry go to?"
    answer = []

    def new_text(base):
        d = ask(base, model, q1, "low", 400)
        answer[:] = [d["choices"][0]["message"].get("content") or ""]  # empty if cut off while thinking
        return [d]

    def same_chat(base):
        turns = [{"role": "user", "content": q1}, {"role": "assistant", "content": answer[0]},
                 {"role": "user", "content": q2}]
        return [ask(base, model, turns, "low", 64)]
    return [("ready", one(model, f"{unique()}\nSay hello in one short sentence.", "low", 64)),
            ("after unload", unload), ("new 8K text", new_text), ("same chat, next question", same_chat),
            ("new chat, same text", one(model, text + "\n\n" + q2, "low", 64))]


TESTS = {"effort": effort_cases, "length": length_cases, "task": task_cases,
         "parallel": parallel_cases, "start": start_cases}
# title, first column heading, columns (heading, key, digits, scale), flag cut-off answers
TABLES = {
    "effort": ("Effort", "Prompt, effort", [("Thinking tokens", "thinking", 0, 1), ("Wait for answer (s)", "answer_ms", 1, 0.001),
                                           ("Total time (s)", "wall_ms", 1, 0.001), ("tok/s", "tps", 0, 1)], True),
    "length": ("Prompt length", "Prompt", [("Prompt tokens", "prompt", 0, 1), ("Time to first token (s)", "ttft_ms", 1, 0.001),
                                          ("Prompt read tok/s", "read_tps", 0, 1), ("tok/s", "tps", 0, 1)], False),
    "task": ("Task type", "Task", [("tok/s", "tps", 0, 1), ("Tokens per cycle", "per_cycle", 1, 1),
                                   ("Draft accepted (%)", "accepted", 0, 100), ("Output tokens", "out", 0, 1),
                                   ("Thinking tokens", "thinking", 0, 1)], True),
    "parallel": ("Requests at once", "Chats at once", [("tok/s per chat", "tps", 0, 1), ("Total tok/s", "total_tps", 0, 1)], False),
    "start": ("Start-up and follow-ups", "Step", [("Time to first token (ms)", "ttft_ms", 0, 1), ("Prompt tokens", "prompt", 0, 1),
                                                  ("From cache", "cached", 0, 1)], False),
}


def suite(base, names, runs=3, out="results.jsonl", cool_budget=600):
    for n in names:
        if n not in TESTS:
            sys.exit(f"unknown test: {n} (choose from {', '.join(TESTS)})")
    model = get(base, "/v1/models")["data"][0]["id"]
    ask(base, model, "hi", "low", 16)  # warm-up
    left, every = cool_budget, []
    with open(out, "a") as f:
        for name in (n for n in TESTS if n in names):
            title, first, cols, flag_cut = TABLES[name]
            rows = []
            for _ in range(runs):
                for case, step in TESTS[name](model):
                    t = time.monotonic()
                    before = wait_cool(base, limit=min(540, left))
                    left -= time.monotonic() - t
                    t = time.monotonic()
                    ds = step(base)
                    wall = time.monotonic() - t
                    thermal = worse(before, get(base, "/status")["thermal_state"])
                    new = [to_row(name, case, d, thermal) for d in ds]
                    if name == "parallel":
                        for i, r in enumerate(new):  # once per batch, so the table counts it once
                            r["total_tps"] = sum(x["out"] for x in new) / wall if i == 0 else None
                    for r in new:
                        f.write(json.dumps(r) + "\n")
                        f.flush()
                    rows += new
            print(f"### {title}\n\n{table(rows, first, cols, flag_cut)}")
            hot = dict.fromkeys(r["case"] for r in rows if r["thermal"] != "nominal")
            if hot:
                print("Not cool: " + ", ".join(hot))
            print()
            every += rows
    print("Mac state during runs: " + ", ".join(f"{k} {v}" for k, v in Counter(r["thermal"] for r in every).items()))
    print(f"Peak memory: {get(base, '/status')['memory_actual']['peak_bytes'] / 1e9:.1f} GB")


def quick(base, effort):
    model = get(base, "/v1/models")["data"][0]["id"]
    print(f"model={model} effort={effort}")
    post(base, "/v1/chat/completions",
         {"model": model, "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]})  # warm-up
    for name, p in PROMPTS.items():
        t = time.time()
        d = post(base, "/v1/chat/completions",
                 {"model": model, "reasoning_effort": effort, "max_tokens": 1024,
                  "messages": [{"role": "user", "content": p}]})
        wall = time.time() - t
        u, m = d["usage"], d.get("metrics", {})
        s = m.get("speculation", {})
        n = u["completion_tokens"]
        cyc = s.get("cycles") or 0
        print(f"{name:9} out={n:5}  decode={d['timings']['predicted_per_second']:6.1f} tok/s  "
              f"end-to-end={n / wall:6.1f} tok/s  ttft={m['request_latency']['ttft_ms']:6.0f}ms  "
              f"tokens/cycle={n / cyc if cyc else 0:4.2f}")


def sse_times(lines, clock):
    t_first = t_last = usage = timings = None
    n = 0
    for line in lines:
        if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
            continue
        obj = json.loads(line[5:])
        if "error" in obj:
            raise RuntimeError(obj["error"])
        usage = obj.get("usage") or usage
        timings = obj.get("timings") or timings
        for c in obj.get("choices") or []:
            d = c.get("delta") or {}
            if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                t_last = clock()
                t_first = t_first if t_first is not None else t_last
                n += 1
    return t_first, t_last, n, usage, timings


def stream(base, effort):
    model = get(base, "/v1/models")["data"][0]["id"]
    print(f"model={model} effort={effort} temperature=1.0 top_p=0.95 top_k=20 (client-timed stream)")
    post(base, "/v1/chat/completions",
         {"model": model, "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]})  # warm-up
    for name, p in PROMPTS.items():
        body = {"model": model, "reasoning_effort": effort, "max_tokens": 1024, "temperature": 1.0, "top_p": 0.95,
                "top_k": 20, "stream": True, "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": p}]}
        req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"content-type": "application/json"})
        start = time.perf_counter()
        with urllib.request.urlopen(req, timeout=1800) as r:
            t_first, t_last, chunks, usage, timings = sse_times(r, time.perf_counter)
        wall = time.perf_counter() - start
        usage, timings = usage or {}, timings or {}
        n = usage.get("completion_tokens", chunks)
        decode = "   n/a" if t_first is None or t_last == t_first else f"{(n - 1) / (t_last - t_first):6.1f} tok/s"
        ttft = "   n/a" if t_first is None else f"{(t_first - start) * 1000:6.0f}ms"
        think = usage.get("completion_tokens_details", {}).get("reasoning_tokens", "n/a")
        server = usage.get("generation_tokens_per_second", timings.get("predicted_per_second", "n/a"))
        server = f"{server:.1f}" if isinstance(server, (int, float)) else server
        print(f"{name:9} out={n:5}  decode={decode}  end-to-end={n / wall:6.1f} tok/s  ttft={ttft}  "
              f"think={think}  server={server}" + ("" if "completion_tokens" in usage else " (chunks)"))


def lmstudio(base, model, effort):
    path = "/api/v0/chat/completions"
    d = post(base, path, {"model": model, "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]})  # warm-up
    r = d.get("runtime", {})
    draft = lambda d: " draft=YES" if any("draft" in k for k in d.get("stats", {})) else ""
    print(f"model={model} effort={effort} engine={r.get('name')} {r.get('version')} draft={'YES' if draft(d) else 'no'}")
    for name, p in PROMPTS.items():
        d = post(base, path, {"model": model, "reasoning_effort": effort, "max_tokens": 1024,
                              "messages": [{"role": "user", "content": p}]})
        s = d["stats"]
        print(f"{name:9} out={d['usage']['completion_tokens']:5}  decode={s['tokens_per_second']:6.1f} tok/s  "
              f"ttft={s['time_to_first_token'] * 1000:6.0f}ms{draft(d)}")


def main(argv):
    if not argv:
        sys.exit(__doc__)
    base = f"http://127.0.0.1:{argv[0]}"
    if argv[1:2] == ["suite"]:
        suite(base, argv[2:] or list(TESTS))
    elif argv[1:2] == ["stream"]:
        stream(base, argv[2] if len(argv) > 2 else "low")
    elif argv[1:2] == ["lmstudio"]:
        if len(argv) < 3:
            sys.exit(__doc__)
        lmstudio(base, argv[2], argv[3] if len(argv) > 3 else "low")
    else:
        quick(base, argv[1] if len(argv) > 1 else "low")


if __name__ == "__main__":
    main(sys.argv[1:])
