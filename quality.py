"""Does more thinking give better answers? Asks the same MMLU-Pro questions at low, high and xhigh effort, marks them, compares.
usage: python3 quality.py PORT        (example: python3 quality.py 8000; about 210 questions x 3 efforts, resumes if stopped)
Questions come from mmlu-pro.jsonl (downloaded from Hugging Face on first use); answers go to quality-results.jsonl."""
import hashlib, http.client, json, os, re, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import comb, sqrt
from statistics import mean, median

import bench

EFFORTS = ("low", "high", "xhigh")
PER_SUBJECT = 15
LETTERS = "ABCDEFGHIJ"
KEYS = ("question_id", "question", "options", "answer", "category")
URL = ("https://datasets-server.huggingface.co/rows?dataset=TIGER-Lab/MMLU-Pro&config=default&split=test"
       "&length=100&offset=")
ANSWER = re.compile(r"^[\s*]*Answer[\s*]*:[\s*$(]*([A-J])[\s*$).]*$", re.M)


def fetch(url):
    for attempt in range(21):  # at most 20 retries per page, 15 s apart
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 20:  # only "slow down" is worth waiting for
                raise
        except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.IncompleteRead):
            if attempt == 20:
                raise
        time.sleep(15)


def load(path="mmlu-pro.jsonl"):
    if os.path.exists(path):
        with open(path) as f:
            return [json.loads(line) for line in f]
    rows, total = [], 1
    while len(rows) < total:
        page = fetch(URL + str(len(rows)))
        total = page["num_rows_total"]
        if not page["rows"]:
            raise RuntimeError(f"download stopped at {len(rows)} of {total} questions")
        rows += [{k: r["row"][k] for k in KEYS} for r in page["rows"]]
    with open(path + ".part", "w") as f:  # a half-written file never gets the real name
        f.writelines(json.dumps(r) + "\n" for r in rows)
    os.replace(path + ".part", path)
    return rows


def pick(rows, n=PER_SUBJECT):
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(r)
    key = lambda r: hashlib.sha256(str(r["question_id"]).encode()).hexdigest()
    return [r for c in sorted(by) for r in sorted(by[c], key=key)[:n]]


def prompt(row):
    return ("Answer this multiple-choice question. Finish with a last line of exactly this form: Answer: X\n"
            "where X is the letter of the best option.\n\n" + row["question"] + "\n\n"
            + "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(row["options"])))


def parse(text, options):
    found = ANSWER.findall(text or "")
    return found[-1] if found and LETTERS.index(found[-1]) < options else None


def interval(right, n):
    z, p = 1.96, right / n
    d = 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (mid - half), 100 * (mid + half)


def p_value(only_a, only_b):
    n = only_a + only_b
    return min(1, 2 * sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n) if n else 1.0


def gap(only_a, only_b, n):
    d = (only_b - only_a) / n
    half = 1.96 * sqrt(only_a + only_b - (only_b - only_a) ** 2 / n) / n
    return 100 * d, 100 * (d - half), 100 * (d + half)


def saved(out):
    """Rows already in `out`; a last line that is cut off or unreadable is removed from the file first."""
    if not os.path.exists(out):
        return []
    with open(out) as f:
        lines = f.readlines()
    try:
        if lines and lines[-1].endswith("\n"):
            json.loads(lines[-1])
        elif lines:
            raise ValueError
    except ValueError:
        lines.pop()
        with open(out, "w") as f:
            f.writelines(lines)
    return [json.loads(line) for line in lines]


def run(base, questions, out="quality-results.jsonl", workers=4):
    have = {(r["question_id"], r["effort"]) for r in saved(out)}
    todo = [(q, e) for q in questions for e in EFFORTS if (q["question_id"], e) not in have]
    if not todo:
        return
    model = bench.get(base, "/v1/models")["data"][0]["id"]

    def work(job):
        q, effort = job
        d = bench.ask(base, model, prompt(q), effort, 32000)
        c, u = d["choices"][0], d["usage"]
        picked = None if c["finish_reason"] == "length" else parse(c["message"].get("content"), len(q["options"]))
        return {"question_id": q["question_id"], "category": q["category"], "effort": effort, "answer": q["answer"],
                "picked": picked, "right": picked == q["answer"], "finish": c["finish_reason"],
                "out": u["completion_tokens"], "thinking": u["completion_tokens_details"]["reasoning_tokens"]}

    pool = ThreadPoolExecutor(workers)
    futures = [pool.submit(work, job) for job in todo]
    written, error = set(), None
    with open(out, "a") as f:
        def write(fut):
            written.add(fut)
            f.write(json.dumps(fut.result()) + "\n")
            f.flush()
            if len(written) % 30 == 0:
                print(f"{len(written)} of {len(todo)} done", flush=True)

        try:
            for fut in as_completed(futures):
                if fut.exception():
                    error = fut.exception()
                    break
                write(fut)
        except KeyboardInterrupt as e:  # Ctrl+C: same path as a failed request
            error = e
        pool.shutdown(cancel_futures=True)  # waits for the requests already running
        for fut in futures:  # keep what finished meanwhile
            if error and fut not in written and not fut.cancelled() and not fut.exception():
                write(fut)
    if error:
        raise error


def pts(x):
    return f"{round(x, 1) + 0.0:+.1f}"


def report(rows):
    by = {}
    for r in rows:
        by.setdefault(r["question_id"], {})[r["effort"]] = r
    full = [v for v in by.values() if len(v) == len(EFFORTS)]
    n = len(full)
    if not n:
        return "No question was answered at all three efforts."
    lines = [f"Incomplete: {n} of {len(by)} questions answered at all three efforts.", ""] if n < len(by) else []
    lines += ["| Effort | Right (%) | 95 % range | No answer (incl. cut off) | Cut off | Thinking tokens median "
              "| Thinking tokens average |", "|---|---|---|---|---|---|---|"]
    for e in EFFORTS:
        rs = [v[e] for v in full]
        right = sum(r["right"] for r in rs)
        lo, hi = interval(right, n)
        think = [r["thinking"] for r in rs]
        lines.append(f"| {e} | {100 * right / n:.1f} | {lo:.1f} to {hi:.1f} | {sum(r['picked'] is None for r in rs)} of {n} "
                     f"| {sum(r['finish'] == 'length' for r in rs)} of {n} | {median(think):.0f} | {mean(think):.0f} |")
    lines += ["", "| Pair | Only the first right | Only the second right | Gap (second minus first) | p | Result |",
              "|---|---|---|---|---|---|"]
    for a, b in (("low", "high"), ("high", "xhigh"), ("low", "xhigh")):
        oa = sum(v[a]["right"] and not v[b]["right"] for v in full)
        ob = sum(v[b]["right"] and not v[a]["right"] for v in full)
        g, lo, hi = gap(oa, ob, n)
        p = p_value(oa, ob)
        result = f"clear difference: {b if ob > oa else a} is better" if p < 0.05 else "no clear difference"
        name = f"{a}→{b}" + (" (main question)" if (a, b) == ("low", "high") else "")
        lines.append(f"| {name} | {oa} | {ob} | {pts(g)} points ({round(lo, 1) + 0.0:.1f} to {round(hi, 1) + 0.0:.1f}) "
                     f"| {p:.3f} | {result} |")
    return "\n".join(lines + ["", "The two extra pairs are not corrected for multiple comparisons."])


def main(argv):
    if not argv:
        sys.exit(__doc__)
    questions = pick(load())
    run(f"http://127.0.0.1:{argv[0]}", questions)
    ids = {q["question_id"] for q in questions}
    print(report([r for r in saved("quality-results.jsonl") if r["question_id"] in ids]))


if __name__ == "__main__":
    main(sys.argv[1:])
