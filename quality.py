"""Does more thinking give better answers? Asks the same MMLU-Pro questions at low, high and xhigh effort, marks them, compares.
usage: python3 quality.py PORT        (example: python3 quality.py 8000; about 210 questions x 3 efforts, resumes if stopped)
       python3 quality.py PORT EFFORT OUT_FILE   (one effort: low, medium, high or xhigh; answers go to OUT_FILE)
       python3 quality.py compare EFFORT FILE_A FILE_B   (the same questions, model A against model B, at one effort)
Use a separate OUT_FILE per model: rows hold no model name, so a shared file would pass one model's answers off as the other's.
Questions come from mmlu-pro.jsonl (downloaded from Hugging Face on first use); the first form saves to quality-results.jsonl."""
import hashlib, http.client, json, os, re, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import comb, sqrt
from statistics import mean, median

import bench

EFFORTS = ("low", "high", "xhigh")
LEVELS = ("low", "medium", "high", "xhigh")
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


def run(base, questions, out="quality-results.jsonl", workers=4, efforts=EFFORTS):
    have = {(r["question_id"], r["effort"]) for r in saved(out)}
    todo = [(q, e) for q in questions for e in efforts if (q["question_id"], e) not in have]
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


PAIR_HEAD = ("| Pair | Only the first right | Only the second right | Gap (second minus first) | p | Result |\n"
             "|---|---|---|---|---|---|")


def score_head(first):
    return (f"| {first} | Right (%) | 95 % range | No answer (incl. cut off) | Cut off | Thinking tokens median "
            "| Thinking tokens average |\n|---|---|---|---|---|---|---|")


def score_row(name, rs):
    n, right, think = len(rs), sum(r["right"] for r in rs), [r["thinking"] for r in rs]
    lo, hi = interval(right, n)
    return (f"| {name} | {100 * right / n:.1f} | {lo:.1f} to {hi:.1f} | {sum(r['picked'] is None for r in rs)} of {n} "
            f"| {sum(r['finish'] == 'length' for r in rs)} of {n} | {median(think):.0f} | {mean(think):.0f} |")


def pair_row(label, a, b, right_a, right_b):
    """Row for lists of right/wrong flags of the same questions; `a` and `b` name the first and second."""
    n = len(right_a)
    oa = sum(x and not y for x, y in zip(right_a, right_b))
    ob = sum(y and not x for x, y in zip(right_a, right_b))
    g, lo, hi = gap(oa, ob, n)
    p = p_value(oa, ob)
    result = f"clear difference: {b if ob > oa else a} is better" if p < 0.05 else "no clear difference"
    return (f"| {label} | {oa} | {ob} | {pts(g)} points ({round(lo, 1) + 0.0:.1f} to {round(hi, 1) + 0.0:.1f}) "
            f"| {p:.3f} | {result} |")


def report(rows):
    by = {}
    for r in rows:
        by.setdefault(r["question_id"], {})[r["effort"]] = r
    full = [v for v in by.values() if len(v) == len(EFFORTS)]
    n = len(full)
    if not n:
        return "No question was answered at all three efforts."
    lines = [f"Incomplete: {n} of {len(by)} questions answered at all three efforts.", ""] if n < len(by) else []
    lines += [score_head("Effort")]
    for e in EFFORTS:
        lines.append(score_row(e, [v[e] for v in full]))
    lines += ["", PAIR_HEAD]
    for a, b in (("low", "high"), ("high", "xhigh"), ("low", "xhigh")):
        lines.append(pair_row(f"{a}→{b}" + (" (main question)" if (a, b) == ("low", "high") else ""), a, b,
                              [v[a]["right"] for v in full], [v[b]["right"] for v in full]))
    return "\n".join(lines + ["", "The two extra pairs are not corrected for multiple comparisons."])


def compare(rows_a, rows_b, effort, name_a, name_b):
    by = lambda rows: {r["question_id"]: r for r in rows if r["effort"] == effort}  # the last row of a question counts
    a, b = by(rows_a), by(rows_b)
    ids = sorted(a.keys() & b.keys())
    if not ids:
        return f"No question was answered by both at {effort} effort."
    for i in ids:
        if a[i]["answer"] != b[i]["answer"]:
            raise ValueError(f"the files disagree on the right answer to question {i}")
    ra, rb = [a[i] for i in ids], [b[i] for i in ids]
    lines = [f"Incomplete: {len(ids)} questions compared, {len(a)} in {name_a} and {len(b)} in {name_b}.", ""] \
        if len(a) != len(ids) or len(b) != len(ids) else []
    lines += [score_head(f"Model, {effort} effort"), score_row(name_a, ra), score_row(name_b, rb), "", PAIR_HEAD]
    lines.append(pair_row(f"{name_a}→{name_b} (main question)", name_a, name_b, [r["right"] for r in ra],
                          [r["right"] for r in rb]))
    done = [(x, y) for x, y in zip(ra, rb) if "length" not in (x["finish"], y["finish"])]
    if done:
        lines.append(pair_row(f"both finished, {len(done)} of {len(ids)} questions", name_a, name_b,
                              [x["right"] for x, _ in done], [y["right"] for _, y in done]))
    return "\n".join(lines)


def main(argv):
    if argv[:1] == ["compare"]:
        if len(argv) != 4 or argv[1] not in LEVELS:
            sys.exit(__doc__)
        for path in argv[2:]:
            if not os.path.exists(path):
                sys.exit(f"{path} not found")
        rows = [[json.loads(line) for line in open(path)] for path in argv[2:]]
        return print(compare(rows[0], rows[1], argv[1], argv[2], argv[3]))
    if len(argv) not in (1, 3) or not argv[0].isdigit():
        sys.exit(__doc__)
    if len(argv) == 3:
        effort, out = argv[1:]
        if (effort not in LEVELS or not out.endswith(".jsonl") or os.path.basename(out) == "quality-results.jsonl"
                or any(r["effort"] != effort for r in saved(out))):
            sys.exit(__doc__)
    questions = pick(load())
    base = f"http://127.0.0.1:{argv[0]}"
    if len(argv) == 3:
        run(base, questions, out, efforts=(effort,))
        return print(f"Saved {sum(r['effort'] == effort for r in saved(out))} answers in {out}.")
    run(base, questions)
    ids = {q["question_id"] for q in questions}
    print(report([r for r in saved("quality-results.jsonl") if r["question_id"] in ids]))


if __name__ == "__main__":
    main(sys.argv[1:])
