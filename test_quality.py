import io
import itertools
import json
import os
import random
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

import quality

KEYS = {"question_id", "category", "effort", "answer", "picked", "right", "finish", "out", "thinking"}


def q(i, category="geo", text=None, answer="A"):
    """One invented question with four options."""
    return {"question_id": i, "category": category, "question": text or f"Invented question number {i}?",
            "options": ["red", "blue", "green", "amber"], "answer": answer}


@pytest.fixture
def fake():
    """Fake server on port 0. Records (path, body) of every request.
    state["answer"](prompt text, effort) -> (content, finish_reason, reasoning_tokens, completion_tokens);
    state["fail_if"](body) -> True means HTTP 500."""
    requests = []
    state = {"answer": lambda text, effort: ("Answer: A", "stop", 10, 15), "fail_if": None}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, obj, code=200):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            requests.append((self.path, None))
            self.reply({"data": [{"id": "fake"}]} if self.path == "/v1/models" else {}, 200 if self.path == "/v1/models" else 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            requests.append((self.path, body))
            if state["fail_if"] and state["fail_if"](body):
                return self.reply({}, 500)
            content, finish, thinking, out = state["answer"](body["messages"][0]["content"], body["reasoning_effort"])
            self.reply({"choices": [{"finish_reason": finish, "message": {"content": content}}],
                        "usage": {"completion_tokens": out, "completion_tokens_details": {"reasoning_tokens": thinking}}})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield SimpleNamespace(base=f"http://127.0.0.1:{server.server_port}", requests=requests, state=state)
    server.shutdown()
    server.server_close()


def chats(fake):
    return [b for path, b in fake.requests if path == "/v1/chat/completions"]


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def cells(text, start):
    """Cells of the first Markdown table row that starts with `start`."""
    line = next(l for l in text.splitlines() if l.startswith(start))
    return [c.strip() for c in line.strip("|").split("|")]


def test_pick():
    rows = [q(c * 100 + i, category=f"cat{c}") for c in range(3) for i in range(20)]
    picked = quality.pick(rows)
    assert len(picked) == 45
    assert [sum(r["category"] == f"cat{c}" for r in picked) for c in range(3)] == [15, 15, 15]
    shuffled = rows[:]
    random.Random(1).shuffle(shuffled)
    assert quality.pick(shuffled) == picked


def test_prompt_lists_options():
    text = quality.prompt(q(1, text="What colour is grass?"))
    assert text.startswith("Answer this multiple-choice question.")
    assert "\n\nWhat colour is grass?\n\nA. red\nB. blue\nC. green\nD. amber" in text


@pytest.mark.parametrize("text, options, letter", [
    ("...\nAnswer: C", 4, "C"),
    ("Answer: A\nno wait\n**Answer: (B)**", 4, "B"),
    ("**Answer:** C", 4, "C"),
    ("**Answer**: C", 4, "C"),
    ("Answer: $C$", 4, "C"),
    ("Answer: J", 4, None),
    (None, 4, None),
    ("", 4, None),
    ("Answer: Because", 4, None),
    ("Answer: I think C", 4, None),
    ("Answer: A or B", 4, None),
])
def test_parse(text, options, letter):
    assert quality.parse(text, options) == letter


def test_statistics():
    assert round(quality.p_value(1, 9), 4) == 0.0215
    assert quality.p_value(5, 5) == 1
    assert quality.p_value(0, 0) == 1
    assert tuple(round(x, 1) for x in quality.gap(1, 9, 210)) == (3.8, 0.9, 6.7)
    assert quality.gap(0, 0, 210) == (0, 0, 0)
    assert tuple(round(x, 1) for x in quality.interval(178, 210)) == (79.3, 89.0)
    assert tuple(round(x, 1) for x in quality.interval(15, 15)) == (79.6, 100.0)


def test_run_writes_and_resumes(fake, tmp_path):
    qs = [q(1, text="Which colour is the sky?", answer="B"), q(2, text="Which colour is grass?", answer="A")]
    thinks = {"low": 10, "high": 20, "xhigh": 30}
    letter = {"low": "A", "high": "B", "xhigh": "C"}

    def answer(text, effort):
        n = 1 if "sky" in text else 2
        return f"Some reasoning.\nAnswer: {letter[effort]}", "stop", thinks[effort] * n, thinks[effort] * n + 5

    fake.state["answer"] = answer
    out = tmp_path / "r.jsonl"
    quality.run(fake.base, qs, out=str(out))
    rows = {(r["question_id"], r["effort"]): r for r in read_rows(out)}
    assert len(rows) == 6
    for i, want in ((1, "B"), (2, "A")):
        for e in quality.EFFORTS:
            r = rows[(i, e)]
            assert set(r) == KEYS
            assert (r["picked"], r["right"], r["answer"], r["finish"]) == (letter[e], letter[e] == want, want, "stop")
            assert (r["thinking"], r["out"], r["category"]) == (thinks[e] * i, thinks[e] * i + 5, "geo")
    assert {r["right"] for r in rows.values()} == {True, False}
    bodies = chats(fake)
    assert sorted(("sky" in b["messages"][0]["content"], b["reasoning_effort"]) for b in bodies) == sorted(
        (s, e) for s in (True, False) for e in quality.EFFORTS)
    assert {b["max_tokens"] for b in bodies} == {32000}
    assert all([m["role"] for m in b["messages"]] == ["user"] for b in bodies)
    assert {b["messages"][0]["content"] for b in bodies} == {quality.prompt(q) for q in qs}

    before = len(fake.requests)
    quality.run(fake.base, qs, out=str(out))
    assert len(fake.requests) == before  # nothing left: not even a model lookup

    lines = out.read_text().splitlines(keepends=True)
    out.write_text("".join(lines[:-2]))
    quality.run(fake.base, qs, out=str(out))
    assert len(chats(fake)) == 6 + 2
    assert len({(r["question_id"], r["effort"]) for r in read_rows(out)}) == 6

    lines = out.read_text().splitlines(keepends=True)
    out.write_text("".join(lines[:-1]) + lines[-1][:len(lines[-1]) // 2])
    quality.run(fake.base, qs, out=str(out))
    assert len(chats(fake)) == 6 + 2 + 1
    assert len(read_rows(out)) == 6


def test_wrong_missing_and_cut_answers_count(fake, tmp_path):
    fake.state["answer"] = lambda text, effort: ("I do not know.", "stop", 5, 9)
    out = tmp_path / "missing.jsonl"
    quality.run(fake.base, [q(1)], out=str(out))
    rows = read_rows(out)
    assert len(rows) == 3 and all(r["picked"] is None and r["right"] is False for r in rows)
    low = cells(quality.report(rows), "| low |")
    assert (low[3], low[4]) == ("1 of 1", "0 of 1")

    fake.state["answer"] = lambda text, effort: ("Answer: A", "length", 5, 32000)
    out = tmp_path / "cut.jsonl"
    quality.run(fake.base, [q(1)], out=str(out))
    rows = read_rows(out)
    assert len(rows) == 3 and all(r["picked"] is None and r["right"] is False for r in rows)
    low = cells(quality.report(rows), "| low |")
    assert (low[3], low[4]) == ("1 of 1", "1 of 1")


def test_failure_stops_early(fake, tmp_path):
    count = itertools.count(1)
    fake.state["fail_if"] = lambda body: next(count) > 4
    out = tmp_path / "r.jsonl"
    with pytest.raises(urllib.error.HTTPError):
        quality.run(fake.base, [q(i) for i in range(40)], out=str(out), workers=2)
    assert len(chats(fake)) < 20
    assert len(out.read_text().splitlines()) == 4


def test_ctrl_c_stops_and_keeps_answers(fake, tmp_path, monkeypatch):
    real = quality.as_completed

    def interrupted(futures):  # three answers arrive, then Ctrl+C
        for n, fut in enumerate(real(futures)):
            if n == 3:
                raise KeyboardInterrupt
            yield fut

    qs = [q(i) for i in range(40)]
    out = tmp_path / "r.jsonl"
    monkeypatch.setattr(quality, "as_completed", interrupted)
    with pytest.raises(KeyboardInterrupt):
        quality.run(fake.base, qs, out=str(out), workers=2)
    assert len(chats(fake)) < 20
    assert len(read_rows(out)) == len(chats(fake))  # every request that ran was kept
    monkeypatch.undo()
    quality.run(fake.base, qs, out=str(out), workers=2)
    done = [(r["question_id"], r["effort"]) for r in read_rows(out)]
    assert len(done) == len(set(done)) == 120


def build(only_low, only_high, both_wrong=10, total=210):
    """Rows for `total` questions: the first only_low are right at low only, the next only_high at high and xhigh only."""
    rows = []
    for i in range(total):
        if i < only_low:
            flags = (True, False, False)
        elif i < only_low + only_high:
            flags = (False, True, True)
        elif i < only_low + only_high + both_wrong:
            flags = (False, False, False)
        else:
            flags = (True, True, True)
        for k, (effort, ok) in enumerate(zip(quality.EFFORTS, flags)):
            rows.append({"question_id": i, "category": "c", "effort": effort, "answer": "A",
                         "picked": "A" if ok else "B", "right": ok, "finish": "stop", "out": 20, "thinking": 10 + 10 * k})
    return rows


def test_report_paired():
    text = quality.report(build(1, 9))
    assert not text.startswith("Incomplete")
    c = cells(text, "| low→high")
    assert "main question" in c[0]
    assert c[1:3] == ["1", "9"]
    assert "+3.8 points (0.9 to 6.7)" in c[3] and c[4] == "0.021" and c[5] == "clear difference: high is better"
    assert cells(text, "| high→xhigh")[5] == "no clear difference"
    assert cells(text, "| low→xhigh")[1:3] == ["1", "9"]
    assert "The two extra pairs are not corrected for multiple comparisons." in text
    assert cells(text, "| low |")[1] == "91.0" and cells(text, "| high |")[1] == "94.8"
    assert cells(text, "| xhigh |")[1] == "94.8"
    assert (cells(text, "| high |")[5], cells(text, "| high |")[6]) == ("20", "20")

    swapped = cells(quality.report(build(9, 1)), "| low→high")
    assert swapped[1:3] == ["9", "1"]
    assert "-3.8 points (-6.7 to -0.9)" in swapped[3] and swapped[5] == "clear difference: low is better"

    equal = cells(quality.report(build(5, 5)), "| low→high")
    assert equal[5] == "no clear difference"


def test_report_incomplete():
    rows = [r for r in build(1, 9, total=20) if not (r["question_id"] == 5 and r["effort"] == "xhigh")]
    assert quality.report(rows).splitlines()[0].startswith("Incomplete: 19 of 20 questions")
    assert quality.report([]) == "No question was answered at all three efforts."


def test_main(fake, tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit) as e:
        quality.main([])
    assert e.value.code not in (0, None) and "usage" in str(e.value.code)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(quality, "load", lambda: [q(i, category=f"cat{i % 2}") for i in range(4)])
    monkeypatch.setattr(quality, "pick", lambda rows: rows)
    quality.main([fake.base.rsplit(":", 1)[1]])
    text = capsys.readouterr().out
    assert cells(text, "| low |")[1] == "100.0"
    assert len(read_rows(tmp_path / "quality-results.jsonl")) == 12


def pages(rows, total):
    return io.BytesIO(json.dumps({"rows": [{"row_idx": i, "row": r, "truncated_cells": []} for i, r in enumerate(rows)],
                                  "num_rows_total": total}).encode())


def hf_row(i):
    return {"question_id": i, "question": f"Invented {i}?", "options": ["x", "y", "z"], "answer": "A",
            "category": "cat", "src": "extra", "cot_content": ""}


def script(monkeypatch, events):
    """Patch urlopen to replay `events` (exceptions are raised, anything else returned); return the requested URLs."""
    urls = []

    def fake_urlopen(url, timeout=None):
        urls.append(url)
        event = events.pop(0)
        if isinstance(event, Exception):
            raise event
        return event

    monkeypatch.setattr(quality.urllib.request, "urlopen", fake_urlopen)
    return urls


def test_load_retries_and_renames(tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr(quality.time, "sleep", sleeps.append)
    urls = script(monkeypatch, [urllib.error.HTTPError("http://x", 429, "slow down", {}, None),
                                urllib.error.URLError("down"),
                                pages([hf_row(i) for i in range(100)], 150),
                                pages([hf_row(i) for i in range(100, 150)], 150)])
    path = str(tmp_path / "mmlu-pro.jsonl")
    rows = quality.load(path)
    assert len(rows) == 150
    assert all(set(r) == {"question_id", "question", "options", "answer", "category"} for r in rows)
    assert sleeps == [15, 15]
    assert "offset=0" in urls[0] and "offset=100" in urls[-1]
    assert not os.path.exists(path + ".part")
    script(monkeypatch, [])  # any request now would fail
    assert quality.load(path) == rows


def test_load_failure_leaves_no_file(tmp_path, monkeypatch):
    def no_sleep(seconds):
        raise AssertionError("slept")

    monkeypatch.setattr(quality.time, "sleep", no_sleep)
    script(monkeypatch, [pages([hf_row(i) for i in range(100)], 150), urllib.error.HTTPError("http://x", 500, "boom", {}, None)])
    path = str(tmp_path / "mmlu-pro.jsonl")
    with pytest.raises(urllib.error.HTTPError):
        quality.load(path)
    assert not os.path.exists(path) and not os.path.exists(path + ".part")


def test_run_one_effort(fake, tmp_path):
    qs = [q(1), q(2)]
    out = tmp_path / "r.jsonl"
    quality.run(fake.base, qs, out=str(out), efforts=("xhigh",))
    assert [b["reasoning_effort"] for b in chats(fake)] == ["xhigh"] * 2
    assert len(read_rows(out)) == 2
    before = len(fake.requests)
    quality.run(fake.base, qs, out=str(out), efforts=("xhigh",))
    assert len(fake.requests) == before


def side(right, total=210, effort="xhigh"):
    """Rows at one effort for `total` questions; the question numbers in `right` are right."""
    return [{"question_id": i, "category": "c", "effort": effort, "answer": "A", "picked": "A" if i in right else "B",
             "right": i in right, "finish": "stop", "out": 20, "thinking": 10} for i in range(total)]


def a_and_b():
    """A: right on question 0 only (B wrong there); B: right on questions 1-9 only; both right on 20 up, both wrong on 10-19."""
    a = side({0} | set(range(20, 210))) + side(set(), effort="low") + side(set(range(210)), effort="high")
    return a, side(set(range(1, 10)) | set(range(20, 210)))


def test_compare_paired():
    a, b = a_and_b()
    text = quality.compare(a, b, "xhigh", "a", "b")
    assert not text.startswith("Incomplete")
    c = cells(text, "| a→b")
    assert "main question" in c[0] and c[1:3] == ["1", "9"]
    assert "+3.8 points (0.9 to 6.7)" in c[3] and c[4] == "0.021" and c[5] == "clear difference: b is better"
    assert cells(text, "| a |")[1] == "91.0" and cells(text, "| b |")[1] == "94.8"
    assert "xhigh effort" in text.splitlines()[0]


def test_compare_both_finished():
    a, b = a_and_b()
    for r in a:
        if r["effort"] == "xhigh" and 1 <= r["question_id"] <= 9:
            r.update(finish="length", picked=None)
        if r["effort"] == "xhigh" and r["question_id"] == 10:
            r.update(picked=None)  # no readable letter, but it finished
    text = quality.compare(a, b, "xhigh", "a", "b")
    assert cells(text, "| a |")[4] == "9 of 210"
    last = text.splitlines()[-1]
    assert last.startswith("| both finished, 201 of 210 questions")
    c = cells(text, "| both finished")
    assert c[1:3] == ["1", "0"] and c[5] == "no clear difference"


def test_compare_different_questions():
    a, b = a_and_b()
    a20, b19 = side(set(), total=20), [r for r in side(set(), total=20) if r["question_id"] != 5]
    assert quality.compare(a20, b19, "xhigh", "a", "b").startswith(
        "Incomplete: 19 questions compared, 20 in a and 19 in b.\n\n| Model")
    assert quality.compare(a, b, "medium", "a", "b") == "No question was answered by both at medium effort."
    b[3]["answer"] = "B"
    with pytest.raises(ValueError, match="question 3"):
        quality.compare(a, b, "xhigh", "a", "b")


def test_main_one_effort_and_compare(fake, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    port = fake.base.rsplit(":", 1)[1]
    monkeypatch.setattr(quality, "load", lambda: [q(i, category=f"cat{i % 2}") for i in range(4)])
    monkeypatch.setattr(quality, "pick", lambda rows: rows)
    quality.main([port, "xhigh", "a.jsonl"])
    assert capsys.readouterr().out.strip() == "Saved 4 answers in a.jsonl."
    assert len(read_rows(tmp_path / "a.jsonl")) == 4 and not os.path.exists("quality-results.jsonl")
    quality.main(["compare", "xhigh", "a.jsonl", "a.jsonl"])
    assert cells(capsys.readouterr().out, "| a.jsonl |")[1] == "100.0"

    def no_load():
        raise AssertionError("load called")

    monkeypatch.setattr(quality, "load", no_load)
    before = len(fake.requests)
    (tmp_path / "notes.md").write_text("# my notes")  # a last line without a newline: saved() would cut it off
    for argv in ([port, "xhigh", "notes.md"], ["compare", "xhigh", "a.jsonl", "nope.jsonl"], ["compare", "xhigh", "a.jsonl"], ["compare"],
                 [port, "hihg", "a.jsonl"], [port, "xhigh"], [port, "xhigh", "./quality-results.jsonl"],
                 [port, "low", "a.jsonl"]):
        with pytest.raises(SystemExit) as e:
            quality.main(argv)
        assert e.value.code not in (0, None), argv
    assert len(fake.requests) == before
    assert (tmp_path / "notes.md").read_text() == "# my notes"
