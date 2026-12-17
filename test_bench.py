import copy
import json
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

import bench


def sample(**changes):
    """One non-streaming chat response, using real probe numbers."""
    d = {
        "choices": [{"finish_reason": "stop", "message": {"content": "fake answer"}}],
        "usage": {
            "prompt_tokens": 7886,
            "completion_tokens": 46,
            "prompt_tokens_details": {"cached_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 28},
        },
        "metrics": {
            "request_latency": {
                "queue_to_start_ms": 0.1,
                "start_to_first_token_ms": 1410.9,
                "ttft_ms": 1411.0,
                "first_token_to_done_ms": 161.3,
                "wall_ms": 1572.3,
                "stream_tokens_per_second": 279.0,
            },
            "speculation": {"drafted_tokens": 98, "accepted_draft_tokens": 33, "cycles": 12},
        },
    }
    d.update(changes)
    return d


@pytest.fixture
def fake():
    """Fake server on port 0. Records (method, path, body) for every request."""
    requests = []
    # thermal: what /status says; heat: state set by each chat request; fail_if: body -> True means HTTP 500
    state = {"thermal": "nominal", "heat": None, "fail_if": None, "content": "fake answer", "finish": "stop",
             "lm_stats": {}, "stream_n": 5, "stream_usage": {"completion_tokens": 5}}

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
            requests.append(("GET", self.path, None))
            if self.path == "/v1/models":
                self.reply({"data": [{"id": "fake"}]})
            elif self.path == "/status":
                self.reply({"thermal_state": state["thermal"], "memory_actual": {"peak_bytes": 22e9}})
            else:
                self.reply({}, 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])) or b"{}")
            requests.append(("POST", self.path, body))
            if self.path == "/v1/memory/release":
                self.reply({})
            elif self.path == "/v1/chat/completions":
                if state["fail_if"] and state["fail_if"](body):
                    return self.reply({}, 500)
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("content-type", "text/event-stream")
                    self.end_headers()
                    events = [{"choices": [{"delta": {"content": "x"}}]} for _ in range(state["stream_n"])]
                    if state["stream_usage"]:
                        events.append({"choices": [], "usage": state["stream_usage"]})
                    for e in events:
                        self.wfile.write(b"data: " + json.dumps(e).encode() + b"\n\n")
                    return self.wfile.write(b"data: [DONE]\n\n")
                state["thermal"] = state["heat"] or state["thermal"]
                reply = sample()
                reply["choices"][0]["message"]["content"] = state["content"]
                reply["choices"][0]["finish_reason"] = state["finish"]
                self.reply({**reply, "timings": {"predicted_per_second": 300.0}})
            elif self.path == "/api/v0/chat/completions":
                stats = {"tokens_per_second": 71.6, "time_to_first_token": 0.123, "generation_time": 1.0}
                self.reply({"usage": {"completion_tokens": 46}, "choices": [{"finish_reason": "stop"}],
                            "stats": {**stats, **state["lm_stats"]},
                            "runtime": {"name": "mlx", "version": "1.16.0"}})
            else:
                self.reply({}, 404)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield SimpleNamespace(base=f"http://127.0.0.1:{server.server_port}", requests=requests, state=state)
    server.shutdown()
    server.server_close()


def test_to_row():
    row = bench.to_row("t", "c", sample(), "nominal")
    assert round(row["read_tps"]) == 5589
    assert round(row["per_cycle"], 2) == 3.83
    assert round(row["accepted"], 3) == 0.337
    assert round(row["answer_ms"]) == 1511
    assert row["cached"] == 0


def test_to_row_zero_draft():
    d = sample()
    d["metrics"]["speculation"] = {"drafted_tokens": 0, "accepted_draft_tokens": 0, "cycles": 0}
    row = bench.to_row("t", "c", d, "nominal")
    assert row["accepted"] is None and row["per_cycle"] is None
    d = copy.deepcopy(d)
    del d["metrics"]["speculation"]
    del d["metrics"]["request_latency"]["stream_tokens_per_second"]
    row = bench.to_row("t", "c", d, "nominal")
    assert row["per_cycle"] is None and row["accepted"] is None
    assert row["tps"] is None and row["answer_ms"] is None


def test_worse():
    assert bench.worse("nominal", "fair") == "fair"
    assert bench.worse("serious", "fair") == "serious"


def test_spread():
    assert bench.spread([3, 1, 2]) == "2 (1–3)"
    assert bench.spread([None]) == "–"
    assert bench.spread([5, 5, 5]) == "5"
    assert bench.spread([1500, 2500, 2000], 1, 0.001) == "2.0 (1.5–2.5)"


def test_filler_is_unique_and_sized():
    assert bench.filler(1000, "a").splitlines()[0] != bench.filler(1000, "b").splitlines()[0]
    assert len(bench.filler(1000, "x").splitlines()) == 65


def test_table_flags_cut_answers():
    rows = [bench.to_row("t", "c", sample(), "nominal") for _ in range(3)]
    rows[1]["finish"] = "length"
    cols = [("Out", "out", 0, 1)]
    flagged = bench.table(rows, "Case", cols, flag_cut=True)
    assert "Cut off" in flagged and "1 of 3" in flagged
    assert "Cut off" not in bench.table(rows, "Case", cols)


def test_wait_cool_returns_last_state(monkeypatch):
    monkeypatch.setattr(bench, "get", lambda base, path: {"thermal_state": "fair"})
    assert bench.wait_cool("x", limit=0) == "fair"
    states = iter(["fair", "nominal"])
    monkeypatch.setattr(bench, "get", lambda base, path: {"thermal_state": next(states)})
    assert bench.wait_cool("x", pause=0) == "nominal"


def test_quick_unchanged(fake, capsys):
    bench.quick(fake.base, "low")
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "model=fake effort=low"
    assert [l.split()[0] for l in lines[1:]] == ["code", "explain", "refactor"]
    bodies = [b for method, path, b in fake.requests if method == "POST"]
    assert bodies[0] == {"model": "fake", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}
    assert bodies[1] == {
        "model": "fake", "reasoning_effort": "low", "max_tokens": 1024,
        "messages": [{"role": "user", "content":
                      "Write a Python function that returns the first n primes, with a short docstring."}],
    }


def chats(fake):
    """Chat request bodies after the warm-up."""
    return [b for method, path, b in fake.requests if path == "/v1/chat/completions"][1:]


def first_line(body):
    return body["messages"][0]["content"].split("\n")[0]


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_suite_runs_all(fake, tmp_path, capsys):
    out = tmp_path / "r.jsonl"
    bench.suite(fake.base, list(bench.TESTS), runs=1, out=str(out))
    text = capsys.readouterr().out
    assert len([l for l in text.splitlines() if l.startswith("###")]) == 5
    assert "Mac state during runs:" in text and "Peak memory:" in text
    tests = [r["test"] for r in read_rows(out)]
    assert list(bench.TESTS) == ["effort", "length", "task", "parallel", "start"]
    assert list(dict.fromkeys(tests)) == list(bench.TESTS)
    assert {t: tests.count(t) for t in bench.TESTS} == {"effort": 6, "length": 4, "task": 5, "parallel": 7, "start": 5}


def test_prompts_never_repeat(fake, tmp_path):
    bench.suite(fake.base, ["effort", "length", "task", "parallel"], runs=2, out=str(tmp_path / "r.jsonl"))
    lines = [first_line(b) for b in chats(fake)]
    assert len(lines) == 2 * (6 + 4 + 5 + 7)
    assert len(set(lines)) == len(lines)


def test_followup_shares_text(fake, tmp_path):
    bench.suite(fake.base, ["start"], runs=2, out=str(tmp_path / "r.jsonl"))
    bodies = chats(fake)
    assert len(bodies) == 10
    firsts = []
    for rnd in (0, 5):
        new, same_chat, new_chat = bodies[rnd + 2:rnd + 5]
        text = new["messages"][0]["content"]
        assert same_chat["messages"][0]["content"][:1000] == text[:1000] == new_chat["messages"][0]["content"][:1000]
        assert [m["role"] for m in same_chat["messages"]] == ["user", "assistant", "user"]
        assert same_chat["messages"][0]["content"] == text
        assert same_chat["messages"][1]["content"] == "fake answer"
        assert len(new_chat["messages"]) == 1 and new_chat["messages"][0]["content"][-100:] != text[-100:]
        assert new["max_tokens"] == 400
        firsts.append(text.split("\n")[0])
    assert firsts[0] != firsts[1]
    assert [p for m, p, b in fake.requests if p == "/v1/memory/release"] == ["/v1/memory/release"] * 2


def test_cut_off_followup_sends_empty_answer(fake, tmp_path):
    fake.state["content"] = None
    bench.suite(fake.base, ["start"], runs=1, out=str(tmp_path / "r.jsonl"))
    assert chats(fake)[3]["messages"][1] == {"role": "assistant", "content": ""}


def test_heat_after_request_is_recorded(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "wait_cool", lambda *a, **k: "nominal")
    fake.state["heat"] = "fair"
    out = tmp_path / "r.jsonl"
    bench.suite(fake.base, ["task"], runs=1, out=str(out))
    assert {r["thermal"] for r in read_rows(out)} == {"fair"}


def test_parallel_total_counted_once(fake, tmp_path):
    out = tmp_path / "r.jsonl"
    bench.suite(fake.base, ["parallel"], runs=1, out=str(out))
    rows = read_rows(out)
    assert len(rows) == 7
    assert len([r for r in rows if r["total_tps"] is not None]) == 3


def test_partial_results_survive(fake, tmp_path):
    seen = []

    def fail(body):
        if "Summarise what happened to the crates" in body["messages"][0]["content"]:
            seen.append(1)
            return len(seen) >= 3

    fake.state["fail_if"] = fail
    out = tmp_path / "r.jsonl"
    with pytest.raises(urllib.error.HTTPError):
        bench.suite(fake.base, ["length"], runs=1, out=str(out))
    assert len(out.read_text().splitlines()) == 2


def test_cooling_is_capped(fake, tmp_path, monkeypatch, capsys):
    def no_sleep(seconds):
        raise AssertionError("slept")

    monkeypatch.setattr(bench.time, "sleep", no_sleep)
    fake.state["thermal"] = "fair"
    out = tmp_path / "r.jsonl"
    bench.suite(fake.base, ["task"], runs=1, out=str(out), cool_budget=0)
    assert {r["thermal"] for r in read_rows(out)} == {"fair"}
    assert "Not cool:" in capsys.readouterr().out


def test_unknown_test_name():
    with pytest.raises(SystemExit) as e:
        bench.main(["PORT", "suite", "nope"])
    assert "nope" in str(e.value) and "parallel" in str(e.value)


def test_task_has_room_and_flags_cut_answers(fake, tmp_path, capsys):
    bench.suite(fake.base, ["task"], runs=1, out=str(tmp_path / "r.jsonl"))
    bodies = chats(fake)
    assert len(bodies) == 5 and {b["max_tokens"] for b in bodies} == {8192}
    assert "Cut off" not in capsys.readouterr().out
    fake.state["finish"] = "length"
    bench.suite(fake.base, ["task"], runs=1, out=str(tmp_path / "r.jsonl"))
    assert "Cut off" in capsys.readouterr().out


def test_lmstudio(fake, capsys):
    bench.quick(fake.base, "low")
    quick_bodies = [b for method, path, b in fake.requests if method == "POST"]
    fake.requests.clear()
    capsys.readouterr()
    bench.lmstudio(fake.base, "m", "low")
    lines = capsys.readouterr().out.splitlines()
    assert "model=m effort=low engine=mlx 1.16.0 draft=no" in lines[0]
    assert [l.split()[0] for l in lines[1:]] == ["code", "explain", "refactor"]
    assert all("71.6 tok/s" in l and "123ms" in l and "draft=YES" not in l for l in lines[1:])
    posts = [(path, b) for method, path, b in fake.requests]
    assert len(posts) == 4 and not any(p.startswith("/v1/") for p, b in posts)
    assert [b for p, b in posts] == [{**b, "model": "m"} for b in quick_bodies]


def test_lmstudio_reports_a_draft(fake, capsys):
    fake.state["lm_stats"] = {"accepted_draft_tokens_count": 5}
    bench.lmstudio(fake.base, "m", "low")
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 4 and all("draft=YES" in l for l in lines)


def test_lmstudio_needs_model(fake):
    with pytest.raises(SystemExit):
        bench.main([fake.base.rsplit(":", 1)[1], "lmstudio"])
    assert fake.requests == []


def sse(*objs):
    return [b"data: " + json.dumps(o).encode() for o in objs]


def test_sse_times():
    ticks = iter(range(100))
    lines = [b": keep-alive"] + sse(
        {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
        {"choices": [{"delta": {"content": ""}}], "prompt_progress": {"processed": 1}},
        {"choices": [{"delta": {"reasoning_content": "a"}}]},
        {"choices": [{"delta": {"reasoning_content": "b"}}]},
        {"choices": [{"delta": {"content": "c"}}]},
        {"choices": [{"delta": {"content": "d"}}]},
        {"choices": [], "usage": {"completion_tokens": 9}}) + [b"data: [DONE]"]
    assert bench.sse_times(lines, lambda: next(ticks)) == (0, 3, 4, {"completion_tokens": 9}, None)


def test_sse_times_no_text():
    t_first, _, n, usage, _ = bench.sse_times(sse({"choices": [], "usage": {"completion_tokens": 1}}), lambda: 0)
    assert t_first is None and n == 0 and usage == {"completion_tokens": 1}


def test_sse_times_error():
    lines = sse({"choices": [{"delta": {"content": "a"}}]}, {"error": {"message": "boom"}})
    with pytest.raises(RuntimeError, match="boom"):
        bench.sse_times(lines, lambda: 0)


def test_stream_mode(fake, capsys):
    bench.stream(fake.base, "low")
    lines = capsys.readouterr().out.splitlines()
    assert "client-timed" in lines[0] and "temperature=1.0 top_p=0.95 top_k=20" in lines[0]
    assert [l.split()[0] for l in lines[1:]] == ["code", "explain", "refactor"]
    assert all("out=    5" in l and "decode=" in l and "decode=   n/a" not in l and "(chunks)" not in l
               for l in lines[1:])
    body = chats(fake)[0]
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
    assert (body["temperature"], body["top_p"], body["top_k"], body["max_tokens"]) == (1.0, 0.95, 20, 1024)
    assert all("think=n/a  server=n/a" in l for l in lines[1:])
    fake.state["stream_usage"] = {"completion_tokens": 5, "completion_tokens_details": {"reasoning_tokens": 2},
                                  "generation_tokens_per_second": 50.0}
    bench.stream(fake.base, "low")
    assert all("think=2  server=50.0" in l for l in capsys.readouterr().out.splitlines()[1:])


def test_stream_mode_no_usage(fake, capsys):
    fake.state["stream_usage"] = None
    bench.stream(fake.base, "low")
    assert all(l.endswith(" (chunks)") for l in capsys.readouterr().out.splitlines()[1:])


def test_stream_single_token(fake, capsys):
    fake.state.update(stream_n=1, stream_usage={"completion_tokens": 1})
    bench.stream(fake.base, "low")
    assert all("decode=   n/a" in l for l in capsys.readouterr().out.splitlines()[1:])
