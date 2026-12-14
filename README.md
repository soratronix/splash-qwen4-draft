# Qwen4-35B-A3B on Splash with a DFlash2 draft model

How to run Qwen4-35B-A3B locally on an Apple silicon Mac with
[Splash](https://github.com/incoai/splash) and a DFlash2 draft model (speculative decoding),
plus what I measured and what went wrong on the way.

**Result:** 206–366 tok/s on an M5 Max, 54–90% faster than Qwen3.8-Flash-Next on the same Mac,
using about 22–24 GB of memory.

Tested December 2026: Splash 1.8.1, macOS 26, Apple M5 Max (40-core GPU, 128 GB).

## What you need

| Piece | What I used | Size |
|---|---|---|
| Engine | Splash 1.8.1 (**1.7.6 is the minimum** for Qwen4) | |
| Main model | [`lmstudio-community/Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/lmstudio-community/Qwen4-35B-A3B-MLX-4bit) | ~30 GB |
| Draft model | [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) | 0.79 GB |

If you already downloaded the main model in LM Studio, Splash can read that folder directly. No second copy is needed.

## Steps

### 1. Install or upgrade Splash

```bash
brew install incoai/tap/splash     # or: brew upgrade splash
splash --version                   # must be 1.7.6 or later
```

### 2. Download the models

```bash
mkdir -p models && cd models
hf download lmstudio-community/Qwen4-35B-A3B-MLX-4bit --local-dir ./Qwen4-35B-A3B-MLX-4bit
hf download incoai/Qwen4-35B-A3B-DFlash2 --local-dir ./Qwen4-35B-A3B-DFlash2
```

Skip the first download if LM Studio already has the model. Its folder is
`~/.lmstudio/models/lmstudio-community/Qwen4-35B-A3B-MLX-4bit`.

### 3. Check that Splash accepts the model (optional, takes a second)

```bash
"$(brew --prefix splash)/libexec/engine/splash" model-check mlx-affine none \
  ./Qwen4-35B-A3B-MLX-4bit/config.json
```

This reads only the config and loads nothing. An old Splash answers
`no supported model has this architecture (text model type qwen4_moe_text)`.
It is an internal command, so it may change between versions.

### 4. Start the server

```bash
splash serve \
  --model local/Qwen4-35B-A3B \
  --model-dir ./Qwen4-35B-A3B-MLX-4bit \
  --draft-model ./Qwen4-35B-A3B-DFlash2 \
  --language-only \
  --max-cache-disk 0 \
  --default-reasoning-effort low \
  --offline \
  --port 8000
```

| Flag | Why |
|---|---|
| `--model` | With `--model-dir`, this is just the name the API reports |
| `--draft-model` | The draft. With `--model-dir` it must be a local folder |
| `--language-only` | Text only, skips the vision part |
| `--max-cache-disk 0` | Writes no prompt cache to the SSD. Good for privacy, slower when resuming long chats |
| `--default-reasoning-effort low` | Faster replies for clients that don't set an effort |
| `--offline` | Never contacts Hugging Face, so both models must already be on disk |

Splash listens on `127.0.0.1` by default, so only your own Mac can reach it.

### 5. Check it works

```bash
curl -s localhost:8000/v1/models     # should list local/Qwen4-35B-A3B
curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"local/Qwen4-35B-A3B","messages":[{"role":"user","content":"Say hello."}]}'
```

Any OpenAI-compatible client works with base URL `http://localhost:8000/v1`.

### 6. Measure it

```bash
python3 bench.py 8000                      # quick check: 3 short prompts, low effort
python3 bench.py 8000 high                 # same, high effort
python3 bench.py 8000 suite                # all five tests below, about 12 minutes on an M5 Max
python3 bench.py 8000 suite length start   # only the tests you name
```

Before running `suite`, start the server with `--idle-release off` added, so the model isn't unloaded while the
script waits for the Mac to cool down. Close other apps, and don't use the server for anything else meanwhile.
The `start` test unloads the model on purpose.

## Speed compared with Qwen3.8-Flash-Next

Generation speed in tok/s as reported by the server. Low effort, median of 3 runs, range in brackets.
Both models ran on Splash 1.8.1 on the same day, each with its own DFlash2 draft.

| Prompt | Qwen4-35B-A3B (MLX 4-bit) | Qwen3.8-Flash-Next (GGUF Q2_0) | Difference |
|---|---|---|---|
| Write code | **366** (362–383) | 193 (166–204) | +90% |
| Explain in prose | **206** (196–215) | 118 (96–131) | +75% |
| Refactor code | **232** (226–265) | 151 (151–161) | +54% |

How often the draft guesses right explains most of the spread between prompts:

| Prompt | Qwen4: tokens per decode cycle |
|---|---|
| Write code | 4.6–5.1 |
| Refactor code | 2.8–3.1 |
| Explain in prose | 2.4–2.6 |

Time to first token was 12–67 ms on these short prompts.

**Limits of these numbers**

- The Mac was cool during the Qwen4 runs and warm during the Flash-Next runs, so the real gap may be a little smaller.
- I did not measure Qwen4 *without* a draft, so I can't say how much of the speed comes from the draft alone.
- Three short prompts, one machine. This measures speed, not answer quality.

## Qwen4 in depth

Five tests of Qwen4 only, 3 runs each, on a freshly started server. Values are the median, with the range in brackets.
Raw numbers: [`results-2026-12-14.jsonl`](results-2026-12-14.jsonl). `tok/s` is generation speed, thinking included.
"First token" is the first thing the model writes, which is usually the start of its thinking, not of the answer.

### 1. Type of task (low effort)

| Task | tok/s | Tokens per cycle | Draft accepted (%) | Output tokens | Thinking tokens |
|---|---|---|---|---|---|
| code | 334 (268–378) | 4.5 (3.5–5.0) | 43 (41–47) | 1230 (830–1252) | 571 (117–644) |
| prose | 194 (188–198) | 2.3 (2.2–2.4) | 25 (17–26) | 494 (480–496) | 101 (95–102) |
| summary | 253 (224–317) | 3.4 (3.0–4.0) | 35 (31–36) | 161 (149–166) | 9 (9–23) |
| JSON | 370 (286–372) | 5.0 (4.0–5.2) | 47 (41–53) | 700 (301–767) | 158 (103–204) |
| translation | 241 (232–258) | 3.1 (3.1–3.4) | 35 (33–37) | 1059 (785–1987) | 802 (528–1735) |

The more predictable the text, the more the draft helps. JSON and code ran 1.7 to 1.9 times as fast as a story.
Even at low effort, translation made the model think the most before answering.

### 2. Prompt length (low effort)

| Prompt | Prompt tokens | Time to first token (s) | Prompt read tok/s | tok/s |
|---|---|---|---|---|
| 1K | 1030 (1030–1032) | 0.2 | 4862 (4519–5026) | 274 (250–284) |
| 8K | 8207 (8207–8209) | 2.2 (1.5–2.3) | 3755 (3570–5451) | 249 (240–262) |
| 32K | 33949 (33948–33950) | 8.6 (7.4–8.8) | 3950 (3878–4564) | 268 (265–305) |
| 128K | 138922 (138919–138924) | 38.3 (37.7–38.4) | 3630 (3615–3689) | 226 (208–249) |

Long prompts cost waiting time, not writing speed. Reading is the slow part: about 2 s at 8K tokens, 9 s at 32K and
38 s at 139K. Once the model starts writing, it still runs at over 200 tok/s.

### 3. Thinking effort

| Prompt, effort | Thinking tokens | Wait for answer (s) | Total time (s) | tok/s |
|---|---|---|---|---|
| puzzle, low | 1891 (882–2229) | 7.6 (2.9–8.6) | 10.3 (5.0–11.2) | 262 (252–311) |
| puzzle, high | 2736 (1831–3778) | 8.8 (6.9–13.9) | 11.6 (9.6–16.5) | 274 (270–312) |
| puzzle, xhigh | 1979 (1079–4086) | 6.7 (3.8–15.8) | 9.2 (6.3–19.8) | 288 (260–298) |
| compare, low | 417 (386–441) | 1.5 (1.3–1.5) | 4.4 (3.5–5.0) | 303 (292–317) |
| compare, high | 719 (664–979) | 2.7 (2.4–3.4) | 7.5 (5.4–7.7) | 290 (270–296) |
| compare, xhigh | 973 (942–989) | 3.4 (3.0–3.6) | 6.9 (5.7–9.0) | 293 (265–335) |

On the comparison question, `high` took about 1 s longer than `low` to start the visible answer, and `xhigh` about 2 s longer
(estimated from the thinking tokens and the speed).
On the logic puzzle the runs varied so much that three runs can't rank the effort levels.

### 4. Several requests at once (low effort)

| Chats at once | tok/s per chat | Total tok/s |
|---|---|---|
| 1 | 205 (192–216) | 201 (188–212) |
| 2 | 146 (140–153) | 281 (277–285) |
| 4 | 113 (105–139) | 412 (405–416) |

With 4 chats at once, each one runs at a bit more than half speed, but the Mac produces twice as much text in total.

### 5. Start-up and follow-up questions (low effort)

| Step | Time to first token (ms) | Prompt tokens | From cache |
|---|---|---|---|
| ready | 37 (33–37) | 60 (56–62) | 0 |
| after unload | 1864 (1861–1894) | 59 (57–61) | 0 |
| new 8K text | 1671 (1502–1783) | 8200 (8196–8200) | 0 |
| same chat, next question | 42 (36–44) | 8249 (8235–8250) | 8192 |
| new chat, same text | 789 (787–946) | 8202 (8198–8202) | 4096 |

- **After unload:** Splash unloads the model after 10 idle minutes by default. The next reply starts about 1.8 s later.
  `--idle-release off` avoids that, but keeps the memory in use.
- **Same chat:** the next question reuses nearly all of the text, so the reply starts almost at once.
- **New chat with the same text:** only half was reused here. In a separate try with a 33K-token text, nearly all of it was.
  For questions about one long document, staying in the same chat is the safe choice.

### Limits of these tests

- One Mac, 3 runs, made-up prompts. The long prompts are repetitive lists, which may be easier than real documents.
- The model ran at its default temperature (1.0), so answers differ from run to run and so do the numbers.
- 77 of the 81 requests ran while the Mac was cool. The 4 on a slightly warm Mac: two at 128K, one `puzzle, low`, one `new 8K text`.
- "After unload" is not a cold boot. macOS may still have had the model files in its cache.
- The task test was run again separately with a higher length limit, because some translations were first cut off while still thinking.
- Splash has no option to turn the draft off, so there is no "without draft" comparison.

## Is more thinking worth it?

I asked Qwen4 the same 210 questions at `low`, `high` and `xhigh` effort: 15 from each of the 14 subjects in
[MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro), a public multiple-choice test with up to 10 options per question.

**Result:** no clear gain from `high` on questions like these. `low` is a fair default for quick questions;
use `high` when a mistake would be costly. The data can't rule out a gain of up to about 5 points.

| Effort | Right (%) | 95 % range | No answer (incl. cut off) | Cut off | Thinking tokens median | Thinking tokens average |
|---|---|---|---|---|---|---|
| low | 80.5 | 74.6 to 85.3 | 2 of 210 | 2 of 210 | 98 | 1085 |
| high | 81.9 | 76.1 to 86.5 | 5 of 210 | 5 of 210 | 193 | 2003 |
| xhigh | 81.9 | 76.1 to 86.5 | 3 of 210 | 3 of 210 | 234 | 2216 |

| Pair | Only the first right | Only the second right | Gap (second minus first) | p | Result |
|---|---|---|---|---|---|
| low→high (main question) | 5 | 8 | +1.4 points (-1.9 to 4.8) | 0.581 | no clear difference |
| high→xhigh | 7 | 7 | +0.0 points (-3.5 to 3.5) | 1.000 | no clear difference |
| low→xhigh | 6 | 9 | +1.4 points (-2.2 to 5.0) | 0.607 | no clear difference |

The two extra pairs are not corrected for multiple comparisons.

How to read this:

- **The rule was fixed before the run:** `low` against `high` was the main question, and only p < 0.05 counts as a clear difference.
  The recommendation for each possible outcome was also written beforehand.
- **160 of 210 questions were right at all three levels, and 29 were wrong at all three.** The levels only disagreed
  on the remaining 21, and some of that is chance.
- **Estimated wait before the answer**, from the thinking tokens and about 290 tok/s for a single chat:

  | Effort | Typical question (median) | Average | Slowest 10 % |
  |---|---|---|---|
  | low | 0.3 s | 4 s | over 4 s |
  | high | 0.7 s | 7 s | over 17 s |
  | xhigh | 0.8 s | 8 s | over 19 s |

- **Sometimes the model doesn't stop thinking.** 10 of 630 answers hit the 32,000-token limit, all on the same 6 questions.
  They count as wrong. It happened at every level, `low` included.

Limits:

- "No clear difference" does not mean "equal". 210 questions can miss a small gap.
- Each question was asked once per level, at the default temperature (1.0). Another run would give slightly different numbers.
- This is a sample, not an official MMLU-Pro score. The model may also have seen these questions in training.
- It tests knowledge and reasoning, not work with documents, writing or code. More thinking may matter more there.

Repeat it with `python3 quality.py 8000`. It took 43 minutes here and resumes if you stop it. The first run also downloads the questions
(about 9 MB, a few minutes). Add `--idle-release off` to the server command, and don't use `--reasoning-effort`, which would override the effort being tested.
Raw results, with question numbers but no question text: [`quality-results-2026-12-14.jsonl`](quality-results-2026-12-14.jsonl).

## Findings

1. **The Splash version matters most.** 1.7.3 refuses Qwen4. Support arrived in 1.7.6, and Inco's own draft came with 1.8.0.
2. **Upgrading Splash did not speed up the older model.** Flash-Next ran at about the same speed on 1.7.3 and 1.8.1, so the gain comes from the model and its draft.
3. **A draft belongs to one model family.** You can't reuse the Qwen3.8 drafts for Qwen4.
4. **There is no GGUF draft, and you don't need one.** The draft is `config.json` plus `model.safetensors`. Splash reads that as it is.
5. **This MLX copy has no built-in MTP head.** The config mentions one, but the file has no `mtp` weights, so the separate DFlash2 draft is the way to get speculative decoding here.
6. **It needs less memory than its file size.** The folder is ~30 GB but the server uses about 22–24 GB. An 11.5 GB lookup table (PLE n-gram) stays on the SSD, with a 0.2 GB cache in memory. The draft adds only about 0.4 GB.
   Long prompts need more: the peak was 32.5 GB during the tests above, which include a 139K-token prompt.
7. **Context is 1M tokens by default** on this 128 GB machine.
8. **Reasoning effort:** the server lists `low`, `high` and `xhigh`. It also accepts `medium` without an error, but doesn't list it.

A small sanity check with made-up documents: 5 of 5 questions right at low effort. That included finding
one fact in a 16K-token text, and saying "not in the document" when the answer wasn't there.

## Troubleshooting

**`no supported model has this architecture (text model type qwen4_moe_text)`**
Splash is too old. Upgrade to 1.7.6 or later.

**LM Studio: `Failed to load model` / `Model type qwen4_moe not supported`**
This is LM Studio, not Splash. Its selected MLX engine was 1.14.0, which has no Qwen4 code. Engine 1.16.0 includes it.
List engines with `lms runtime ls`, then pick the newer one with `lms runtime select <name>@1.16.0`.
I found the Qwen4 code in 1.16.0 but did not test loading the model with it.

**A chat app shows an HTML page saying `Internal Server Error`**
If the app lists the same model from two servers, check which one you picked. In my case the LM Studio entry
(`qwen/qwen4-35b-a3b`) failed with the error above, while the Splash entry (`local/Qwen4-35B-A3B`) worked.

**Replies are slow to start**
Check the reasoning effort. `low` is a fair default for quick questions; use `high` when a mistake would be costly
(see "Is more thinking worth it?").
If only the first reply after a break is slow, Splash had unloaded the model (see test 5). If the prompt is long, reading it takes time (see test 2).

**Speed drops after a while**
Look at `thermal_state` in `curl -s localhost:8000/status`. `nominal` means the Mac is cool.

## Sources

- [Splash](https://github.com/incoai/splash) and its [release notes](https://github.com/incoai/splash/releases)
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) by TIGER-Lab, MIT license
- [Inco's DFlash2 draft](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2), fine-tuned from [RadixArk's draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

This is a personal write-up, not affiliated with Inco AI, Qwen or LM Studio. No model files are stored here.

## License

[MIT](LICENSE) for this guide, `bench.py` and `quality.py`. The models and Splash have their own licenses.
