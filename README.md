# Qwen4-35B-A3B on Splash with a DFlash2 draft model

How to run Qwen4-35B-A3B locally on an Apple silicon Mac with
[Splash](https://github.com/incoai/splash) and a DFlash2 draft model (speculative decoding),
plus what I measured and what went wrong on the way.

**Result:** 220–363 tok/s on an M5 Max with the draft, against about 75 tok/s without one in LM Studio.
That is 1.5 to 1.7 times as fast as Qwen3.8-Flash-Next with its own draft. It uses about 22–24 GB of memory.

Tested December 2026: Splash 1.8.1, LM Studio 0.4.26 (only for the runs without a draft), macOS 26, Apple M5 Max (40-core GPU, 128 GB).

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
python3 bench.py 1234 lmstudio MODEL       # the quick check in LM Studio, to compare without a draft
python3 bench.py 8000 stream               # the same 3 prompts timed from the stream, for any OpenAI-compatible server
```

Before running `suite`, start the server with `--idle-release off` added, so the model isn't unloaded while the
script waits for the Mac to cool down. Close other apps, and don't use the server for anything else meanwhile.
The `start` test unloads the model on purpose.

## Speed with and without the draft

Generation speed in tok/s as reported by each app. Low effort, median of 5 runs, range in brackets.

| Prompt | Qwen4, with draft (Splash) | Qwen4, no draft (LM Studio) | Flash-Next, with draft (Splash) | Flash-Next, no draft (LM Studio) |
|---|---|---|---|---|
| Write code | **363** (335–414) | 76 (74–76) | 216 (203–237) | 58 (56–59) |
| Explain in prose | **220** (207–232) | 75 (74–76) | 126 (119–129) | 54 (53–56) |
| Refactor code | **243** (225–255) | 74 (72–75) | 158 (156–166) | 53 (53–53) |

How many times as fast, from the medians:

| Prompt | Qwen4: draft vs no draft | Flash-Next: draft vs no draft | Qwen4 vs Flash-Next, both with draft | Qwen4 vs Flash-Next, both without |
|---|---|---|---|---|
| Write code | 4.8× | 3.7× | 1.7× | 1.3× |
| Explain in prose | 2.9× | 2.3× | 1.7× | 1.4× |
| Refactor code | 3.3× | 3.0× | 1.5× | 1.4× |

- **Without a draft, the kind of text hardly matters.** With one, it matters a lot, because predictable text is easier to guess.
- **How it was run:** each model used the same files in both apps: Qwen4 as MLX 4-bit, Flash-Next as the GGUF build `GSQ-RCO-Q2_0`.
  The four setups ran in a rotating order, with one chat model in memory at a time. In every comparison above, the slowest run of the faster setup beat the fastest run of the slower one.
- **Part of the gap comes from the app, not the draft.** Splash can't run without a draft, so the runs without one used LM Studio
  (MLX engine 1.16.0 for Qwen4, llama.cpp 2.86.0 for Flash-Next). A draft alone can't give more than the tokens per cycle below.
  For Qwen4 the gap is slightly larger than that, so at least a small part of it comes from Splash itself.
- **Why there is no "LM Studio with the draft" for Qwen4:** its MLX engine 1.16.0 rejects this draft
  ("DFlash2 causal draft blocks are not currently supported"). LM Studio also ships a copy of Splash that should support it, but I couldn't select it with `lms`. I didn't try a draft for Flash-Next there.

| Prompt | Qwen4: tokens per decode cycle | Flash-Next: tokens per decode cycle |
|---|---|---|
| Write code | 4.7 (4.1–5.4) | 4.7 (4.3–5.1) |
| Refactor code | 3.0 (2.9–3.2) | 3.9 (3.7–4.1) |
| Explain in prose | 2.6 (2.5–2.8) | 2.8 (2.7–2.9) |

Time to first token on these short prompts, as reported by each app: Splash 27–73 ms for Qwen4 and 34–145 ms for Flash-Next,
LM Studio 77–136 ms for Qwen4 and 183–334 ms for Flash-Next.

**Limits of these numbers**

- One Mac and one short prompt per kind of text. This measures speed. For answer quality, see "Flash-Next or Qwen4: which answers better?".
- Comparing Qwen4 with Flash-Next compares two whole setups, including different compression (4-bit against about 2-bit), not just two models.
- Every run started on a cool Mac. Three of the 20 ended slightly warm: Flash-Next without a draft twice, Qwen4 with its draft once.
- Each app used its own default sampling settings, so the texts differ. I couldn't confirm that LM Studio applies `low` effort to Flash-Next.
- These numbers replace an earlier table with 3 runs, where one model ran on a cool Mac and the other on a warm one.

Raw output: [`speed-results-2026-12-14.txt`](speed-results-2026-12-14.txt).

## Qwen4's built-in MTP head instead of the draft?

Qwen4 ships with its own MTP head (multi-token prediction), another way to guess several tokens at once. Splash ignores it and always
uses its DFlash2 draft. [oMLX](https://github.com/jundot/omlx), another MLX server for Macs, can use the MTP head, and it can also run the
same DFlash2 draft. So I compared four setups on the same model file, with no LM Studio involved.

**Result:** Splash with its DFlash2 draft stays clearly faster. MTP makes oMLX 1.1–1.5 times as fast, but not as fast as Splash.

Decode speed in tok/s, low effort, median of 5 runs in rotating order, range in brackets:

| Model file | Prompt | oMLX, plain | oMLX + MTP | oMLX + DFlash2 | **Splash + DFlash2** |
|---|---|---|---|---|---|
| [All 4-bit, with MTP head](https://huggingface.co/Waffuru/Qwen4-35B-A3B-mlx-affine-4bit-bf16) | Code | 165 (164–166) | 227 (220–232) | 248 (180–264) | **377** (354–396) |
| | Explanation | 162 (162–164) | 185 (180–190) | 176 (164–192) | **214** (208–227) |
| | Refactor | 161 (157–163) | 184 (174–193) | 180 (163–188) | **244** (237–256) |
| [oQ4e, some parts at 8-bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) | Code | 129 (129–131) | 194 (167–203) | 224 (211–254) | **338** (316–344) |
| | Explanation | 126 (115–129) | 155 (150–164) | 145 (143–148) | **188** (180–195) |
| | Refactor | 123 (109–125) | 154 (147–163) | 165 (138–168) | **219** (214–233) |

- **The rule was fixed before the run:** MTP would be recommended only if, on at least 2 of the 3 prompts, both its median and its
  slowest run beat Splash's median. It beat it on none.
- **Most of the gap is the app, not the method.** With the very same DFlash2 draft, Splash is 1.2–1.5 times as fast as oMLX.
- **The all-4-bit file is faster in both apps,** because a token reads less data. The oQ4e file keeps attention and other always-used parts
  at 8-bit. On Splash, the all-4-bit file is about as fast as the LM Studio copy used in the rest of this guide.
- **MTP doesn't change answer quality.** On the same 210 MMLU-Pro questions at `xhigh` (oQ4e file, oMLX, one question at a time so MTP
  really runs): 83.8 % right with MTP, 84.8 % without, p = 0.774, no clear difference. MTP had 1 answer cut off at 32,000 tokens, plain 2.
- **How it was run:** each setup started fresh on its own, on a cool Mac (macOS thermal state "nominal" before every run; 4 of 40 runs
  ended slightly warm). Every request sent the same sampling settings (temperature 1.0, top_p 0.95, top_k 20). Speed was timed by the
  script from the stream, the same way for every app; it matched each app's own figure within 0.4 %. Both apps kept the n-gram table in RAM.

Limits:

- One Mac, three short prompts. Refactor answers often hit the 1,024-token limit in every setup; those runs count as they are.
- oMLX 0.8.6rc2 with its default MTP and DFlash settings (block size and verify mode chosen by oMLX). Other settings may change its numbers.
- The 84.8 % here and the 81.9 % in "Is more thinking worth it?" aren't comparable: different app and file, and oMLX counted fewer
  thinking tokens (its count is an estimate).

Repeat it:

```bash
python3 -m venv ~/.omlx/venv                       # or: brew install jundot/omlx/omlx
~/.omlx/venv/bin/pip install omlx-0.8.6rc2-cp313-cp313-macosx_15_0_universal2.whl xgrammar   # wheel from oMLX's GitHub release
```

Put one model folder in a directory of its own, and set the method in `~/.omlx/model_settings.json` before starting oMLX
(oMLX turns MTP on by itself for a model with an MTP head unless the file says otherwise):

```json
{"version": 4, "models": {"FOLDER-NAME": {"mtp_enabled": true, "dflash_enabled": false, "trust_remote_code": true,
 "temperature": 1.0, "top_p": 0.95, "top_k": 20, "qwen4_ple_ssd_offload": false}}}
```

```bash
OMLX_HF_CACHE_ENABLED=false ~/.omlx/venv/bin/omlx serve --model-dir DIRECTORY --port 8000
python3 bench.py 8000 stream low                   # client-timed, works with any OpenAI-compatible server
```

For plain oMLX set `"mtp_enabled": false`; for DFlash2 set `"dflash_enabled": true`, `"dflash_draft_model": "PATH-TO-DRAFT"` and
`"dflash_draft_quant_enabled": false`. The oQ4e file needs "Trust Remote Code" in oMLX, and Splash first asks for Qwen's tokenizer files
(`hf download Qwen/Qwen4-35B-A3B --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 --include "tokenizer-compat/*"`).
Raw output: [`mtp-speed-results-2026-12-17.txt`](mtp-speed-results-2026-12-17.txt),
[`omlx-mtp-quality-2026-12-17.jsonl`](omlx-mtp-quality-2026-12-17.jsonl), [`omlx-plain-quality-2026-12-17.jsonl`](omlx-plain-quality-2026-12-17.jsonl).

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
- Splash has no option to turn the draft off, so these five tests have no "without draft" column. See "Speed with and without the draft" for that.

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

- **What p means:** the chance of a gap at least this big if both levels were really equally good. Only the questions
  where they disagree count, and each counts like a coin flip (exact McNemar test). Here 5 against 8 gives p = 0.581:
  such a split happens by luck more than half the time. A small p, below 0.05, means luck is an unlikely explanation.
  A large p doesn't prove the two are equal. It means these questions can't tell them apart.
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

## Flash-Next or Qwen4: which answers better?

Flash-Next is the bigger model, squeezed to about 2 bits (66 GB on disk). Qwen4 is smaller, at 4 bits (30 GB on disk).
I gave Flash-Next the same 210 MMLU-Pro questions and compared it with the Qwen4 answers from the section above.
Both ran at `xhigh`, the highest level they share. Flash-Next has no separate `high`: its chat template turns `high` into `xhigh`.

**Result:** no clear difference. Flash-Next got 4 more questions right out of 210, which can easily be chance.
So I'd use Qwen4: it's faster and needs less memory.

| Model, `xhigh` effort | Right (%) | 95 % range | No answer (incl. cut off) | Cut off | Thinking tokens median | Thinking tokens average |
|---|---|---|---|---|---|---|
| Flash-Next, about 2-bit | 83.8 | 78.2 to 88.2 | 7 of 210 | 7 of 210 | 447 | 3842 |
| Qwen4, 4-bit | 81.9 | 76.1 to 86.5 | 3 of 210 | 3 of 210 | 234 | 2216 |

| Pair | Only Flash-Next right | Only Qwen4 right | Gap (Qwen4 minus Flash-Next) | p | Result |
|---|---|---|---|---|---|
| All questions (main question) | 11 | 7 | -1.9 points (-5.9 to 2.0) | 0.481 | no clear difference |
| Only the 202 questions both finished | 11 | 5 | -3.0 points (-6.8 to 0.9) | 0.210 | no clear difference |

How to read this:

- **What p means:** the chance of a gap at least this big if both models were really equally good (see the section above).
  Here 11 against 7 gives p = 0.481, so luck explains the gap easily.
- **The rule was fixed before the run:** only p < 0.05 on all questions counts as a clear difference, and "no clear difference" means
  choosing the faster, smaller setup. The second row is extra information and doesn't change that. It leaves out the questions a model
  failed by running out of tokens, so it favours the model that ran out more often.
- **They mostly agree:** 165 questions were right for both and 27 wrong for both. Only 18 differ.
- **Flash-Next thinks longer**, about 1.7 times as many tokens on average, and it's also slower per token. My estimate of the wait
  before the answer, for a single chat:

  | Model | Typical question (median) | Average | Slowest 10 % |
  |---|---|---|---|
  | Flash-Next | 3 s | 23 s | over 87 s |
  | Qwen4 | 0.8 s | 8 s | over 19 s |

  This uses 290 tok/s for Qwen4, as above, and 166 tok/s for Flash-Next. The second number isn't measured on these questions:
  it's 290 scaled by the prose speeds in "Speed with and without the draft" (126 against 220 tok/s).

Limits:

- **"No clear difference" does not mean "equal".** Flash-Next could be up to about 6 points better, or Qwen4 about 2 points better.
  210 questions will usually miss a gap smaller than about 7 points.
- **It compares two complete setups.** It can't show how much the 2-bit compression costs Flash-Next. That needs a less compressed copy of the same model.
- Each question was asked once per model, at the default sampling settings. The limits listed in the section above apply here too:
  a sample, not an official score, and no documents, writing or code.
- Another Splash server was loaded for at least part of the Flash-Next run. That can affect speed, not which answers are right, so I publish no speed from it.

Repeat it with one file per model, using the same questions and limits (start the server as described in the section above):

```bash
python3 quality.py 8000 xhigh flash.jsonl      # with Flash-Next running
python3 quality.py 8000 xhigh qwen4.jsonl      # with Qwen4 running
python3 quality.py compare xhigh flash.jsonl qwen4.jsonl
```

The Flash-Next run took 59 minutes. Raw results, without question text:
[`flash-quality-results-2026-12-14.jsonl`](flash-quality-results-2026-12-14.jsonl) and
[`quality-results-2026-12-14.jsonl`](quality-results-2026-12-14.jsonl).

## Findings

1. **The Splash version matters most.** 1.7.3 refuses Qwen4. Support arrived in 1.7.6, and Inco's own draft came with 1.8.0.
2. **Upgrading Splash did not speed up the older model.** In an earlier test, Flash-Next ran at about the same speed on 1.7.3 and 1.8.1.
3. **A draft belongs to one model family.** You can't reuse the Qwen3.8 drafts for Qwen4.
4. **There is no GGUF draft, and you don't need one.** The draft is `config.json` plus `model.safetensors`. Splash reads that as it is.
5. **LM Studio's MLX copy has no built-in MTP head.** The config mentions one, but the file has no `mtp` weights. Other copies have it, but Splash doesn't use it, and the DFlash2 draft is faster anyway (see "Qwen4's built-in MTP head instead of the draft?").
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
With 1.16.0 selected, the model loaded and answered normally, without a draft.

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
