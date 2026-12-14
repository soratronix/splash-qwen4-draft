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
python3 bench.py 8000          # low effort
python3 bench.py 8000 high
```

## Speed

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

## Findings

1. **The Splash version matters most.** 1.7.3 refuses Qwen4. Support arrived in 1.7.6, and Inco's own draft came with 1.8.0.
2. **Upgrading Splash did not speed up the older model.** Flash-Next ran at about the same speed on 1.7.3 and 1.8.1, so the gain comes from the model and its draft.
3. **A draft belongs to one model family.** You can't reuse the Qwen3.8 drafts for Qwen4.
4. **There is no GGUF draft, and you don't need one.** The draft is `config.json` plus `model.safetensors`. Splash reads that as it is.
5. **This MLX copy has no built-in MTP head.** The config mentions one, but the file has no `mtp` weights, so the separate DFlash2 draft is the way to get speculative decoding here.
6. **It needs less memory than its file size.** The folder is ~30 GB but the server uses about 22–24 GB. An 11.5 GB lookup table (PLE n-gram) stays on the SSD, with a 0.2 GB cache in memory. The draft adds only about 0.4 GB.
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
Check the reasoning effort. Use `low` for everyday chat and `high` for harder questions.

**Speed drops after a while**
Look at `thermal_state` in `curl -s localhost:8000/status`. `nominal` means the Mac is cool.

## Sources

- [Splash](https://github.com/incoai/splash) and its [release notes](https://github.com/incoai/splash/releases)
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [Inco's DFlash2 draft](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2), fine-tuned from [RadixArk's draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

This is a personal write-up, not affiliated with Inco AI, Qwen or LM Studio. No model files are stored here.

## License

[MIT](LICENSE) for this guide and `bench.py`. The models and Splash have their own licenses.
