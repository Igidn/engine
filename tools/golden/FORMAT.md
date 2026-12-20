# Golden dataset format — Task 3

The correctness oracle for this engine. A llama.cpp reference server
(GPU-resident, greedy) generates, for every fixed prompt in `prompts/`, a
greedy token stream plus per-token top-k log-probabilities. Tasks 13/18 are
accepted against it, and Task 24 `compare_golden()` consumes it.
llama.cpp is never linked into the engine; it exists only here, as the
external reference binary that produces this dataset.

## Layout

```
tools/golden/
  FORMAT.md            this file
  capture_golden.sh    entry point (execs capture_golden.py)
  capture_golden.py    stdlib-only capture driver
  prompts/             fixed input suites (.jsonl, one entry per line)
  dataset/             captured output (generated once per reference pin, then committed)
    manifest.json      provenance + suite index (see below)
    <suite>.jsonl      one JSON object per captured entry
  tests/               stub-server tests for the capture driver
```

`dataset/` is generated output. It is captured **once** per reference pin
(see "Pinning the reference" below) and thereafter treated as immutable
input. `capture_golden.sh` refuses to overwrite a non-empty output
directory unless `--force` is passed.

## Prompt suites (`prompts/*.jsonl`)

One JSON object per line; blank lines and `#` comments are skipped. The
suite name is the file stem. Entry ids must be unique across all suites.

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | unique, stable identifier |
| `kind` | yes | `"chat"` or `"raw"` |
| `messages` | chat | list of `{role: system\|user\|assistant, content}` |
| `prompt` | raw (alt.) | literal prompt string |
| `prompt_parts` | raw (alt.) | list of parts, see below |
| `n_predict` | no | max generated tokens, 1–4096 (default 128 chat / 64 raw) |
| `ctx_size` | no | advisory minimum server context for this entry (informational; the server is launched once with `--ctx-size`). An entry whose prompt + generation exceeds the effective context size fails the capture — context-truncated entries are never committed as golden |
| `seed` | no | per-entry seed override (default: capture flag, 42) |

Part objects (used by `prompt_parts`, and by chat `content` as
`{"parts": [...]}`):

- `{"text": "..."}` — literal text
- `{"repeat": "...", "count": N}` — text repeated N times (deterministic
  long-context construction; the dataset stores the expanded prompt, so
  consumers never need to expand)

Sampling may **not** be set per entry: `temperature`, `top_k`, `top_p`,
`n_probs`, etc. are rejected by validation. Sampling is pinned by the
capture flags (below) so suites cannot silently drift.

Current suites:

| Suite | Contents |
|---|---|
| `smoke_chat` | chat math / code / reasoning smoke prompts (DESIGN §6 Phase 1 suites); one multi-turn entry |
| `smoke_raw` | raw-completion prompts for the token-id path Tasks 13/18 use (capital, few-shot arithmetic, code completion, counting, JSON) |
| `long_context` | needle-recall prompts at ~8K and ~32K tokens (raw + chat), built with `repeat` parts |

Validate without a server: `./capture_golden.sh --validate-only`

## Dataset records (`dataset/<suite>.jsonl`)

One JSON object per line, `schema_version: 1`:

| Field | Meaning |
|---|---|
| `schema_version` | `1` for this format |
| `id`, `suite`, `kind` | from the suite entry |
| `messages` | chat only: expanded messages as sent |
| `prompt_text` | raw only: expanded prompt string |
| `rendered_prompt` | the exact prompt string the reference consumed (chat-template output for chat entries, `prompt_text` for raw) |
| `prompt_sha256` | SHA-256 of `rendered_prompt` (UTF-8) — cheap identity check before replay |
| `prompt_token_ids` | reference tokenizer ids for `rendered_prompt`. This is the input Tasks 13/18 replay: raw token ids, no local tokenizer involved |
| `ctx_size` | effective per-slot server context size used for the capture (managed: `--ctx-size`; attached: reported by `/props`, else `null`) |
| `n_predict_requested` | requested cap for this entry |
| `sampling` | `{temperature: 0.0, top_k: 1, top_p: 1.0, repeat_penalty: 1.0, seed}` actually used |
| `generated_text` | reference completion text |
| `reasoning_text` | chat only: server-reported `reasoning_content`, when present (thinking models split it out of `content`; token ids remain the authoritative stream), else `null` |
| `generated_tokens` | array, one object per generated token, in order: `{token_id, text, bytes, logprob, top_logprobs: [{token_id, logprob}]}`. `top_logprobs` are the top-k (capture flag `--top-k-logprobs`, default 20) **pre-sampling** log-probabilities derived from the raw logits. `logprob` is the generated token's own pre-sampling log-probability. `bytes` is the server's per-token byte array (exact bytes; `text` may be lossy for invalid UTF-8 pieces) |
| `finish_reason` | server stop/length indication |
| `usage`, `timings` | server-reported counts/timings, informational only |

BOS handling (recorded in the manifest): raw prompts are tokenized with
`add_special=true` (matching a string prompt submitted to llama.cpp);
chat prompts are tokenized from the template output with
`add_special=false` (template output already carries special tokens),
with `add_generation_prompt=true` pinned explicitly on `/apply-template`.
Raw capture then submits `prompt_token_ids` (not the string) to
`/completion`, so the recorded ids are byte-for-byte what the reference
consumed. Chat capture cannot submit ids directly (the chat endpoint
re-renders internally), so every chat entry is verified after capture by
replaying its recorded `prompt_token_ids` through `/completion` and
requiring the greedy stream to reproduce the chat stream token-for-token;
a mismatch (e.g. a BOS difference) fails the capture. The committed
b13122 dataset predates this replay check (captured 2026-12-10); the next
re-capture at a new pin will include it.

### Logits vs top-k log-probabilities

The llama.cpp server API exposes top-k log-probabilities (`n_probs` on
`/completion`, `logprobs`/`top_logprobs` on `/v1/chat/completions`), not
the full-vocabulary logit vector. This format therefore stores top-k,
not full logits. Consequences for consumers:

- Greedy/top-1 match is exact: `generated_tokens[i].token_id` and the
  argmax of `top_logprobs[i]` are both recorded.
- Log-probabilities are recoverable up to the softmax normalizer, i.e.
  they *are* the logits' log-softmax. KL divergence between the engine
  and the reference can be computed over the union of the two top-k sets,
  with each side's residual mass (`1 − Σ_topk p`) accounted as one tail
  bucket (see Task 24). It is an approximation of full-vocabulary KL,
  exact in the limit of large k; the residual mass is derivable from the
  stored values, so no information beyond the top-k truncation itself is
  lost.

## Manifest (`dataset/manifest.json`)

| Field | Meaning |
|---|---|
| `format_version` | `1` |
| `created_at` | UTC capture time (ISO-8601 `...Z`) |
| `capture` | mode, base URL, `top_k_logprobs`, pinned sampling (`seed` is the capture default; per-entry overrides live in each record), BOS handling. Managed mode additionally records the exact server argv plus `ctx_size`/`slot_ctx_size`, `ngl`, `parallel_slots`, `kv_offload`, `kv_cache_types`, `flash_attn`. Attached mode records only what `/props` actually reports (`slot_ctx_size`, `parallel_slots`, and `ctx_size` = their product when both are known); fields `/props` does not expose (`ngl`, `kv_offload`, `kv_cache_types`, `flash_attn`, `server_argv`) are `null` — never CLI defaults assumed for a server this tool did not launch |
| `reference.binary` | path of the `llama-server` binary used |
| `reference.version_output` | first line of `<binary> --version` |
| `reference.build_info` | `build_info`/`system_info` from the server `/props` endpoint, when available |
| `reference.git` | `{commit, describe, checkout}` when the binary lives inside a git checkout (e.g. `/tmp/llama.cpp`), else `null`. **This is the reference pin; see below** |
| `model.files` | every GGUF file (split dir: all `*.gguf` in sorted order): name, size, SHA-256 (unless `--skip-model-hash`) |
| `suites` | per-suite output file, its SHA-256, entry count |
| `entries` | index: id, suite, kind, prompt/generated token counts, finish reason |

Consumers must check `format_version` and refuse unknown versions.

## Determinism rules (what makes this an oracle)

The capture is only meaningful if the reference run is reproducible:

- greedy sampling pinned: `temperature 0.0`, `top_k 1`, `top_p 1.0`,
  `repeat_penalty 1.0` (the server default 1.1 would make the "greedy"
  stream diverge from the raw-logit argmax), fixed `seed`;
- server launched with `-np 1` (single slot — no slot-split effects),
  `-ngl 99`, `--kv-offload`, `-ctk/-ctv q8_0` and `-fa on` (GPU-resident
  weights **and** KV, per DESIGN §6 "llama.cpp GPU-resident baseline" and
  the §3 measurement configuration; a CPU-KV or f16-KV capture would be a
  different numerics path and must not be committed as golden). These are
  flags on the capture command (`--cache-type-k/-v`, `--flash-attn`) and
  every flag actually used is recorded verbatim in the manifest argv;
- per-request `cache_prompt: false` (no cross-entry prompt-cache reuse);
- prompts replayed as recorded token ids (raw), chat via the model's own
  template as rendered by the reference (`/apply-template`), verified by
  `/completion` replay of the recorded ids (see BOS handling above);
- hard failures, not warnings: an entry exceeding the effective context
  size, a top-logprob list whose length differs from the requested top-k,
  a generated token absent from its own top-k, or an empty generation all
  abort the capture rather than committing a degraded oracle entry.

## Pinning the reference

DESIGN baselines were measured with llama.cpp **b13122**. The reference
clone (`/tmp/llama.cpp`) may be at a different commit. **Record the exact
binary/commit in the dataset** — that is what `manifest.json` is for —
and capture against a deliberate pin.

The committed dataset was captured on a Colab **T4** (2026-12-10,
b13122); the target hardware is now a dedicated **V100** server (sm70).
Greedy token streams are expected to hold across architectures, but a
V100 re-capture is deferred until the V100 baseline exists — until then,
treat the dataset's recorded timings as T4-historical. Future captures
run on the V100 server against the pin:

```sh
# Dedicated V100 server (gpu-v100-lab), b13122 (or whichever release is
# pinned for the capture): build llama.cpp, then:
tools/golden/capture_golden.sh \
  --server-bin /path/to/llama-server \
  --model /path/to/model-dir \
  --out tools/golden/dataset \
  --ctx-size 131072 --top-k-logprobs 20
```

The split GGUF directory is passed with `-m <first-split>`; llama.cpp
loads the remaining splits automatically. `--model` may be a single
`.gguf` file or a directory of splits (all `*.gguf` are hashed into the
manifest).

Attached mode (server already running, e.g. managed outside the script):

```sh
tools/golden/capture_golden.sh --base-url http://127.0.0.1:18080 \
  --out tools/golden/dataset
```

In attached mode the server argv/version provenance is limited to what
the endpoints report (`/props`); managed mode is preferred for the
committed dataset. Useful filters: `--suite NAME` (repeatable),
`--only id1,id2`, `--validate-only`, `--force` (overwrite).

## Consumer contract (Task 24 `compare_golden()`)

Task 24 reads `manifest.json` + the suite `.jsonl` files and, per entry:

1. verifies `format_version`, `prompt_sha256`, and suite-file hashes;
2. replays `prompt_token_ids` through the engine under test;
3. compares the engine's greedy stream to `generated_tokens[].token_id`
   (top-1 match rate) and its per-token log-probabilities to the stored
   top-k (KL over the top-k union + tail bucket, per above). Entries with
   `finish_reason` `length`/`limit` were truncated by `n_predict_requested`
   mid-stream: compare the common prefix (up to the shorter stream) rather
   than requiring the engine to stop at the same point.

Nothing in the dataset requires llama.cpp at consume time.
