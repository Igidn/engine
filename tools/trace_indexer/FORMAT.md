# Indexer selection trace format

Per-step records of which indexer blocks the sparse-attention layers
selected, on representative workloads. The overlap statistics derived
from a trace (`analyze_overlap.py`) say how much of step *t+1*'s
selection step *t* already picked — the quantity a previous-step
prefetcher relies on — and how large the new/dropped delta sets are.

## Geometry

- Indexer block: 4 tokens (`indexer_block_tokens`).
- Top-k per query: 512 indexer blocks (`top_blocks`), plus the current
  partial block, which is recorded separately and never also listed in
  `block_ids`.
- Physical allocation block: 64 tokens (`physical_block_tokens`, 16
  indexer blocks). The analyzer also reports overlap at this
  granularity, since that is the unit a tier fetch moves.
- `--qsa-layers` pins the sparse-attention layer ids a trace must
  contain at every step; when given it is recorded in the manifest and
  enforced by the analyzer.

All three sizes are capture flags; whatever was used is recorded in
`manifest.json` under `capture.geometry` and is what consumers must
use. The defaults above are the target model's geometry.

## Layout

```
tools/trace_indexer/
  FORMAT.md            this file
  capture_trace.sh     entry point (execs capture_trace.py)
  capture_trace.py     capture driver (server and import modes)
  analyze_overlap.py   overlap statistics over a captured trace
  trace_lib.py         shared schema validation / loading
  prompts/             fixed workload suites (.jsonl, one entry per line)
  dataset/             captured trace (generated once per reference pin, then committed)
    manifest.json      provenance + suite index
    entries.jsonl      one metadata record per captured entry
    <suite>.jsonl      one selection record per (entry, step, layer)
  tests/               stubbed tests for capture and analysis
```

`dataset/` is generated output: captured once per reference pin, then
treated as immutable input. `capture_trace.sh` refuses to overwrite a
non-empty output directory unless `--force` is passed.

## Workload suites (`prompts/*.jsonl`)

Same entry shape as the golden-output suites: `id`, `kind`
(`"chat"` or `"raw"`), `messages` / `prompt` / `prompt_parts`,
optional `n_predict`, `ctx_size`, `seed`. Sampling keys are rejected;
sampling is pinned by the capture flags. `prompt_parts` supports
`{"text": ...}` and `{"repeat": ..., "count": N}` for deterministic
long prompts.

| Suite | Contents |
|---|---|
| `agent_conversation` | long multi-turn sessions: recorded decisions, paths, and test results early in the session, filler work-log turns, then a final question that requires the early material |
| `code` | long code contexts: a repeated helper file plus the function to fix, a repeated-pattern review prompt, and a long class definition to continue |
| `reasoning` | long premise / measurement contexts with a final multi-step question over facts stated mid-prompt |

Validate without a reference run: `./capture_trace.sh --validate-only`

## Selection records (`dataset/<suite>.jsonl`)

One JSON object per line, `schema_version: 1`:

| Field | Meaning |
|---|---|
| `schema_version` | `1` |
| `id`, `suite` | workload entry this record belongs to |
| `step` | 0-based forward-step index within the entry, contiguous |
| `phase` | `"prefill"` or `"decode"` — the phase of this step (uniform across the step's layers) |
| `seq_len` | tokens in context when the indexer ran for this step (includes the step's last consumed token) |
| `layer` | sparse-attention layer id |
| `block_ids` | selected indexer block ids, deduplicated, at most `top_blocks` of them; the partial block is excluded |
| `partial_block` | indexer block containing the most recent token: `(seq_len - 1) // indexer_block_tokens`, or `null` when `seq_len` is 0 |

Validation is hard-failing (see `trace_lib.validate_sequence`):
`block_ids` unique, in range `[0, ceil(seq_len / 4))`, disjoint from
the partial block; `partial_block` consistent with `seq_len`; step
indices contiguous from 0; the same layer set at every step;
`seq_len` non-decreasing, advancing by exactly 1 between consecutive
decode steps.

## Entry metadata (`dataset/entries.jsonl`)

One record per captured entry: `id`, `suite`, `kind`, `ctx_size`,
`prompt_token_ids` (exactly the ids the reference consumed),
`generated_token_ids`, `steps`, `layers`, `records`, `phase_records`.

## Manifest (`dataset/manifest.json`)

| Field | Meaning |
|---|---|
| `format_version` | `1` |
| `created_at` | UTC capture time |
| `capture.mode` | `"managed"` (driver launched the server), `"attached"` (server already running), or `"import"` (offline conversion of a pre-recorded selection log) |
| `capture.sampling`, `capture.geometry` | pinned sampling and selection geometry used |
| `capture.selection_log` | path, SHA-256, and size of the raw selection log the trace was built from |
| `capture.server_argv`, `ctx_size`, `ngl`, ... | server-mode provenance (managed mode records the exact argv; attached mode records `null` for fields the server does not report — never CLI defaults assumed for a server this tool did not launch) |
| `reference.binary`, `reference.version_output`, `reference.git` | the reference pin, when a binary was launched |
| `model.files` | every GGUF file (name, size, SHA-256 unless `--skip-model-hash`) |
| `suites` | per-suite file, SHA-256, entry and record counts |
| `entries` | index: id, suite, kind, prompt/generated token counts, steps, records |

Consumers must check `format_version` and refuse unknown versions.

## Producing the raw selection log

The capture driver does not invent selections: they must be logged by
the run that produced the tokens. An instrumented reference run
appends one JSON object per (step, layer) to the file passed as
`--selection-log`:

```json
{"step": 41, "phase": "decode", "seq_len": 4097, "layer": 3, "block_ids": [12, 900, 44], "partial_block": 1024}
```

`entry_id` may be included; when present it must match the entry
being captured. In import mode the log instead brackets each entry
with marker records carrying the token ids:

```json
{"type": "entry_start", "entry_id": "code-long-file-fix", "prompt_token_ids": [...], "generated_token_ids": [...]}
{"type": "entry_end", "entry_id": "code-long-file-fix"}
```

A server-mode capture attributes to an entry exactly the bytes
appended to the log during that entry's completion, and fails the
capture if an entry appends nothing — a stock output-only server
cannot produce a trace, and silently committing an empty one would
make the overlap numbers meaningless.

### Capture invocations

Managed, against a local model directory (the instrumented binary
appends to the same path passed as `--selection-log`):

```sh
tools/trace_indexer/capture_trace.sh \
  --server-bin /path/to/llama-server \
  --model /path/to/model-dir \
  --selection-log /path/to/selections.jsonl \
  --out tools/trace_indexer/dataset
```

Pass `--qsa-layers <id,id,...>` when the sparse-attention layer ids
are known, to pin the layer set every step must contain.

Attached, against an already-running instrumented server:

```sh
tools/trace_indexer/capture_trace.sh \
  --base-url http://127.0.0.1:18080 \
  --selection-log /path/to/selections.jsonl \
  --out tools/trace_indexer/dataset
```

Import mode, converting a pre-recorded log (with entry markers) that
was produced by an instrumented run:

```sh
tools/trace_indexer/capture_trace.sh \
  --selection-log /path/to/selections.jsonl \
  --out tools/trace_indexer/dataset
```

Useful filters: `--suite NAME` (repeatable), `--only id1,id2`,
`--validate-only`, `--force`.

## Analysis

```sh
python3 tools/trace_indexer/analyze_overlap.py \
  tools/trace_indexer/dataset \
  --out overlap.json --markdown overlap.md --lags 1,2,4
```

For each (entry, layer), steps *t* and *t+lag* are compared as sets at
three granularities: `blocks` (top-k ids, partial excluded),
`attended` (ids plus partial block — what attention reads), and
`physical` (64-token blocks touched by the attended set). Per pair it
reports intersection/union sizes, Jaccard similarity, `recall_next`
(the fraction of the later set already present earlier), and the
delta sizes (`delta_new`, `delta_dropped`). Aggregates (mean, median,
p05/p25/p75/p95, min, max) are reported overall and by suite, entry,
and layer, split by phase pair (`decode->decode`, `prefill->prefill`,
crossing pairs).

The headline figure is decode lag-1 attended `recall_next`: under
previous-step prediction it is the fraction of the next step's
attended blocks already resident, and `delta_new` (at physical
granularity) sizes the cold fetch that remains per step.

## Determinism rules

- greedy sampling pinned: `temperature 0.0`, `top_k 1`, `top_p 1.0`,
  `repeat_penalty 1.0`, fixed `seed` (per-entry `seed` overrides are
  recorded in `entries.jsonl` via the capture; entries may not set
  sampling keys themselves);
- prompts replayed as recorded token ids (raw: `add_special=true`;
  chat: template output tokenized with `add_special=false`);
- single-slot server (`-np 1`, `--kv-offload`, `-ctk/-ctv q8_0`,
  `-fa on` in managed mode), `cache_prompt: false` per request;
- an entry whose completion appends no selection records, or whose
  records fail schema validation, aborts the capture rather than
  committing a degraded trace.
