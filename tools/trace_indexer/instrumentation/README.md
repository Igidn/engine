# Indexer-selection logging instrumentation for llama.cpp

The trace capture driver (`../capture_trace.py`) consumes per-(step,
layer, position) indexer selections from a JSON-lines log. A stock
llama.cpp server computes outputs only — it never exposes which
indexer blocks were selected — so the reference binary must be
instrumented. This patch is that instrumentation.

## What it hooks

Models with a lightning-indexer sparse-attention path (e.g.
`deepseek32`, `deepseek4`, `glm-dsa`, `hy-v4`, `dots3note`,
`mistral-large4` in current upstream) compute indexer scores with
`ggml_lightning_indexer(...)` and take the per-token top-k with
`ggml_top_k(...)`, naming the result tensor `"top_k"` via the graph
callback (`cb(top_k, "top_k", il)`). The top-k tensor is
`[n_top_k, n_tokens]`: one row-store column per query token in the
ubatch, holding selected KV cell indices in score order.

The patch (`llama_indexer_logging.patch`, against llama.cpp HEAD
`758aae5`; re-pin per capture and record the commit in the dataset
manifest) changes only `src/llama-context.cpp`:

1. **Graph-build callback** (`graph_get_cb`): for tensors named
   `top_k`, snapshot the ubatch query positions (`ubatch.pos`,
   1-D-position models) keyed by tensor pointer.
2. **Eval callback** (`graph_compute`): when the env gate is on and
   the context has no user `cb_eval`, install a scheduler eval
   callback. After each `top_k` tensor is computed it reads the
   indices back (`ggml_backend_tensor_get`), converts cells to
   indexer blocks (`cell / LLAMA_INDEXER_BLOCK_TOKENS`, deduplicated
   in score order, partial block excluded), and appends one JSON
   object per (step, layer, position), `fflush`ed per forward pass.
3. **Step counter**: incremented once per `graph_compute` (one
   forward step). Inert when the env var is unset.

The capture driver sets the environment for the managed server it
launches, relabels phase from position vs prompt length (the
patch's prefill/decode guess is a ubatch-size heuristic), waits for
the log to go quiet after each completion, and appends an
`entry_end` boundary marker before attributing the byte window.

## Build

```sh
git clone https://github.com/ggml-org/llama.cpp /tmp/llama.cpp
git -C /tmp/llama.cpp checkout <pin>   # record this commit; b13122 is
                                       # the DESIGN baseline pin
git -C /tmp/llama.cpp apply tools/trace_indexer/instrumentation/llama_indexer_logging.patch
cmake -S /tmp/llama.cpp -B /tmp/llama-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/llama-build -j --target llama-server
```

The patch was compile-checked against `758aae5` (CPU build of
`llama-server` succeeds). It has **not** yet been run against a
model with an indexer path — there is no such model in the
development environment where it was written. First real run is
on the dedicated V100 server (`gpu-v100-lab`) with the target GGUF;
if the target model's build names its top-k tensor differently,
rename that `cb(...)` call to `"top_k"` or adjust the name check in
`graph_get_cb`.

## Run (managed capture, on the V100 server)

```sh
export LLAMA_SERVER=/tmp/llama-build/bin/llama-server
tools/trace_indexer/capture_trace.sh \
  --server-bin "$LLAMA_SERVER" \
  --model /path/to/model-dir \
  --selection-log /path/to/selections.jsonl \
  --qsa-layers <comma-separated QSA layer ids> \
  --out tools/trace_indexer/dataset
python3 tools/trace_indexer/analyze_overlap.py \
  tools/trace_indexer/dataset --out overlap.json --markdown overlap.md --lags 1,2,4
```

Notes:

- `--selection-log` is passed to the server via
  `LLAMA_INDEXER_SELECTION_LOG`; `LLAMA_INDEXER_BLOCK_TOKENS`
  defaults to 4 (set 1 if the model's `top_k` already indexes
  4-token blocks rather than tokens/cells).
- The server context is sized to the largest selected entry
  (`agent-200k-long-session` pins 262144), which requires the
  reference to actually hold ~200K context on the V100 (the DESIGN
  §3.2 ≈225K ceiling is a T4 historical anchor; V100 re-baseline
  pending — the server's llama-server already holds 262,144 total
  context, so launch the capture server with `-np 1` so a single
  slot holds the full 262144). Use
  `--only agent-200k-long-session` for a first smoke capture and
  the remaining suites for the full dataset.
- Copy the resulting `overlap.json`/`overlap.md` numbers into the
  Task 4 record; those numbers (from the real run, with manifest
  provenance) are what freeze Task 20's design.
