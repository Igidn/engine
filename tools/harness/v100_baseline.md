# V100 baseline (Round 7, `v100-implementation`)

Hardware: Tesla V100-PCIE-16GB (sm70), `CUDA_VISIBLE_DEVICES=1`.
Model: Qwen4-35B-A3B-Ora-2.6bpw GGUF (11.9 GB weights + 11.5 GB n-gram table),
`--host-pool-bytes 2GiB`, GPU KV pool 131072 tokens (512 MiB), fp32 KV.

Measured through the engine's OpenAI-compatible API with
`tools/harness/bench.py` (single stream, 32 generated tokens, 2048/8192-token
filler prompt). Decode = inter-token arrivals, TTFT = first token.
"Before" is commit `8eee474` (start of the Round 7 perf work), "after" is
`e864f68`.

## Engine

| metric | 2K before | 2K after | 8K before | 8K after |
|---|---:|---:|---:|---:|
| prefill tok/s | 18.2 | 21.8 | 15.6 | 18.1 |
| TTFT p50 (s) | 112.3 | 94.0 | 526.3 | 452.9 |
| decode tok/s p50 | 13.8 | 16.4 | 13.5 | 16.2 |
| TPOT p50 (ms) | 72 | 61 | 74 | 62 |
| GPU memory (MiB) | ~13050 | ~13050 | ~13080 | ~13080 |

The full smoke golden suite (12 entries, one process) went from 1:55.4 to
1:25.1 wall clock over the same commits, with the golden top-1 match rate
unchanged at 45.87%.

## llama.cpp (b13525, CUDA sm70)

`llama-bench -ngl 99 -p 512,2048 -n 128 -r 2` on the same model and GPU:

| metric | value |
|---|---:|
| pp512 tok/s | 1490 ± 54 |
| pp2048 tok/s | 1824 ± 24 |
| tg128 tok/s | 78.6 ± 0.4 |

## Long-context correctness (Round 8)

The QSA indexer is now wired into the attention path. Every KV token row
carries the layer's raw indexer key after k/v, and the paged kernels take the
row stride. `qsa_layer` projects the indexer query and key from the layer
input, RMS-norms and rotates the query, caches the raw key, and for every
completed 4-token block pools its members' raw keys (mean), RMS-norms the pool
with the indexer k weight, rotates it at the block's first position, and
scores it as `sum_h relu(q_h . pooled) / sqrt(128)`. The top-512 blocks drive
both the attention and the prefetcher hook; the in-progress block is attended
only when the sequence does not end on a block boundary, matching the
reference tail.

Validated against llama.cpp (b13525, f32 KV) at 7,538 tokens: the top-512
block sets overlap 511/512, the needle block ranks 15 in both, and the final
prefill logits give `KL(ref||engine) = 0.0099` with the same top-1 and top-10
set.

Golden `long_context` suite, one entry per process:

| entry | compared tokens | before | after |
|---|---:|---|---|
| long-needle-8k | 48 | 1/48 top-1, KL 24.7 | 1/48, KL 24.1 |
| long-needle-32k | 8 | not run | 8/8, KL 0.30 |
| long-chat-recall | 20 | not run | 20/20, KL 0.003 |

`long-needle-32k` needs 4,690 KV blocks against the 2,048-block GPU pool, so it
runs through the mapped host tier: the tiered KV read path is exercised too.

`long-needle-8k` stays at the smoke suite's worst-case tolerance (per-entry
smoke KL spans 0.002..25.2): at 7.5K tokens the next-token distribution is a
near tie, and the golden was captured with a q8_0 KV cache while the engine
replays fp32. With f32 KV, llama.cpp itself does not reproduce the golden
continuation (it repeats the prompt) even though its prefill logits agree with
the engine's. Remaining gap: KV dtype parity with the capture, and the general
per-token numeric gap that also shows in the smoke suite.

Smoke gate unchanged: 12/15 entries, 45.87% top-1, KL 13.02 (median 11.84).

## Round 9: quantized KV + end-of-generation stop

`kv_dtype` is now honoured by the CUDA KV path (it was parsed, but the cache
was always fp32). A token row is `k, v, indexer key` as whole 32-element
blocks of the configured dtype; physical blocks pack 64 rows and pad to the
4 KiB transport unit, so fetch/demote stay byte copies and the mapped host
tier uses the same format. One QSA-layer block: 294,912 B fp32, 81,920 B
q8_0 (3.6x smaller), 45,056 B q4_0 (6.5x).

Golden suites replayed with `--kv-dtype q8_0`, matching the capture
(llama.cpp was captured with q8_0 KV):

| entry | fp32 KV (Round 8) | q8_0 KV (Round 9) |
|---|---|---|
| smoke suite (12 entries, 1005 tokens) | 45.87% top-1, KL 13.02 (median 11.84) | **56.32%**, KL 10.25 (median 0.014) |
| long-needle-8k | 1/48, KL 24.1 | **48/48**, KL 0.115 |
| long-needle-32k | 8/8, KL 0.30 | **8/8**, KL 0.401 |
| long-chat-recall | 20/20, KL 0.003 | **20/20**, KL 0.0066 |

`long-needle-8k` now reproduces the reference stream token for token: its
1/48 was the fp32-vs-q8_0 KV mismatch, not a paged-attention bug.

Generation stops on the full EOG set: the tokenizer exposes the EOS id plus
the standard chat markers (`<|endoftext|>`, `<|im_end|>`, ...), and the
scheduler emits the EOG token then finishes, as llama.cpp does. Before, the
32K run kept going for 40 tokens after `<|endoftext|>`; with q8_0 KV the 32K
stream is now exactly the reference's 8 tokens.

Remaining gaps: the per-entry numeric spread is still wide (smoke median KL
0.014 but mean 10.25; `chat-math-arith` alone flipped its first token under
q8_0), the memory-budget constants (`10,880`/`5,440` B/token) still describe
llama.cpp's K+V rows rather than this engine's packed rows (12,240/6,480
plus block padding), and q4_0 KV is covered by unit tests but not by a
golden gate.

## Notes

- The engine's prefill is token-serial (each token re-reads the weights), the
  structural reason for the ~100x gap to llama.cpp's batched prefill. Decode
  is ~4.8x behind llama.cpp (16.4 vs 78.6 tok/s).
- nsys profile (chat-capital entry): matvec kernels ~57% of GPU time (IQ4_XS
  GEMV alone 26%), MoE row/down kernels ~25%, grouped rmsnorm 3.8%, GDN delta
  3.6%, router 2.4%. `ncu` is unavailable on this host (no permission to GPU
  performance counters), so kernel-level stall attribution is open.
- Remaining decode opportunities: GEMV inner-loop dequant cost (per-element
  block header/table work), MoE router top-k still single-threaded, attention
  re-reads KV per query head (8x redundant per KV head), prefill batching.
