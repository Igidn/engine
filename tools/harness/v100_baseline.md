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

## Long-context correctness gap

The QSA indexer selection is not wired into the attention path yet:
`dense_selection` attends only the most recent 512 indexer blocks (2048
tokens) once the context exceeds them. Replaying the `long_context` golden
suite: `long-needle-8k` (7.5K-token prompt) matched 1/48 tokens (top-1 0.021,
mean KL 24.7) - the needle lies outside the attended window. The
`long-needle-32k` and `long-chat-recall` replays were cut for budget (~30 min
run at ~8 tok/s prefill on 16K+ prompts). Closing this needs the indexer
scoring wired into `qsa_layer` plus indexer-K storage in the KV blocks.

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
