# V100 baseline (Round 7, `v100-implementation`)

Hardware: Tesla V100-PCIE-16GB (sm70), `CUDA_VISIBLE_DEVICES=1`.
Model: Qwen4-35B-A3B-Ora-2.6bpw GGUF (11.9 GB weights + 11.5 GB n-gram table),
`--host-pool-bytes 2GiB`, GPU KV pool 131072 tokens (512 MiB), fp32 KV.

Measured through the engine's OpenAI-compatible API with
`tools/harness/bench.py` (single stream, 32 generated tokens, 2048/8192-token
filler prompt). Decode = inter-token arrivals, TTFT = first token.

## Engine

Measured at commit `8eee474` (before the Round 7 perf work), single stream,
32 generated tokens.

| metric | 2K context | 8K context |
|---|---:|---:|
| prefill tok/s | 18.2 | 15.6 |
| TTFT p50 (s) | 112.3 | 526.3 |
| decode tok/s p50 | 13.8 | 13.5 |
| TPOT p50 (ms) | 72 | 74 |
| GPU memory (MiB) | ~13050 | ~13080 |

## llama.cpp (b13525, CUDA sm70)

`llama-bench -ngl 99 -p 512,2048 -n 128 -r 2` on the same model and GPU:

| metric | value |
|---|---:|
| pp512 tok/s | 1490 ± 54 |
| pp2048 tok/s | 1824 ± 24 |
| tg128 tok/s | 78.6 ± 0.4 |

## Notes

- TBD
