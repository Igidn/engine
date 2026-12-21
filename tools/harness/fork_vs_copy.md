# Fork llama.cpp or keep copying kernels? (Round 11, `v100-implementation`)

All numbers are on the same V100-PCIE-16GB, same model
(Qwen4-35B-A3B-Ora-2.6bpw), `CUDA_VISIBLE_DEVICES=1`. Engine prefill numbers
are wall time for a prefill plus one token, including the model load, on the
same prompt and flags (old `c466848` vs new `ac0353c` binaries).

## Measured gap now

| metric | llama.cpp (sm70) | engine before (`c466848`) | engine after (`ac0353c`) |
|---|---:|---:|---:|
| decode tok/s | 78.6 (`llama-bench` tg128) | 14.5 (API, TPOT p50 69 ms) | 18.9 (API, TPOT p50 53 ms) |
| 2K prefill | 1824 tok/s (pp2048) | 34.8 tok/s (58.9 s wall) | 58.3 tok/s (35.1 s wall) |
| 8K prefill | 1824 tok/s | 32.7 tok/s (250.6 s wall) | 66.8 tok/s (122.6 s wall) |

Decode is measured through the engine's API at a 2K filled length with
`tools/harness/bench.py` on both binaries; TTFT p50 went 37.7 s -> 23.7 s over
the same pair. (The Round 10 note's 19.9 tok/s came from a CLI 64-step delta -
a different method, so only the same-method pair above is comparable.)

The gap is 4.2x on decode and 31x on 2K prefill (27x at 8K), against a
llama.cpp build that runs the same architecture on the same GPU.

## What copying kernels can realistically close

From `tools/harness/llamacpp_copy_list.md`, the sm70-applicable items:

- **Decode**: the GEMV inner loop is the dominant term. llama.cpp's `mmvq`
  quantizes the activation to q8_1 once and runs `__dp4a` (sm61+, so on
  Volta) against the quantized weights, hoists the sub-block scale/min
  extraction out of the element loop, and fuses gate/up + GLU. Copying that
  for the model's dominant types (Q8_0, IQ4_XS, IQ2_XS/S, IQ3_S) plus header
  hoisting is the realistic path toward llama.cpp's tg number: the same
  11.9 GB of weights are streamed per token, so the ceiling is shared.
- **Prefill**: the attention items left on the list (online softmax, half2 V
  accumulation) are worth a few more percent now that KV is decoded once.
  The structural gap is the dense matmul: llama.cpp reaches Volta's fp16
  tensor cores through `wmma`, while the engine's batched matmul is scalar
  fp32 with per-element dequantization into shared tiles. Copying gets the
  engine plausibly 2-3x more on prefill; closing the full 27x needs the
  tensor-core matmul rewrite.
- **Small**: fused MoE top-k/softmax/normalize, device-side indexer top-k
  (removes one host sync per QSA layer per token), CUDA graphs after that.

## What a fork would have to replace for the KV/slot design

llama.cpp already runs this architecture at 78.6 tok/s, but its KV cache is a
contiguous per-sequence cell cache (with optional unified layout and whole-
tensor host offload). The engine's design is a block-table addressed, tiered
pool with packed token rows (k, v and the indexer key as q8_0/q4_0 blocks
padded to 4 KiB transport units), prefix caching, and sparse top-512-block
selection driving attention. A fork would have to re-implement inside
llama.cpp:

- `src/kv/` (1,552 lines): block manager, paged accessor, ram/file/nvme
  backends, prefix cache, packed row layout;
- the QSA indexer and selection (`indexer.cu`, `select_blocks`) plus every
  attention kernel that consumes the block table;
- the scheduler's per-sequence KV budget, chunked prefill and prefetcher hook;
- the golden harness and the `LayerOps` contract the executor plugs into.

That is the product's differentiator threaded through llama.cpp's memory
module, scheduler and attention path - while the compute side (the actual
gap) is exactly the part a fork would buy.

## Recommendation

**Copy kernels; keep the engine.** Measured this round: KV decode sharing
plus gather tiling took 8K prefill from 250.6 s to 122.6 s (2.04x) and the
smoke suite from 1:40.1 to 1:16.2 (1.31x) with byte-identical output, without
touching the KV/slot design. The remaining llama.cpp-applicable items are
self-contained kernel or launch-path work (dp4a GEMV, half2/online-softmax
attention, top-k fusion, device top-k, CUDA graphs).

A fork buys llama.cpp's compute (78.6 tok/s decode, 1,824 tok/s prefill) but
starts by giving up the block-table tiered KV and sparse selection - the
1,552-line `src/kv` subsystem plus the indexer and the scheduler hooks - which
would have to be rebuilt on top of llama.cpp's memory module. The fork's net
advantage over copying is therefore smaller than the raw 4x decode / 27x
prefill numbers suggest.

Revisit the fork only if prefill within ~3x of llama.cpp becomes a hard
product requirement and the tensor-core matmul rewrite stalls; in that case
the lower-risk shape is a hybrid that keeps this engine's KV/scheduler and
adopts llama.cpp's compute kernels, not a wholesale fork.
