# llama.cpp → engine copy list (sm70 / V100)

Source surveyed: llama.cpp checkout `a902b6a` on the V100 server, primarily
`ggml/src/ggml-cuda/{mmvq.cu,vecdotq.cuh,dequantize.cuh,fattn-vec.cuh,
fattn-common.cuh,topk-moe.cu,graph.cuh,fusion.cu}`. Each item maps a technique
to the engine file/function it would improve.

## What Volta does and does not have

| feature | Volta (sm70) | consequence |
|---|---|---|
| `__dp4a` (sm61+) | yes | integer 4-way dot products are usable for all quant types |
| fp16 arithmetic (`half2`, `__hfma2`) | yes | V accumulation can run in half2 |
| fp16 tensor cores (`wmma` m16n16k16) | yes | small fp16 matmuls possible; no int8 MMA (sm72+) |
| `cp.async` | no (sm80+) | no async global→shared copies |
| TMA / `mbarrier` | no (sm90+) | no bulk tensor copies |
| bf16 / fp8 MMA | no (sm80+) | fp32/fp16 math only for tensor cores |

llama.cpp itself treats Volta as `MMVQ_PARAMETERS_TURING` for mat-vec
(`mmvq.cu:132`) and only uses the tensor-core `MMQ`/`fattn-mma` paths where
the compiled arch allows them, so its sm70 build is the relevant reference.

## Prioritized copy list

| # | technique (llama.cpp) | engine target | expected impact | status |
|---|---|---|---|---|
| 1 | Decode each KV row once per KV head and run the attention math on plain floats (`fattn-vec.cuh` keeps K/V per block, not per query head) | `src/kernels/sparse_attention_paged.cu` `paged_sparse_attn_kernel` | big: 8 query heads share a KV head; exact math kept | **done** (`665d1bf`, tiled gather `ac0353c`) |
| 2 | Online softmax: one pass over KV, rescale V accumulators by `exp(max_old - max_new)` (`fattn-vec.cuh:289-...`) | same kernel | removes the second KV pass; changes rounding | open |
| 3 | half2 V accumulation with `__hfma2` (`V_DOT2_F32_F16` in `fattn-vec.cuh`) | same kernel | 2 FMA/instruction in the V phase | open |
| 4 | Query-token tiling: `ncols` query columns per block share the KV tile (`fattn-vec.cuh`, `fattn-tile.cu`) | `qsa_layer_prefill` calls the attention op once per token; a tiled kernel would share KV across the chunk | limited here: each query token has its own top-512 selection, so KV is not shared across query tokens unless the union is gathered and masked | open (design-dependent) |
| 5 | Quantize the activation to q8_1 once and use `__dp4a` on 8-bit weights (`vecdotq.cuh` `vec_dot_*_q8_1`, `quantize_q8_1`) | `src/kernels/quant_gemv.cu` `matvec_kernel`, `src/kernels/quant_matmul.cu` | GEMV dequant chain → integer dot; 2-4x plausible on decode | open (numerics change) |
| 6 | Hoist sub-block headers: one scale/min extraction per 32 (or 256) elements instead of per element (`dequantize.cuh` `get_scale_min_k4`, `dequantize_iq4_xs`) | `src/kernels/quant_types.h` `block_element` used by `quant_gemv.cu` | exact-math; removes div/mod + fp16 header conversion per element | open |
| 7 | Vectorized 16-byte loads of quant blocks (`ggml_cuda_memcpy_1`, `int4` in fattn/mmvq) | KV codec in `indexer.cu`, `quant_gemv.cu` | fewer load instructions; exact | open |
| 8 | Fuse gate/up + GLU into one mat-vec (`fusion.cu` `ggml_cuda_mul_mat_q_fusion_matches`) | `moe`/`moe_prefill` expert gate+up | one weight pass instead of two | open |
| 9 | Warp-level MoE top-k with fused softmax + normalize (`topk-moe.cu`) | `router`/top-k in `cuda_layer_ops.cu` | small; removes the separate normalize | open |
| 10 | CUDA graph capture of the decode step (`graph.cuh`) | executor decode loop | removes launch overhead but needs the per-token indexer host sync gone first | blocked |
| 11 | Device-side top-k for the indexer so selection never round-trips to the host | `CudaLayerOps::select_blocks` (`cuda_layer_ops.cu:1539`) | removes one `cudaStreamSynchronize` per QSA layer per token | open |
| 12 | Indexer pooling with hoisted row headers and vector loads (`lightning-indexer.cu` does tile-wise MMA scoring) | `indexer.cu` `indexer_pool_kernel` | pool work is O(n_blocks) per token per layer; 2-4x on that kernel | open |
| 13 | Mapped-host KV: batch the fetch and use vector copies (`staged_fetch.cu` already does uint4) | `staged_fetch.cu`, prefetcher | 32K host-tier latency | partly done |

Not applicable on Volta: `cp.async` pipelines, TMA/mbarrier staging, int8
tensor-core MMQ, bf16/fp8 MMA, `__grid_constant__` clusters. fp16 `wmma`
applies but the engine's numerics are fp32 throughout.
