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
| 2 | Online softmax: one pass over KV, rescale V accumulators by `exp(max_old - max_new)` (`fattn-vec.cuh:289-...`) | same kernel | removes the second KV pass; changes rounding | **done** (`583a360`): the score pass runs in up to 16 blocks per head; the max/exp/sum/normalize and value pass stay in one block per head in the original order. 2K prefill wall 154.6→115.4 s (1.34x), TTFT 23.7→19.8 s. A fully split version with an `exp(max_g - max)` combine was 1.48x but flipped the long-context golden entries (8k 1/48, 32k 0/8) and was replaced |
| 3 | half2 V accumulation with `__hfma2` (`V_DOT2_F32_F16` in `fattn-vec.cuh`) | same kernel | 2 FMA/instruction in the V phase | **tried** (Round 13, reverted): `__hfma2` over dimension pairs measured 2K decode 26.1→24.3 tok/s and TTFT 19.7→21.5 s. The fp32 V scratch is still loaded and converted per element, and only half the threads stay active. Tier S |
| 4 | Query-token tiling: `ncols` query columns per block share the KV tile (`fattn-vec.cuh`, `fattn-tile.cu`) | `qsa_layer_prefill` calls the attention op once per token; a tiled kernel would share KV across the chunk | limited here: each query token has its own top-512 selection, so KV is not shared across query tokens unless the union is gathered and masked | open (design-dependent) |
| 5 | Quantize the activation to q8_1 once and use `__dp4a` on 8-bit weights (`vecdotq.cuh` `vec_dot_*_q8_1`, `quantize_q8_1`) | `src/kernels/quant_gemv.cu` `matvec_kernel`, `src/kernels/quant_matmul.cu` | GEMV dequant chain → integer dot; 2-4x plausible on decode | open: Tier S. The decode bottleneck is the expert stacks (IQ2_XXS gate/up, IQ2_XS down), so a real win needs q8_1 activations plus integer dots for grid-codebook types, not only the simple block formats. Gate in `gate_policy.md` |
| 6 | Hoist sub-block headers: one scale/min extraction per 32 (or 256) elements instead of per element (`dequantize.cuh` `get_scale_min_k4`, `dequantize_iq4_xs`) | `src/kernels/quant_types.h` `block_element` used by `quant_gemv.cu` | exact-math; removes div/mod + fp16 header conversion per element | **partly done** (`26c6b5a`): the GEMV and MoE-row loops keep the exact element order but give each thread a fixed in-block offset, so the index math is loop-invariant (TPOT 47→41 ms, output byte-identical). The per-block scale/min load itself is still per element |
| 7 | Vectorized 16-byte loads of quant blocks (`ggml_cuda_memcpy_1`, `int4` in fattn/mmvq) | KV codec in `indexer.cu`, `quant_gemv.cu` | fewer load instructions; exact | open, **gate-blocked**: 16-byte loads need a thread to own a contiguous 32-element chunk, which reorders the sum. The chunked GEMV (`74ae992`, reverted in `34b57ce`) lost decode speed (TPOT 64 ms) and one golden token (56.42% < the 56.52% floor). Round 13 alignment check: block strides (Q4_0 18 B, Q8_0 34 B, IQ2_XXS 66 B, IQ4_XS 136 B) leave `qs` two-byte aligned, so vector loads also need a row-layout change |
| 8 | Fuse gate/up + GLU into one mat-vec (`fusion.cu` `ggml_cuda_mul_mat_q_fusion_matches`) | `moe`/`moe_prefill` expert gate+up | one weight pass instead of two | **done** (`94acc65`, `4bf55c4`): when gate and up share a type (both IQ2_XXS here) one block computes both row dots and writes `silu(gate) * up`. Smoke output byte-identical. Grouped prefill 2K TTFT 19.75→18.67 s (-5.4%); decode unchanged within noise (26.12→26.11 tok/s) |
| 9 | Warp-level MoE top-k with fused softmax + normalize (`topk-moe.cu`) | `router`/top-k in `cuda_layer_ops.cu` | small; removes the separate normalize | open (`moe_router_batch_kernel` already normalizes at the end; the remaining win is the serial slot loop) |
| 10 | CUDA graph capture of the decode step (`graph.cuh`) | executor decode loop | removes launch overhead but needs the per-token indexer host sync gone first | blocked |
| 11 | Device-side top-k for the indexer so selection never round-trips to the host | `CudaLayerOps::select_blocks` (`cuda_layer_ops.cu:1539`) | removes one `cudaStreamSynchronize` per QSA layer per token | open: the sync is consumed by the prefetcher's working-set pin, which takes block ids on the host, so a device top-k alone would only remove the host sort |
| 12 | Indexer pooling with hoisted row headers and vector loads (`lightning-indexer.cu` does tile-wise MMA scoring) | `indexer.cu` `indexer_pool_kernel` | pool work is O(n_blocks) per token per layer; 2-4x on that kernel | **done** (`88a1c42` + `55197d4`): member rows resolved once per block, and pooled keys cached per layer/sequence (invalidated on pool growth) so each block is pooled once instead of once per token. 8K API decode 19.6→23.3 tok/s (+19%), TPOT 51→43 ms; smoke and long-needle-8k output byte-identical |
| 13 | Mapped-host KV: batch the fetch and use vector copies (`staged_fetch.cu` already does uint4) | `staged_fetch.cu`, prefetcher | 32K host-tier latency | partly done |
| 14 | fp16 `wmma` m16n16k16 tensor-core matmul over a dequantized fp16 shared tile (`mma.cuh`, `mma-tensor.cuh`) | `src/kernels/quant_matmul.cu` | FMA work → tensor cores; weight dequant amortized over 128 tokens | **gate-failed** (`ee5ed12`, reverted `de1aaec`): isolated matmul 2.0-2.4x, smoke unchanged, but long-needle-8k dropped to 1/48 (KL 25.1) → Tier S fail. The fp16 operand error (2.6e-4 relative, uniform across real tensors) is enough to flip that knife-edge entry |

Not applicable on Volta: `cp.async` pipelines, TMA/mbarrier staging, int8
tensor-core MMQ, bf16/fp8 MMA, `__grid_constant__` clusters. fp16 `wmma` is
supported and was tried (#14): it is fast but its fp16 operand rounding fails
the long-context gate.
