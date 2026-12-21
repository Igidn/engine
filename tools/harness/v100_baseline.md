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

## Round 10: chunked prefill, grouped experts, parallel router

Prefill was token-serial: every matvec re-read the whole weight matrix for
one token. A chunk now runs its dense projections as batched matmuls while
the stateful stages stay serial:

- **Batched matmul** (`src/kernels/quant_matmul.cu`): `Y[t][r] = sum_c
  X[t][c] * W[r][c]`. One 64x64 output tile per block, a 4x4 register tile
  per thread, K step of 32. A weight tile is dequantized once and reused
  across 64 tokens, so weight bytes are read once per token tile instead of
  once per token. A CUDA test compares every row/token tail against the
  per-token GEMV.
- **Chunked prefill** (`gdn_layer_prefill`, `qsa_layer_prefill`, `moe_prefill`
  in `cuda_layer_ops.cu`): the dense projections of a chunk (hyper-connection
  mixers, GDN qkv/z and out, QSA q/k/v/indexer/out, PLE key/value, MoE router
  and shared expert) run as matmuls over one arena of per-token slices. GDN
  convolution/delta, KV append, indexer selection and sparse attention stay
  token-serial; decode keeps the scalar path unchanged. Chunks below 16
  tokens stay on the GEMV path.
- **Grouped routed experts**: a chunk's top-k assignments are bucketed by
  expert on the device (count, prefix sum, atomic scatter) and one block per
  (expert, row) serves the whole bucket, so a weight row is dequantized once
  per eight assignments instead of once per assignment.
- **Block-parallel router**: one block per token, one thread per expert, a
  paired (value, index) reduction with the lowest index winning ties.
- **Paged attention**: 256 threads per block instead of 128 (measured 17%
  faster at 2K; 512 measured the same as 256).
- The fused qkv projection wrote `value_dim` past its buffer (the gate half
  silently aliased the next arena buffer); the buffer now covers qkv+gate and
  the gate half is its tail.

CLI wall time for a 2K/8K-token prefill plus one token, same prompt and
method, including the ~6.3 s model load:

| metric | Round 9 | Round 10 |
|---|---:|---:|
| 2K prefill+1, wall (s) | 122.0 | 43.4 |
| 8K prefill+1, wall (s) | 501.5 | 223.3 |
| decode at 2K, tok/s | 16.4 (fp32 KV) | 19.9 (q8_0 KV) |

Decode is the 64-step delta between two runs (max-new-tokens 1 and 65) on the
same 2K prompt. The 16.4 figure is the Round 7 fp32-KV number; Round 9 moved
the KV cache to q8_0, whose dequantization sits in the attention inner loop.
This round's decode-side changes are the 256-thread attention block and the
parallel router/rmsnorm.

Golden gate, q8_0 KV (smoke in one process, long entries one process each):

| suite | Round 9 | Round 10 |
|---|---|---|
| smoke (12 entries, 1005 tokens) | 56.32% top-1, KL 10.25 | **56.52%**, KL 10.29 (median 0.0143) |
| long-needle-8k | 48/48 | **48/48**, KL 0.078 |
| long-needle-32k | 8/8 | **8/8**, KL 0.358 |
| long-chat-recall | 20/20 | **20/20**, KL 0.0002 |

q4_0 KV gate (previously unit-tested only): smoke **53.57% top-1**, KL 11.22
(median 0.0304) over 980 tokens - the recorded floor for q4_0 runs. The long
suite is not gated for q4_0.

Memory budget: `bytes_per_token` is now this engine's geometry, 12,800 B
(q8_0) / 7,040 B (q4_0) per token across the 10 QSA layers - 36 whole
32-element blocks per row for k, v and the indexer key (1,224 / 648 B) plus
the 56 B of per-row tail padding to the 4 KiB transport unit. The old
10,880/5,440 figures were llama.cpp's K+V rows and over-estimated logical
capacity by 17-29%. At the defaults the GPU pool is 1.5625 GiB, the VRAM
reserve 2,821 MiB, and the 20 GiB host pool holds 1,677,721 tokens.

## Notes

- Prefill runs as a chunked pipeline since Round 10: dense projections as
  batched matmuls, routed experts grouped by expert, and only the stateful
  stages token-serial. Against llama.cpp's pp 1824 tok/s the engine now
  processes roughly 55 tok/s at 2K and 38 tok/s at 8K. The remaining gap is
  sparse attention (~60% of prefill GPU time), which is still one block per
  query head and one query token at a time.
- nsys profile (2K prefill, Round 10): paged attention 60%, GDN delta 7.5%,
  grouped MoE row/down ~22%, batched matmuls ~10%, l2norm/head norms ~2%.
  `ncu` is unavailable on this host (no permission to GPU performance
  counters), so kernel-level stall attribution is open.
- Remaining decode opportunities: GEMV inner-loop dequant cost (per-element
  block header/table work: IQ4_XS recomputes its sub-block scale and the fp16
  header conversion for every element), attention re-reads KV per query head
  (8x redundant per KV head), attention softmax.

## Round 11: KV decode sharing, llama.cpp survey

The paged attention kernel decoded the same KV rows once per query head: 16
query heads over 2 KV heads meant every K and V element was codec-read and
header-worked eight times. `gather_selected_kv_kernel` now decodes each
attended token's K and V slices once per KV head into a dense scratch buffer
(`attn_scratch_`, `2 * kv_heads * 2,052 * head_dim` floats), and the attention
kernel reads plain floats. The gather is tiled eight tokens per block (one
block per token was thousands of tiny launches per layer). The per-head
serial dot and the per-dim value accumulation keep their original order, so
the smoke output is byte-identical to Round 10; the 8K prefill A/B below is
back-to-back on the same prompt and flags (old `c466848` vs new `ac0353c`
binaries, `--host-pool-bytes 2GiB`, wall including the model load; the 2K pair
comes from separate runs and is noisier):

| workload | before | after | speedup |
|---|---:|---:|---:|
| 2K prefill + 1 token | 58.9 s | 35.1 s | 1.68x |
| 8K prefill + 1 token | 250.6 s | 122.6 s | 2.04x |
| smoke suite (12 entries, 1,005 tokens) | 1:40.1 | 1:16.2 | 1.31x |
| API 2K TTFT / decode | 37.7 s / 14.5 tok/s | 23.7 s / 18.9 tok/s | 1.59x / 1.30x |

The smoke gate is unchanged: 56.52% top-1, KL 10.29 (median 0.0143) - the
output JSONL is identical entry by entry. Long-context gate on the same
build (`--host-pool-bytes 2GiB`, q8_0 KV): 76/76 top-1 over the three
entries (long-needle-8k 48/48 in 119 s, long-chat-recall 20/20 in 170 s,
long-needle-32k 8/8 in 537 s through the mapped host tier), KL mean 0.108,
median 0.00027.

`tools/harness/llamacpp_copy_list.md` surveys llama.cpp (a902b6a) for
sm70-applicable techniques and maps each to its engine target;
`tools/harness/fork_vs_copy.md` turns the numbers into a fork-or-copy
recommendation.

## Round 12: parallel score pass, exact GEMV hoist

The paged attention kernel ran one block per query head - 16 blocks on an
80-SM GPU - so its KV reads couldn't fill the machine. The score pass (one
serial dot per attended token) now runs in up to 16 blocks per head
(`kAttnSplitGroups`, `583a360`); the max/exp/sum/normalize and the value pass
stay in one block per head, in the original order, so the output is
bit-identical to the previous kernel. A new device test
(`tests/kernels/test_sparse_attention_paged_device.cu`) checks the kernel
against `paged_sparse_attn_reference` for both KV dtypes, `q_heads > kv_heads`,
partial blocks, scattered selections and a production-shaped 8K/512-block case
(max error 2e-9).

A fully split version - one block per (head, token group) with the
flash-attention `exp(max_g - max)` combine - was measured first: 2K prefill
wall 155 -> 105 s (1.48x), TTFT 23.7 -> 18.9 s, TPOT 53 -> 47 ms. It changes the
summation order, and that flipped the long-context golden entries
(long-needle-8k 1/48, long-needle-32k 0/8) even though the kernel matches its
reference to 1e-8. Both entries are knife-edge: the Round 11 build already
carries KL 0.108 mean on the 8k entry. The exact version was kept instead.

The GEMV and MoE-row loops now give each thread a fixed offset inside a quant
block, so the block-header index math is loop-invariant while the visited
elements and their accumulation order stay identical (`26c6b5a`). fp16 block
headers are widened with the hardware `cvt.f32.f16` in device code instead of
bit manipulation (`583a360`) - exact by definition. The indexer pool kernel
resolves its four member rows once per block instead of once per (dimension,
member) (`88a1c42`).

The box was heavily contended for much of this round - the same `ac0353c`
binary took 287 s for the 2K prefill that took 58.9 s in Round 11 - so every
number below is a back-to-back A/B on the same machine state.

| workload | before | after |
|---|---:|---:|
| 2K prefill + 1 token, wall (s) | 154.6 | 115.4 (1.34x) |
| API 2K TTFT p50 (s) | 23.7 | 19.8 |
| API 2K TPOT p50 (ms) | 53 | 38 |
| API 2K decode (tok/s) | 18.9 | 26.1 |
| smoke suite, wall (s) | 76.2 (Round 11 box) | 52.6-53.8 (1.4x) |

Golden gate, q8_0 KV, `--host-pool-bytes 2GiB`, on the final build: smoke
**56.52%** top-1 (0.565174), KL mean 10.29, median 0.0143 - the Round 11
values. Long entries: long-needle-8k **48/48**, KL 0.108, long-chat-recall
**20/20**, long-needle-32k **8/8**, KL 0.358. The 8K and 32K KL values are
identical to the Round 11 binary's, i.e. the output stream is reproduced
exactly.

A chunked GEMV (thread owns a contiguous 32-element chunk, header decoded once
per chunk, `int4` weight loads) was also implemented and reverted
(`34b57ce`): it reordered the sum and cost both speed (TPOT 64 ms) and one
golden token (56.42%, below the 56.52% floor). The copy list's #6/#7 notes
record this; #7's vector loads need a gate change to be viable.


## Round 13: two-tier gate policy, pooled-key cache, gate/up fusion

The long-context golden entries are knife-edge against the T4 capture (8K:
KL mean 0.108 but median 0.00027), so any summation-order change flips the
greedy stream even when the kernel matches its own reference. Round 13 defines
the policy that separates those cases in `tools/harness/gate_policy.md`:
order-preserving changes must match the host reference bitwise and reproduce
the golden output byte for byte; order-changing changes are gated on smoke
top-1 >= 56.52% and, per long entry, top-1 >= 95% and KL mean within the
measured llama.cpp-on-V100 deviation from the capture.

That V100 budget was measured, not assumed: `tools/harness/v100_reference.cpp`
runs llama.cpp on the V100 with the golden's own prompt ids and continuation
(q8_0 KV, flash attention) and emits the same top-k stream. Against the T4
golden:

| entry | llama.cpp V100 | engine (exact build) |
|---|---|---|
| long-needle-8k | 47/48, KL mean 0.4276 | 48/48, KL 0.1079 |
| long-chat-recall | 20/20, KL mean 0.0070 | 20/20, KL 0.0002 |
| long-needle-32k | 8/8, KL mean 0.4793 | 8/8, KL 0.358 |

llama.cpp's own V100 kernels are further from the capture than this engine on
all three entries and flip a token on 8K. `tools/harness/gate.py` applies the
documented thresholds to a `compare.py --report`.

Landed this round:

- **#12 pooled-key cache** (`55197d4`). `select_blocks` re-pooled every
  completed block for every token, O(n) codec work per token in decode and a
  quadratic term in prefill, although a block's pooled key does not depend on
  the query. The cache is per layer, keyed by sequence (SeqIds are never
  reused), and invalidated only when the pool is reallocated; indexer capacity
  now grows geometrically instead of reallocating every four tokens. Exact
  tier: smoke and long-needle-8k output are byte-identical to the Round 12
  binary (8K: 48/48, KL 0.107925). API at 8K: decode p50 19.564 -> 23.252
  tok/s (+18.9%), TPOT 51 -> 43 ms; TTFT 128.4 -> 131.5 s (noise; no prefill
  win claimed). At 2K: 26.138 -> 26.028 tok/s, TTFT 20.08 -> 19.73 s. Memory
  cost: pooled keys are fp32, ~6 MiB per QSA layer at 32K (~25 MiB at 128K
  with the 1.5x growth factor), against the 1.5 GiB GPU pool.
- **#8 gate/up fusion** (`94acc65`, `4bf55c4`). Gate and up share a quant
  type in this model (both IQ2_XXS), so one block computes both row dots and
  writes `silu(gate) * up`; the expressions are unchanged, so the activation
  is bit-identical (smoke byte-identical). Decode (`94acc65`): 2K decode
  26.123 -> 26.107 tok/s, TTFT 19.81 -> 19.72 s - no measurable wall-time
  win. Grouped prefill (`4bf55c4`): 2K TTFT 19.75 -> 18.67 s (-5.4%),
  aggregate 2.889 -> 3.038 tok/s, decode unchanged - the x tile is loaded
  once for both dots and the gate activation no longer round-trips.

Golden gate on the final build (`engine-r13-moepair`, q8_0 KV,
`--host-pool-bytes 2GiB`): smoke 56.52% top-1, KL 10.29 (unchanged); all
three long entries pass `gate.py` - long-needle-8k 48/48 KL 0.1079 (81.7 s),
long-chat-recall 20/20 KL 0.00655 (118.1 s), long-needle-32k 8/8 KL 0.3577
(343.1 s through the mapped host tier). The 8K and 32K streams are
byte-identical to the Round 12 binary's; the walls dropped from Round 11's
119 / 170 / 537 s. Compared directly against the V100 llama.cpp oracle, the
engine is 75/76 top-1 with KL mean 0.0982: the two implementations agree with
each other far better than either agrees with the T4 capture, which is the
cross-GPU noise the statistical gate budgets for.

Attempted and reverted:

- **#3 half2 V accumulation**. `__hfma2` over dimension pairs with an fp16
  accumulator (Tier S): 2K decode 26.116 -> 24.299 tok/s and TTFT 19.72 ->
  21.51 s. The fp32 V scratch still has to be loaded and converted per
  element, and only 128 of 256 threads stay active. Reverted.
- **Score-pass shared staging** (exact): staging each key tile through shared
  memory to coalesce the strided reads left TTFT unchanged (19.64 -> 19.82 s),
  so it was dropped rather than carried.

Still open, with the reason each is blocked:

- **#5 dp4a GEMV**: the decode bottleneck is the expert stacks - IQ2_XXS gate
  and up, IQ2_XS down - so a real win needs q8_1 activation quantization plus
  integer dots for grid-codebook types, not just the simple block formats. It
  is Tier S and is the next large item.
- **#7 vectorized block loads**: block strides (Q4_0 18 B, Q8_0 34 B, IQ2_XXS
  66 B, IQ4_XS 136 B) leave `qs` two-byte aligned, so 16-byte loads require a
  row-layout change; the contiguous thread ownership they imply is the chunked
  GEMV that measured slower (`34b57ce`).
- **#9 MoE top-k fusion**: the router already normalizes in-kernel; the
  remaining serial slot loop is a small share.
- **#11 device-side indexer top-k**: the host sync is consumed by the
  prefetcher's working-set pin, which takes block ids on the host, so a device
  top-k alone would only remove the host sort.

## Round 14: fp16 tensor-core prefill matmul (gate-failed), multi-row MoE rows

**fp16 wmma tensor-core matmul** (`ee5ed12`, reverted in `de1aaec`). The
batched prefill matmul's SIMT inner loop is shared-load bound at one FFMA per
0.5 shared floats. Volta has fp16 `mma` (m16n16k16), so the weight and
activation tiles were dequantized into fp16 shared memory and multiplied with
`nvcuda::wmma` fragments, fp32 accumulate, 64 rows x 128 tokens per block:
weight dequantization is amortized over 128 tokens instead of 64 and the FMA
work drops to tensor-core instructions. The SIMT kernel stays for chunks under
128 tokens and as the test's reference.

- Isolated kernel A/B (1024-token chunk, same buffers, `wmma_bench` on the
  V100): IQ2_XXS 1024x4096 2.21 -> 0.94 ms (2.36x), IQ2_XS 4096x1024 1.91 ->
  0.94 (2.02x), IQ4_XS 12288x4096 16.4 -> 7.42 (2.21x), Q4_K 4096x4096 6.08 ->
  2.91 (2.09x), Q8_0 1024x4096 1.79 -> 0.78 (2.29x). Below 128 tokens the
  half-empty token tile loses to SIMT, hence the threshold.
- Device test (`tests/kernels/test_quant_matmul.cu`, rewritten to compare both
  kernels with a float64 host dot, both the plain and a padded output stride):
  relative Frobenius error 2.6e-4 for the tensor-core path against 8e-7 for
  SIMT - the fp16 operand rounding, inside the Tier S 1e-2 budget.
- Real-tensor check against SIMT on the actual GGUF weights (one tensor per
  type): relative 2.0-3.0e-4 for F32, Q8_0, Q4_K, Q5_K, Q6_K, IQ3_S, IQ4_XS and
  BF16 - uniform rounding, no outliers, so the kernel has no data-dependent
  defect.
- Smoke: top-1 0.565174, KL 10.2918 - every entry identical to the previous
  build.
- **long-needle-8k: 1/48, KL mean 25.15 (was 48/48, KL 0.108) - Tier S FAIL.**
  The first generated token matches, the second flips (its logprob moved by
  1.2 nats). The entry is the known knife-edge one (Round 8/13: a 1e-8-exact
  split attention and a KV dtype mismatch flipped it the same way), so the
  failure is chaotic amplification of a 2.6e-4 perturbation, not a kernel bug.
  Per the gate policy the change was reverted rather than retried with a
  different tile. long-chat-recall passed (20/20) before the 8K failure ended
  the candidate; long-needle-32k was not run.

The smoke floor in `gate.py` was also a rounded-up copy of the baseline
(0.5652 vs 568/1005 = 0.565174), so the baseline build itself failed the gate
by 3e-5; it now uses the exact ratio (`a4bcfd2`).

**Multi-row MoE expert rows** (exact). Each block of the gate/up, fused
gate/up and down expert kernels served one output row and re-read the
activation for it; a block now serves four rows, loading each activation
value once and multiplying it into four accumulators, with the tile loops
unrolled at a constant bound so the per-token index arrays stay in registers.
Every row keeps its own element order and reduction tree, so the output is
bit-identical.

| workload | before | after |
|---|---:|---:|
| 2K prefill + 1 token, wall (s), same-session A/B pairs | 106.20 / 106.64 | 103.99 / 103.86 |
| 2K prefill + 1 token, wall (s), final build | 105.98 | 103.75 |
| smoke suite | byte-identical | byte-identical |

A first attempt that hoisted the assignment->token division into a dynamically
indexed array regressed to 112.1 s (the array spilled to local memory); the
constant-bound unroll is what keeps it in registers.
