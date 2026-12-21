# Correctness gate policy for V100 kernel changes

Every kernel change on `v100-implementation` is classified into one of two
tiers before it is measured. The tier decides what "correct" means; the perf
A/B decides whether it is kept.

## Why two tiers

The golden dataset (`tools/golden/dataset`) was captured on a **T4** with
llama.cpp b13122 (q8_0 KV, flash attention on). The target is a **V100**
(sm70), and the engine's kernels are not llama.cpp's: a change that reorders a
floating-point sum can flip a greedy token without being wrong, because the
next-token distribution of these long-context entries is knife-edge. The
engine's exact-order build already sits at KL mean 0.108 / median 0.00027 on
`long-needle-8k`, and a fully split (online-softmax) attention - correct to
1e-8 against its own reference - flipped that entry from 48/48 to 1/48.

Bit-exactness against the T4 capture is therefore the right gate only for
changes that are *order-preserving*. For everything else it would reject
correct kernels, so those changes get a statistical gate instead.

## The V100 oracle (measured noise floor)

`tools/harness/v100_reference.cpp` runs llama.cpp **on the V100** with the
golden's own prompt token ids and continuation, q8_0 KV and flash attention,
and writes the same top-k log-probability stream the engine writes. Comparing
it to the T4-captured golden measures how far a *correct* llama.cpp V100 build
lands from the capture - the cross-GPU noise floor:

| entry | llama.cpp V100 vs T4 golden | engine (exact build) vs T4 golden |
|---|---|---|
| long-needle-8k | 47/48 top-1 (97.9%), KL mean 0.4276, median 0.00035 | 48/48, KL mean 0.108 |
| long-chat-recall | 20/20, KL mean 0.0070 | 20/20, KL mean 0.0002 |
| long-needle-32k | 8/8, KL mean 0.4793 | 8/8, KL mean 0.358 |

llama.cpp's own V100 kernels are *further* from the capture than the engine is
on all three entries, and flip a token on 8K. That is the empirical case for
not treating the capture as bit-exact truth: the engine has been measured to
be at least as accurate as ggml's CUDA kernels (its host reference is an exact
float64 dot, while ggml's CUDA dot products deviate 0.2-3% on the same rows).

## Tier E - exact gate (order-preserving changes)

*Definition*: for every output element the sequence of visited inputs, their
order and every rounding operation are unchanged. Examples: hoisting
loop-invariant index math, resolving a row pointer once per block, caching a
value that would be recomputed identically, parallelizing across independent
outputs, exact hardware conversions.

*Gate* - all three must hold:

1. Device test: kernel output **bitwise equal** to the host reference
   (`memcmp`, no tolerance). Existing examples:
   `tests/kernels/test_sparse_attention_paged_device.cu`,
   `tests/kernels/test_quant_matmul.cu`.
2. Golden: the engine output JSONL is **byte-identical** to the pre-change
   build for the smoke suite and all three long entries.
3. Perf: a same-machine A/B shows no regression; an improvement is committed
   with its number.

## Tier S - statistical gate (order-changing changes)

*Definition*: the change reorders a summation, changes an accumulator's
precision or quantizes an intermediate. Examples: half2 V accumulation,
split reductions with an online-softmax combine, chunked GEMV, dp4a with q8_1
activations, vector loads that give a thread a contiguous chunk.

*Gate* - all four must hold:

1. Device test against the host reference with the tolerance documented in
   the commit: max relative element error <= 2^-20 for fp32 reordering,
   <= 1e-2 for a fp16 accumulator. The error must shrink when the reference is
   evaluated in double, i.e. it is rounding, not a logic error.
2. Smoke: top-1 >= **0.5652**. That floor is the exact-order engine's best
   measured value (Round 10, 56.52%); a statistical change may not fall below
   it. Smoke KL is reported but not gated (its mean is dominated by near-tie
   entries; the median is the useful number).
3. Long entries, per entry: top-1 >= **95%** and KL mean <= the V100 oracle's
   own KL against the capture:

   | entry | KL mean threshold | basis |
   |---|---:|---|
   | long-needle-8k | 0.43 | llama.cpp V100 vs T4 golden, measured above |
   | long-chat-recall | 0.01 | same |
   | long-needle-32k | 0.48 | same |

   In words: a V100 kernel change may not be further from the T4 capture than
   llama.cpp itself is on the same V100. If a future oracle run changes these
   numbers, the table moves with it; the numbers are recorded, not guessed.
4. Perf: a same-machine A/B shows an improvement worth keeping.

## Running the gates

```
# smoke (all 12 entries, one process)
engine ... --golden tools/golden/dataset --golden-suite smoke_chat \
  --golden-suite smoke_raw --output out_smoke.jsonl
python3 tools/harness/compare.py --golden tools/golden/dataset \
  --engine out_smoke.jsonl --report smoke_report.json
python3 tools/harness/gate.py --suite smoke --report smoke_report.json

# one long entry per process (32K needs the mapped host tier)
engine ... --golden tools/golden/dataset --golden-suite long_context \
  --golden-entry long-needle-8k --output out_8k.jsonl
python3 tools/harness/compare.py --golden tools/golden/dataset \
  --engine out_8k.jsonl --report long8k_report.json
python3 tools/harness/gate.py --suite long --report long8k_report.json
```

A Tier-S change that fails the statistical gate is reverted (see `34b57ce`,
the chunked GEMV), not tuned until it passes by accident.
