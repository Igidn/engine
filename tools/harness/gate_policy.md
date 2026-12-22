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
| long-needle-8k | 47/48 top-1 (97.9%), KL mean 0.4276, median 0.00035, overlap 0.779167 | 48/48, KL mean 0.108, overlap 0.791667 |
| long-chat-recall | 20/20, KL mean 0.0070, overlap 0.9075 | 20/20, KL mean 0.0002, overlap 0.925 |
| long-needle-32k | 8/8, KL mean 0.4793, overlap 0.725 | 8/8, KL mean 0.358, overlap 0.74375 |

llama.cpp's own V100 kernels are *further* from the capture than the engine is
on all three entries, and flip a token on 8K. That is the empirical case for
not treating the capture as bit-exact truth: the engine has been measured to
be at least as accurate as ggml's CUDA kernels (its host reference is an exact
float64 dot, while ggml's CUDA dot products deviate 0.2-3% on the same rows).

The oracle's per-position values reach `gate.py` through the reports committed
under `tools/harness/oracle` (`v100_<entry>_report.json`), not through
hand-copied thresholds - no number in the gate can drift from the measurement.
Regenerate them after a new oracle run with:

```
python3 tools/harness/compare.py --golden tools/golden/dataset \
  --engine tools/harness/oracle/v100_<entry>.jsonl \
  --report tools/harness/oracle/v100_<entry>_report.json --allow-missing
```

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
3. Long entries, per entry, **teacher-forced**: top-1 >= **95%**, plus a
   **paired per-position comparison against the V100 oracle** (the same rule
   for every entry):

   - *Sign test on KL*: pair the candidate's per-position KL with the
     oracle's at the same position, drop ties (|difference| <= 1e-3), and
     count the positions where the candidate is worse. Fail when the
     one-sided exact binomial p-value is below **0.05**.
   - *Gross-error cap*: fail when the candidate's total KL exceeds **2x**
     the oracle's.
   - *Sign test on top-k overlap*: the same test with "worse" meaning lower
     overlap (ties at 1e-9).

   In words: a V100 kernel change may not be demonstrably further from the
   T4 capture than llama.cpp itself is on the same V100. The oracle's own
   values score p = 1.0 on both tests and a total-KL ratio of 1.0 against
   the 2.0 cap - the maximum margin the test can give.

4. Perf: a same-machine A/B shows an improvement worth keeping.

### Why the mean-KL budget was replaced (Round 16)

The old rule was "per-entry KL mean <= the oracle's measured KL mean" (0.43
/ 0.01 / 0.48). Its flaw is structural, not a matter of sample size: the
budget *is* the oracle's own point estimate, so under the null a correct
candidate lands above it with probability ~1/2. The gate was a coin flip by
construction, and longer entries only sharpen the coin.

`long-needle-32k` makes this concrete: the golden entry ends at eos after 8
tokens (the sample cannot be extended without recapturing the golden), and
its per-position KL spans five orders of magnitude (1e-5 to 2.0) - three
positions carry essentially all of the mean. The oracle itself measured
0.4793 against the 0.48 budget, and two candidates with byte-identical
output (the fp16 tensor-core matmul and the split value pass) were rejected
by it while their per-position profile was better than the oracle's at as
many positions as it was worse.

The paired test uses what the entry does have: each position is compared
against the oracle at the *same* position, so the capture's own near-tie at
that position cancels out. A sign test is used rather than Wilcoxon
signed-rank or a paired t-test because the *magnitudes* of per-position KL
are not comparable across positions - a rank or sum statistic is dominated
by the one position where both implementations diverge most, which is
exactly the position that carries no information about which one is
closer. With 8 pairs the smallest attainable p-value is 1/256 (all eight
worse); 7/8 scores 0.035 and fails, 6/8 scores 0.145 and passes. That is
the honest power of 8 samples: the entry can only support a gross-error
check, and the 48-token and 20-token entries carry the statistical weight.
The 2x cap on the total KL supplies the magnitude bound the sign test
lacks - a candidate that trades one catastrophic position for several tiny
improvements is rejected on the total even when its sign count is balanced.

By construction the test rejects a correct candidate with probability
<= 0.05 (exact binomial), whatever the entry length. `test_gate.py` pins
both directions: the oracle's own profile passes, a balanced difference
passes, a systematically or grossly worse one fails, and the overlap and
top-1 rules fail when they should.


### Why teacher-forced, not the free-running stream

A free-running greedy stream is chaotic on these entries: the next-token
distribution is frequently a near tie, so a perturbation of any size (1e-8
from a split attention, 2.6e-4 from fp16 tensor-core operands, or a KV dtype
mismatch) can flip one early token. Every later position is then evaluated
against a different context and the stream diverges completely - the measured
KL jumps to 20-25 even for kernels that match their own reference to 1e-8.
That number measures the entry's chaos, not the change's accuracy.

Teacher forcing (`engine --golden ... --teacher-forced`) feeds the golden
continuation token by token and records, at every position, the logits that
predicted it. Every compared position therefore has the same context as the
capture, so top-1, KL and top-k overlap are stable under summation-order
changes and directly attributable to the kernel. The engine output's
`token_id` at each position is the model's own argmax given the golden prefix,
so top-1 still measures prediction accuracy.

The free-running stream is still captured and reported - it is the only check
that exercises the whole autoregressive loop - but it is **informational**
(`gate.py` prints it and never fails on it). A teacher-forced report is
required: a long-suite invocation with no teacher-forced entry fails.

## Running the gates

```
# smoke (all 12 entries, one process)
engine ... --golden tools/golden/dataset --golden-suite smoke_chat \
  --golden-suite smoke_raw --output out_smoke.jsonl
python3 tools/harness/compare.py --golden tools/golden/dataset \
  --engine out_smoke.jsonl --report smoke_report.json
python3 tools/harness/gate.py --suite smoke --report smoke_report.json

# one long entry per process (32K needs the mapped host tier), teacher-forced
engine ... --golden tools/golden/dataset --golden-suite long_context \
  --golden-entry long-needle-8k --teacher-forced --output out_8k_tf.jsonl
python3 tools/harness/compare.py --golden tools/golden/dataset \
  --engine out_8k_tf.jsonl --report long8k_tf_report.json
python3 tools/harness/gate.py --suite long --report long8k_tf_report.json

# the free-running stream on the same build: informational only
engine ... --golden tools/golden/dataset --golden-suite long_context \
  --golden-entry long-needle-8k --output out_8k.jsonl
python3 tools/harness/compare.py --golden tools/golden/dataset \
  --engine out_8k.jsonl --report long8k_report.json
python3 tools/harness/gate.py --suite long --report long8k_report.json
```

`gate.py`'s own tests: `python3 tools/harness/test_gate.py`.

A Tier-S change that fails the statistical gate is reverted (see `34b57ce`,
the chunked GEMV), not tuned until it passes by accident.
