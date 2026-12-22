#!/usr/bin/env python3
"""Applies the two-tier correctness policy to a compare.py report.

Reads the JSON written by ``compare.py --report`` and enforces, per
``tools/harness/gate_policy.md``:

- ``--suite smoke``: aggregate top-1 >= 0.5652 (the exact-order floor).
- ``--suite long``: per teacher-forced entry top-1 >= 0.95, plus a paired
  per-position comparison against the V100 oracle: a one-sided exact sign
  test on the KL and on the top-k overlap (fail when the candidate is worse
  at significantly more positions, alpha 0.05), and a gross-error cap on the
  total KL (2x the oracle's). Free-running entries are informational only:
  their greedy streams are chaotic under any perturbation.

The oracle's per-position values come from the reports under
``tools/harness/reports/oracle``, so no threshold is a hand-copied number.

Exit status is non-zero when a gate fails or when no teacher-forced entry was
compared. Missing entries (not run in this invocation) are reported but only
fail with ``--require-all``.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

SMOKE_TOP1_FLOOR = 568 / 1005  # 0.565174: the exact-order engine's best measured
# value (Round 10), 56.52%. The exact ratio, not the rounded percentage: the
# baseline build scores exactly this, and a rounded-up 0.5652 fails it.

LONG_TOP1_FLOOR = 0.95

ORACLE_DIR = Path(__file__).resolve().parent / "oracle"

# Paired per-position test against the oracle. The test controls the false
# rejection rate at PAIRED_ALPHA by construction, whatever the entry length:
# under the null (candidate exchangeable with the oracle) the sign test
# rejects with probability <= alpha. That is the property the old
# "mean KL <= the oracle's own mean" rule lacked - it rejected a correct
# candidate with probability ~1/2, and long-needle-32k has only 8 tokens.
PAIRED_ALPHA = 0.05
KL_TIE_EPSILON = 1e-3      # per-position KL below this is indistinguishable on both sides
OVERLAP_TIE_EPSILON = 1e-9
KL_SUM_RATIO_CAP = 2.0     # gross-error cap: total KL against 2x the oracle's


def check_smoke(report: dict) -> list[str]:
    failures = []
    top1 = report.get("top1_match")
    if top1 is None:
        return ["smoke: no tokens compared"]
    if top1 < SMOKE_TOP1_FLOOR:
        failures.append(f"smoke: top-1 {top1:.4f} < floor {SMOKE_TOP1_FLOOR:.4f}")
    return failures


def _mean(values: list[float | None]) -> float:
    present = [value for value in values if value is not None]
    return statistics.fmean(present) if present else math.nan


def sign_test(candidate: list[float], oracle: list[float],
              tie_epsilon: float, lower_is_better: bool) -> dict:
    """One-sided exact sign test on paired values.

    Counts the positions where the candidate is worse than the oracle; ties
    (|difference| <= tie_epsilon) are dropped, which is the conservative
    choice: it shrinks the sample instead of inflating the evidence.
    """
    worse = better = tied = 0
    for mine, theirs in zip(candidate, oracle):
        if mine is None or theirs is None:
            continue
        delta = (mine - theirs) if lower_is_better else (theirs - mine)
        if abs(delta) <= tie_epsilon:
            tied += 1
        elif delta > 0:
            worse += 1
        else:
            better += 1
    effective = worse + better
    tail = sum(math.comb(effective, k) for k in range(worse, effective + 1))
    p_value = tail / 2 ** effective if effective else 1.0
    return {"worse": worse, "better": better, "tied": tied, "p_value": p_value}


def load_oracle(entry_id: str) -> dict | None:
    path = ORACLE_DIR / f"v100_{entry_id}_report.json"
    if not path.is_file():
        return None
    for entry in json.loads(path.read_text(encoding="utf-8")).get("per_entry", []):
        if entry.get("id") == entry_id and entry.get("status") == "compared":
            return entry
    return None


def check_long(report: dict) -> list[str]:
    failures = []
    teacher_forced = 0
    for entry in report.get("per_entry", []):
        entry_id = entry.get("id")
        if entry.get("status") != "compared":
            continue
        top1 = entry.get("top1_match")
        kl = entry.get("kl")
        overlap = entry.get("topk_overlap")
        if not entry.get("teacher_forced"):
            print(f"info {entry_id}: free-running stream top-1 "
                  f"{'n/a' if top1 is None else f'{top1:.4f}'}, KL "
                  f"{'n/a' if kl is None else f'{kl:.4f}'} (not gated)")
            continue
        teacher_forced += 1
        if top1 is None or top1 < LONG_TOP1_FLOOR:
            failures.append(
                f"{entry_id}: top-1 {top1 if top1 is None else f'{top1:.4f}'} "
                f"< floor {LONG_TOP1_FLOOR:.2f}")

        oracle = load_oracle(entry_id)
        if oracle is None:
            failures.append(
                f"{entry_id}: no oracle report (expected "
                f"{ORACLE_DIR / f'v100_{entry_id}_report.json'})")
            continue
        positions = entry.get("per_position") or {}
        oracle_positions = oracle.get("per_position") or {}
        candidate_kl = positions.get("kl") or []
        oracle_kl = oracle_positions.get("kl") or []
        candidate_overlap = positions.get("topk_overlap") or []
        oracle_overlap = oracle_positions.get("topk_overlap") or []
        if not candidate_kl or not oracle_kl:
            failures.append(f"{entry_id}: no per-position KL to compare with the oracle")
            continue
        if len(candidate_kl) != len(oracle_kl):
            failures.append(
                f"{entry_id}: {len(candidate_kl)} positions vs the oracle's "
                f"{len(oracle_kl)}; the entry changed, re-measure the oracle")
            continue

        kl_test = sign_test(candidate_kl, oracle_kl, KL_TIE_EPSILON, lower_is_better=True)
        oracle_sum = math.fsum(value for value in oracle_kl if value is not None)
        candidate_sum = math.fsum(value for value in candidate_kl if value is not None)
        ratio = candidate_sum / oracle_sum if oracle_sum else math.inf
        print(f"info {entry_id}: KL mean {_mean(candidate_kl):.4f} "
              f"(oracle {_mean(oracle_kl):.4f}), "
              f"positions worse/better/tied {kl_test['worse']}/{kl_test['better']}/{kl_test['tied']}, "
              f"sign-test p {kl_test['p_value']:.4f}, "
              f"total-KL ratio {ratio:.2f} of cap {KL_SUM_RATIO_CAP:.1f}")
        if kl_test["p_value"] < PAIRED_ALPHA:
            failures.append(
                f"{entry_id}: KL worse than the oracle at {kl_test['worse']} of "
                f"{kl_test['worse'] + kl_test['better']} positions "
                f"(sign-test p {kl_test['p_value']:.4f} < {PAIRED_ALPHA})")
        if ratio > KL_SUM_RATIO_CAP:
            failures.append(
                f"{entry_id}: total KL {ratio:.2f}x the oracle's > cap "
                f"{KL_SUM_RATIO_CAP:.1f}")

        if candidate_overlap and oracle_overlap and len(candidate_overlap) == len(oracle_overlap):
            overlap_test = sign_test(candidate_overlap, oracle_overlap,
                                     OVERLAP_TIE_EPSILON, lower_is_better=False)
            print(f"info {entry_id}: overlap mean {_mean(candidate_overlap):.4f} "
                  f"(oracle {_mean(oracle_overlap):.4f}), "
                  f"positions worse/better/tied "
                  f"{overlap_test['worse']}/{overlap_test['better']}/{overlap_test['tied']}, "
                  f"sign-test p {overlap_test['p_value']:.4f}")
            if overlap_test["p_value"] < PAIRED_ALPHA:
                failures.append(
                    f"{entry_id}: overlap below the oracle at "
                    f"{overlap_test['worse']} of "
                    f"{overlap_test['worse'] + overlap_test['better']} positions "
                    f"(sign-test p {overlap_test['p_value']:.4f} < {PAIRED_ALPHA})")
        else:
            failures.append(f"{entry_id}: no per-position overlap to compare with the oracle")
    if teacher_forced == 0:
        failures.append("long: no teacher-forced entry compared")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", choices=("smoke", "long"), required=True)
    parser.add_argument("--report", type=Path, required=True,
                        help="JSON report written by compare.py --report")
    parser.add_argument("--require-all", action="store_true",
                        help="fail when a long entry is missing from the report")
    args = parser.parse_args(argv)

    report = json.loads(args.report.read_text(encoding="utf-8"))
    failures = check_smoke(report) if args.suite == "smoke" else check_long(report)

    if args.require_all and args.suite == "long":
        for entry in report.get("per_entry", []):
            if entry.get("status") != "compared":
                failures.append(f"{entry.get('id')}: missing")
            elif not entry.get("teacher_forced"):
                failures.append(f"{entry.get('id')}: not teacher-forced")

    for entry in report.get("per_entry", []):
        if entry.get("status") != "compared":
            print(f"note: {entry.get('id')}: {entry.get('status')}")

    if failures:
        for failure in failures:
            print(f"FAIL {failure}")
        return 1
    print(f"PASS {args.suite} gate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
