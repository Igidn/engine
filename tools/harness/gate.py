#!/usr/bin/env python3
"""Applies the two-tier correctness policy to a compare.py report.

Reads the JSON written by ``compare.py --report`` and enforces, per
``tools/harness/gate_policy.md``:

- ``--suite smoke``: aggregate top-1 >= 0.5652 (the exact-order floor).
- ``--suite long``: per entry top-1 >= 0.95 and KL mean <= the V100 oracle
  threshold for that entry.

Exit status is non-zero when a gate fails or when no entry was compared.
Missing entries (not run in this invocation) are reported but only fail with
``--require-all``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SMOKE_TOP1_FLOOR = 568 / 1005  # 0.565174: the exact-order engine's best measured
# value (Round 10), 56.52%. The exact ratio, not the rounded percentage: the
# baseline build scores exactly this, and a rounded-up 0.5652 fails it.

# KL mean budget per long entry: the measured llama.cpp-on-V100 deviation from
# the T4 capture (tools/harness/v100_reference.cpp). Update together with the
# table in gate_policy.md when the oracle is re-measured.
LONG_KL_BUDGET = {
    "long-needle-8k": 0.43,
    "long-chat-recall": 0.01,
    "long-needle-32k": 0.48,
}
LONG_TOP1_FLOOR = 0.95


def check_smoke(report: dict) -> list[str]:
    failures = []
    top1 = report.get("top1_match")
    if top1 is None:
        return ["smoke: no tokens compared"]
    if top1 < SMOKE_TOP1_FLOOR:
        failures.append(f"smoke: top-1 {top1:.4f} < floor {SMOKE_TOP1_FLOOR:.4f}")
    return failures


def check_long(report: dict) -> list[str]:
    failures = []
    compared = 0
    for entry in report.get("per_entry", []):
        entry_id = entry.get("id")
        if entry.get("status") != "compared":
            continue
        compared += 1
        top1 = entry.get("top1_match")
        kl = entry.get("kl")
        if top1 is None or top1 < LONG_TOP1_FLOOR:
            failures.append(
                f"{entry_id}: top-1 {top1 if top1 is None else f'{top1:.4f}'} "
                f"< floor {LONG_TOP1_FLOOR:.2f}")
        budget = LONG_KL_BUDGET.get(entry_id)
        if budget is None:
            failures.append(f"{entry_id}: no KL budget documented for this entry")
        elif kl is None or kl > budget:
            failures.append(
                f"{entry_id}: KL mean {kl if kl is None else f'{kl:.4f}'} > budget {budget:.2f}")
    if compared == 0:
        failures.append("long: no entry compared")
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
