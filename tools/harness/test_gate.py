#!/usr/bin/env python3
"""Tests for gate.py's paired per-position rule.

Run with ``python3 tools/harness/test_gate.py``. The cases pin both directions
of the gate: it must reject a candidate that is systematically or grossly
further from the capture than the oracle, and accept one whose per-position
differences are indistinguishable from the oracle's own noise.
"""

from __future__ import annotations

import json
import unittest

import gate

ENTRY = "long-needle-32k"


def oracle_positions() -> dict:
    entry = gate.load_oracle(ENTRY)
    assert entry is not None, "the committed oracle report is required"
    return entry["per_position"]


def report(kl: list[float], overlap: list[float], top1: float = 1.0,
           teacher_forced: bool = True) -> dict:
    return {"per_entry": [{
        "id": ENTRY,
        "status": "compared",
        "tokens": len(kl),
        "teacher_forced": teacher_forced,
        "top1_match": top1,
        "kl": sum(kl) / len(kl),
        "topk_overlap": sum(overlap) / len(overlap),
        "per_position": {"kl": kl, "topk_overlap": overlap},
    }]}


class SignTest(unittest.TestCase):
    def test_all_ties_is_no_evidence(self):
        result = gate.sign_test([1.0] * 8, [1.0] * 8, 1e-3, lower_is_better=True)
        self.assertEqual((result["worse"], result["better"], result["tied"]), (0, 0, 8))
        self.assertEqual(result["p_value"], 1.0)

    def test_eight_of_eight_worse_is_the_smallest_p(self):
        result = gate.sign_test([2.0] * 8, [1.0] * 8, 1e-3, lower_is_better=True)
        self.assertEqual(result["worse"], 8)
        self.assertAlmostEqual(result["p_value"], 1 / 256)

    def test_seven_of_eight_worse(self):
        result = gate.sign_test([2.0] * 7 + [0.5], [1.0] * 8, 1e-3, lower_is_better=True)
        self.assertAlmostEqual(result["p_value"], 9 / 256)

    def test_balanced_is_not_significant(self):
        result = gate.sign_test([2.0] * 4 + [0.5] * 4, [1.0] * 8, 1e-3, lower_is_better=True)
        self.assertAlmostEqual(result["p_value"], 0.5 + 0.5 * 70 / 256)

    def test_ties_shrink_the_sample(self):
        result = gate.sign_test([2.0, 0.5] + [1.0] * 6, [1.0] * 8, 1e-3, lower_is_better=True)
        self.assertEqual(result["worse"] + result["better"], 2)
        self.assertEqual(result["p_value"], 0.75)  # P(X >= 1 | n = 2)

    def test_overlap_is_higher_is_better(self):
        result = gate.sign_test([0.5] * 8, [0.9] * 8, 1e-9, lower_is_better=False)
        self.assertEqual(result["worse"], 8)


class LongGate(unittest.TestCase):
    def setUp(self):
        positions = oracle_positions()
        self.kl = positions["kl"]
        self.overlap = positions["topk_overlap"]

    def test_the_oracle_passes_its_own_gate(self):
        self.assertEqual(gate.check_long(report(self.kl, self.overlap)), [])

    def test_balanced_difference_passes(self):
        kl = [2 * value for value in self.kl[::2]] + [value / 2 for value in self.kl[1::2]]
        self.assertEqual(gate.check_long(report(kl, self.overlap)), [])

    def test_systematically_worse_fails(self):
        failures = gate.check_long(report([2 * value + 0.01 for value in self.kl], self.overlap))
        self.assertTrue(any("sign-test" in failure for failure in failures), failures)

    def test_gross_total_fails(self):
        # Worse everywhere by a factor that also breaks the aggregate cap.
        failures = gate.check_long(report([3 * value + 0.01 for value in self.kl], self.overlap))
        self.assertTrue(any("total KL" in failure for failure in failures), failures)

    def test_lower_overlap_fails(self):
        failures = gate.check_long(report(self.kl, [value / 3 for value in self.overlap]))
        self.assertTrue(any("overlap" in failure for failure in failures), failures)

    def test_top1_floor(self):
        failures = gate.check_long(report(self.kl, self.overlap, top1=0.875))
        self.assertTrue(any("top-1" in failure for failure in failures), failures)

    def test_missing_oracle_fails(self):
        failures = gate.check_long(report(self.kl, self.overlap) | {
            "per_entry": [dict(report(self.kl, self.overlap)["per_entry"][0], id="no-such-entry")]})
        self.assertTrue(any("no oracle report" in failure for failure in failures), failures)

    def test_position_count_mismatch_fails(self):
        failures = gate.check_long(report(self.kl[:-1], self.overlap[:-1]))
        self.assertTrue(any("re-measure the oracle" in failure for failure in failures), failures)

    def test_free_running_entry_is_informational(self):
        failures = gate.check_long(report(self.kl, self.overlap, teacher_forced=False))
        self.assertEqual(failures, ["long: no teacher-forced entry compared"])


if __name__ == "__main__":
    unittest.main()
