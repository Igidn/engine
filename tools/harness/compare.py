#!/usr/bin/env python3
"""Compare engine output against the golden dataset: top-1 match and KL.

Reads the golden dataset directory produced by the capture tool
(manifest.json + per-suite .jsonl) and an engine output file, and reports,
per entry and in aggregate:

- ``top1_match``: fraction of compared tokens where the engine's greedy
  token equals the reference's recorded token;
- ``kl``: mean/median KL divergence between the reference's pre-sampling
  distribution and the engine's, computed over the union of both top-k sets
  with each side's residual mass as one tail bucket (the stored values are
  log-softmax log-probabilities, so the distribution is recoverable up to
  the top-k truncation);
- ``topk_overlap``: mean fraction of the reference's top-k tokens that the
  engine also ranks in its top-k.

Per compared entry the report also carries ``per_position``: the per-token KL
and top-k overlap arrays (``None`` where a side has no distribution), indexed
like the reference's tokens so two reports can be paired position by position.

``teacher_forced`` is copied from engine records that replay the reference's
own token prefix: their per-position distributions are comparable even when
the free-running greedy streams diverge.

Engine output is JSONL, one object per entry:

    {"id": "<golden entry id>",
     "prompt_sha256": "<optional; checked when present>",
     "generated_tokens": [
        {"token_id": 123,
         # one of:
         "top_logprobs": [{"token_id": 123, "logprob": -0.5}, ...],
         "logprob": -0.5,
         "logits": [ ... full vocabulary, raw logits ... ]}
     ]}

``logits`` is converted to log-softmax and truncated to the golden top-k
size, so a full-logit dump and a precomputed top-k dump are both accepted.

Entries whose reference ``finish_reason`` is ``length``/``limit`` were
truncated by the request cap: the common prefix of both streams is compared
rather than requiring the engine to stop at the same point.

Standard library only. Exit status is non-zero when a golden entry has no
engine output (unless --allow-missing).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

DEFAULT_EPSILON = 1e-12


def _read_jsonl(path: Path) -> list[dict]:
    records = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_no}: invalid JSON: {error}") from error
    return records


def load_golden(dataset_dir: Path) -> tuple[dict, list[dict]]:
    """Loads and verifies the golden dataset; returns (manifest, records)."""
    manifest_path = dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1:
        raise ValueError(f"unsupported golden format_version: {manifest.get('format_version')!r}")

    records = []
    for suite, info in sorted(manifest.get("suites", {}).items()):
        path = dataset_dir / info["file"]
        data = path.read_bytes()
        expected = info.get("sha256")
        if expected and hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"suite {suite!r}: {path} does not match its manifest hash")
        for record in (json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()):
            record.setdefault("suite", suite)
            records.append(record)
    return manifest, records


def load_engine_output(path: Path) -> dict[str, dict]:
    """Indexes engine output records by entry id."""
    by_id = {}
    for record in _read_jsonl(path):
        entry_id = record.get("id")
        if entry_id is None:
            raise ValueError(f"{path}: engine record without an id")
        if entry_id in by_id:
            raise ValueError(f"{path}: duplicate engine record for id {entry_id!r}")
        by_id[entry_id] = record
    return by_id


def _top_k_from_logits(logits: list[float], k: int) -> dict[int, float]:
    peak = max(logits)
    logsumexp = peak + math.log(math.fsum(math.exp(value - peak) for value in logits))
    ranked = sorted(enumerate(logits), key=lambda pair: pair[1], reverse=True)
    return {token: value - logsumexp for token, value in ranked[:k]}


def _engine_distribution(token: dict, k: int) -> dict[int, float]:
    top = token.get("top_logprobs")
    if top:
        return {int(item["token_id"]): float(item["logprob"]) for item in top}
    logits = token.get("logits")
    if logits and k > 0:
        return _top_k_from_logits([float(value) for value in logits], k)
    if "logprob" in token and token.get("token_id") is not None:
        return {int(token["token_id"]): float(token["logprob"])}
    return {}


def _reference_distribution(token: dict) -> dict[int, float]:
    top = token.get("top_logprobs")
    if top:
        return {int(item["token_id"]): float(item["logprob"]) for item in top}
    if "logprob" in token and token.get("token_id") is not None:
        return {int(token["token_id"]): float(token["logprob"])}
    return {}


def kl_divergence(reference: dict[int, float], engine: dict[int, float],
                  epsilon: float = DEFAULT_EPSILON) -> float:
    """KL(reference || engine) over the union of both top-k sets plus tails."""
    p_reference = {token: math.exp(lp) for token, lp in reference.items()}
    p_engine = {token: math.exp(lp) for token, lp in engine.items()}
    tail_reference = max(0.0, 1.0 - math.fsum(p_reference.values()))
    tail_engine = max(0.0, 1.0 - math.fsum(p_engine.values()))

    divergence = 0.0
    for token, p in p_reference.items():
        if p <= 0.0:
            continue
        q = max(p_engine.get(token, 0.0), epsilon)
        divergence += p * math.log(p / q)
    if tail_reference > 0.0:
        divergence += tail_reference * math.log(tail_reference / max(tail_engine, epsilon))
    return divergence


def compare_golden(engine_out: dict[str, dict] | list[dict], golden: list[dict],
                   epsilon: float = DEFAULT_EPSILON) -> dict:
    """Returns {kl, top1_match, ...} for the engine output vs golden records."""
    by_id = engine_out if isinstance(engine_out, dict) else {r["id"]: r for r in engine_out}

    per_entry = []
    total_tokens = 0
    top1_hits = 0
    divergences: list[float] = []
    overlaps: list[float] = []

    for reference in golden:
        entry_id = reference.get("id")
        engine = by_id.get(entry_id)
        if engine is None:
            per_entry.append({"id": entry_id, "status": "missing"})
            continue
        expected_hash = reference.get("prompt_sha256")
        actual_hash = engine.get("prompt_sha256")
        if expected_hash and actual_hash and expected_hash != actual_hash:
            per_entry.append({"id": entry_id, "status": "prompt-mismatch"})
            continue

        reference_tokens = reference.get("generated_tokens", [])
        engine_tokens = engine.get("generated_tokens", [])
        compared = min(len(reference_tokens), len(engine_tokens))

        # One slot per compared position, None where either side has no
        # distribution: the arrays stay index-aligned with the reference so a
        # consumer can pair them position by position (gate.py does).
        kl_positions: list[float | None] = []
        overlap_positions: list[float | None] = []
        hits = 0
        for index in range(compared):
            ref_token = reference_tokens[index]
            eng_token = engine_tokens[index]
            if int(ref_token["token_id"]) == int(eng_token.get("token_id", -1)):
                hits += 1
            ref_dist = _reference_distribution(ref_token)
            eng_dist = _engine_distribution(eng_token, len(ref_dist))
            if ref_dist and eng_dist:
                kl_positions.append(kl_divergence(ref_dist, eng_dist, epsilon))
                overlap_positions.append(
                    len(ref_dist.keys() & eng_dist.keys()) / len(ref_dist))
            else:
                kl_positions.append(None)
                overlap_positions.append(None)

        entry_divergences = [value for value in kl_positions if value is not None]
        entry_overlaps = [value for value in overlap_positions if value is not None]

        total_tokens += compared
        top1_hits += hits
        divergences.extend(entry_divergences)
        overlaps.extend(entry_overlaps)
        per_entry.append({
            "id": entry_id,
            "status": "compared" if compared else "no-common-tokens",
            "tokens": compared,
            "teacher_forced": bool(engine.get("teacher_forced")),
            "top1_match": hits / compared if compared else None,
            "kl": statistics.fmean(entry_divergences) if entry_divergences else None,
            "topk_overlap": statistics.fmean(entry_overlaps) if entry_overlaps else None,
            "per_position": {"kl": kl_positions, "topk_overlap": overlap_positions},
            "finish_reason": reference.get("finish_reason"),
            "length_truncated": reference.get("finish_reason") in ("length", "limit"),
        })

    return {
        "entries": len(golden),
        "compared_entries": sum(1 for entry in per_entry if entry["status"] == "compared"),
        "missing_entries": sum(1 for entry in per_entry if entry["status"] == "missing"),
        "mismatched_entries": sum(1 for entry in per_entry if entry["status"] == "prompt-mismatch"),
        "tokens": total_tokens,
        "top1_match": top1_hits / total_tokens if total_tokens else None,
        "kl": statistics.fmean(divergences) if divergences else None,
        "kl_median": statistics.median(divergences) if divergences else None,
        "topk_overlap": statistics.fmean(overlaps) if overlaps else None,
        "per_entry": per_entry,
    }


def format_summary(result: dict) -> str:
    def metric(value):
        return "n/a" if value is None else f"{value:.6f}"

    lines = [
        f"entries: {result['compared_entries']}/{result['entries']} compared"
        f" ({result['missing_entries']} missing, {result['mismatched_entries']} prompt-mismatch)",
        f"tokens:  {result['tokens']}",
        f"top-1:   {metric(result['top1_match'])}",
        f"KL:      mean {metric(result['kl'])}  median {metric(result['kl_median'])}",
        f"top-k:   overlap {metric(result['topk_overlap'])}",
    ]
    for entry in result["per_entry"]:
        if entry["status"] == "compared":
            continue
        lines.append(f"  {entry['id']}: {entry['status']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--golden", type=Path, default=Path("tools/golden/dataset"),
                        help="golden dataset directory (manifest.json + suites)")
    parser.add_argument("--engine", type=Path, required=True,
                        help="engine output JSONL (one record per golden entry)")
    parser.add_argument("--report", type=Path, help="write the full JSON report here")
    parser.add_argument("--allow-missing", action="store_true",
                        help="exit 0 even when golden entries have no engine output")
    args = parser.parse_args(argv)

    _manifest, golden = load_golden(args.golden)
    engine_out = load_engine_output(args.engine)
    result = compare_golden(engine_out, golden)

    print(format_summary(result))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"report: {args.report}")

    if result["missing_entries"] and not args.allow_missing:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
