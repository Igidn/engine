#!/usr/bin/env python3
"""Compute step-to-step indexer-selection overlap statistics for a trace.

For every (entry, layer) the selections at step t and step t+lag are
compared as sets, at three granularities:

- ``blocks``:    the top-k indexer block ids (4 tokens each), partial
                 block excluded;
- ``attended``:  block ids plus the current partial block (what the
                 attention of that step actually reads);
- ``physical``:  64-token physical blocks touched by the attended set
                 (what a fetch/demote between tiers moves).

The headline number is the attended-set recall at lag 1 over
decode->decode pairs: the fraction of step t+1's attended set that
step t already selected, i.e. how much of the next step a
previous-step prefetcher would already have resident. Delta sizes
(new/dropped blocks) are reported alongside so the cold-miss fetch
volume per step can be sized directly.

Reads a trace dataset directory (manifest.json + suite .jsonl files)
or individual .jsonl trace files. Writes a JSON report and, with
--markdown, a Markdown summary. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trace_lib  # noqa: E402


def percentile(sorted_values, q):
    """Linear-interpolation percentile of a non-empty sorted list."""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = q * (len(sorted_values) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_values[int(rank)]
    frac = rank - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def summarize(values):
    if not values:
        return {"count": 0, "mean": None, "median": None, "p05": None,
                "p25": None, "p75": None, "p95": None, "min": None, "max": None}
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "mean": statistics.fmean(ordered),
        "median": statistics.median(ordered),
        "p05": percentile(ordered, 0.05),
        "p25": percentile(ordered, 0.25),
        "p75": percentile(ordered, 0.75),
        "p95": percentile(ordered, 0.95),
        "min": ordered[0],
        "max": ordered[-1],
    }


def pair_metrics(before, after):
    """Set-overlap metrics for one (step t, step t+lag) pair."""
    inter = len(before & after)
    union = len(before | after)
    return {
        "intersection": inter,
        "union": union,
        "jaccard": inter / union if union else 1.0,
        # Fraction of the later set already present in the earlier one:
        # the resident fraction a previous-step prediction would give.
        "recall_next": inter / len(after) if after else 1.0,
        "recall_prev": inter / len(before) if before else 1.0,
        "delta_new": len(after - before),
        "delta_dropped": len(before - after),
        "size_before": len(before),
        "size_after": len(after),
    }


def sets_for(rec, geometry):
    attended = trace_lib.attended_set(rec, include_partial=True)
    return {
        "blocks": set(rec["block_ids"]),
        "attended": attended,
        "physical": trace_lib.physical_set(
            attended,
            indexer_block_tokens=geometry["indexer_block_tokens"],
            physical_block_tokens=geometry["physical_block_tokens"],
        ),
    }


def collect_pairs(grouped, geometry, lags):
    """All (entry, layer, lag, phase_pair) comparisons, as metric dicts.

    Pairs are consecutive *query positions* (schema v2): a prefill chunk
    contains many positions, each with its own selection, and previous-
    step prediction compares position p's selection with position p+lag.
    Pairs whose attended set is empty on either side are excluded (and
    counted in the returned skipped total) — an empty "after" set would
    otherwise report recall_next == 1.0 by definition and inflate the
    aggregates.
    """
    pairs = []
    skipped_empty = 0
    for entry_id, records in grouped.items():
        by_layer_position = trace_lib.index_by_layer_position(records)
        positions = sorted({r["position"] for r in records})
        layers = sorted({r["layer"] for r in records})
        suite = records[0]["suite"]
        for layer in layers:
            seq = [by_layer_position[(layer, p)] for p in positions
                   if (layer, p) in by_layer_position]
            sets = [sets_for(rec, geometry) for rec in seq]
            for lag in lags:
                for i in range(len(seq) - lag):
                    if seq[i + lag]["position"] - seq[i]["position"] != lag:
                        continue
                    if not sets[i]["attended"] or not sets[i + lag]["attended"]:
                        skipped_empty += 1
                        continue
                    phase_pair = f"{seq[i]['phase']}->{seq[i + lag]['phase']}"
                    entry = {
                        "id": entry_id,
                        "suite": suite,
                        "layer": layer,
                        "lag": lag,
                        "phase_pair": phase_pair,
                        "step_before": seq[i]["step"],
                        "step_after": seq[i + lag]["step"],
                        "position_before": seq[i]["position"],
                        "position_after": seq[i + lag]["position"],
                        "seq_len_after": seq[i + lag]["seq_len"],
                    }
                    for granularity, before_after in (
                        ("blocks", (sets[i]["blocks"], sets[i + lag]["blocks"])),
                        ("attended", (sets[i]["attended"], sets[i + lag]["attended"])),
                        ("physical", (sets[i]["physical"], sets[i + lag]["physical"])),
                    ):
                        entry[granularity] = pair_metrics(*before_after)
                    pairs.append(entry)
    return pairs, skipped_empty


METRIC_FIELDS = ("recall_next", "jaccard", "delta_new", "delta_dropped",
                 "intersection", "size_after")


def aggregate(pairs):
    """Summarize pairs per granularity, split by phase pair and lag."""
    out = {}
    groups = {}
    for pair in pairs:
        groups.setdefault((pair["lag"], pair["phase_pair"]), []).append(pair)
    for (lag, phase_pair), members in sorted(groups.items()):
        key = f"lag{lag}:{phase_pair}"
        out[key] = {}
        for granularity in ("blocks", "attended", "physical"):
            out[key][granularity] = {
                field: summarize([m[granularity][field] for m in members])
                for field in METRIC_FIELDS
            }
            out[key][granularity]["pairs"] = len(members)
    return out


def aggregate_by(pairs, keyfn):
    groups = {}
    for pair in pairs:
        groups.setdefault(keyfn(pair), []).append(pair)
    return {str(k): aggregate(v) for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))}


def resolve_inputs(paths):
    """Trace files from CLI paths (dataset dirs use their manifest)."""
    files = []
    geometry = {
        "indexer_block_tokens": trace_lib.DEFAULT_INDEXER_BLOCK_TOKENS,
        "top_blocks": trace_lib.DEFAULT_TOP_BLOCKS,
        "physical_block_tokens": trace_lib.DEFAULT_PHYSICAL_BLOCK_TOKENS,
    }
    qsa_layers = None
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            manifest_path = path / "manifest.json"
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest.get("format_version") != trace_lib.FORMAT_VERSION:
                    raise trace_lib.TraceError(
                        f"{manifest_path}: unsupported format_version "
                        f"{manifest.get('format_version')!r}"
                    )
                for suite, info in sorted(manifest.get("suites", {}).items()):
                    files.append(path / info["file"])
                geo = manifest.get("capture", {}).get("geometry", {})
                for field in geometry:
                    if field in geo:
                        geometry[field] = geo[field]
                if geo.get("qsa_layers") is not None:
                    qsa_layers = geo["qsa_layers"]
            else:
                files.extend(sorted(
                    p for p in path.glob("*.jsonl") if p.name != "entries.jsonl"
                ))
        elif path.is_file():
            files.append(path)
        else:
            raise trace_lib.TraceError(f"trace path not found: {path}")
    if not files:
        raise trace_lib.TraceError("no trace .jsonl files found in the given paths")
    return files, geometry, qsa_layers


def analyze(paths, lags):
    files, geometry, qsa_layers = resolve_inputs(paths)
    trace_lib.validate_geometry(
        geometry["indexer_block_tokens"], geometry["top_blocks"],
        geometry["physical_block_tokens"],
    )
    grouped = trace_lib.load_records(
        files, qsa_layers=qsa_layers,
        indexer_block_tokens=geometry["indexer_block_tokens"],
        top_blocks=geometry["top_blocks"],
    )
    if not grouped:
        raise trace_lib.TraceError("no selection records found in the given trace files")
    pairs, skipped_empty = collect_pairs(grouped, geometry, lags)

    decode_lag1 = [p for p in pairs if p["lag"] == 1 and p["phase_pair"] == "decode->decode"]
    report = {
        "format_version": trace_lib.FORMAT_VERSION,
        "inputs": {
            "files": [str(f) for f in files],
            "entries": len(grouped),
            "records": sum(len(v) for v in grouped.values()),
            "steps": {eid: len({r['step'] for r in recs}) for eid, recs in grouped.items()},
            "layers": sorted({r["layer"] for recs in grouped.values() for r in recs}),
            "geometry": geometry,
            "qsa_layers": qsa_layers,
            "pairs": len(pairs),
            "skipped_empty_pairs": skipped_empty,
        },
        "parameters": {"lags": lags},
        "overall": aggregate(pairs),
        "decode_lag1": aggregate(decode_lag1),
        "by_suite": aggregate_by(pairs, lambda p: p["suite"]),
        "by_entry": aggregate_by(pairs, lambda p: p["id"]),
        "by_layer": aggregate_by(pairs, lambda p: p["layer"]),
    }
    return report


def fmt(value, digits=4):
    return "-" if value is None else f"{value:.{digits}f}"


def render_markdown(report):
    lines = [
        "# Indexer selection overlap",
        "",
        f"- Entries: {report['inputs']['entries']}, "
        f"records: {report['inputs']['records']}, "
        f"layers: {report['inputs']['layers']}",
        f"- Geometry: {report['inputs']['geometry']['indexer_block_tokens']} tokens/indexer block, "
        f"top {report['inputs']['geometry']['top_blocks']}, "
        f"{report['inputs']['geometry']['physical_block_tokens']} tokens/physical block",
        "",
        "## Decode lag-1 (previous-step prediction)",
        "",
        "Fraction of step t+1's set already selected at step t "
        "(`recall_next`), by granularity. 1.0 means the next step needs "
        "no cold fetch at all under previous-step prediction.",
        "",
        "| granularity | pairs | recall_next mean | median | p05 | jaccard mean | delta_new mean | delta_dropped mean |",
        "|---|---|---|---|---|---|---|---|",
    ]
    decode = report["decode_lag1"].get("lag1:decode->decode", {})
    for granularity in ("attended", "blocks", "physical"):
        stats = decode.get(granularity)
        if not stats:
            continue
        lines.append(
            f"| {granularity} | {stats['pairs']} "
            f"| {fmt(stats['recall_next']['mean'])} | {fmt(stats['recall_next']['median'])} "
            f"| {fmt(stats['recall_next']['p05'])} | {fmt(stats['jaccard']['mean'])} "
            f"| {fmt(stats['delta_new']['mean'], 2)} | {fmt(stats['delta_dropped']['mean'], 2)} |"
        )
    lines += ["", "## By workload (decode lag-1, attended)", "",
              "| suite | pairs | recall_next mean | median | p05 | delta_new mean |",
              "|---|---|---|---|---|---|"]
    for suite, groups in sorted(report["by_suite"].items()):
        stats = groups.get("lag1:decode->decode", {}).get("attended")
        if stats:
            lines.append(
                f"| {suite} | {stats['pairs']} | {fmt(stats['recall_next']['mean'])} "
                f"| {fmt(stats['recall_next']['median'])} | {fmt(stats['recall_next']['p05'])} "
                f"| {fmt(stats['delta_new']['mean'], 2)} |"
            )
    lines += ["", "## By layer (decode lag-1, attended)", "",
              "| layer | pairs | recall_next mean | median | p05 | delta_new mean |",
              "|---|---|---|---|---|---|"]
    for layer, groups in sorted(report["by_layer"].items(), key=lambda kv: int(kv[0])):
        stats = groups.get("lag1:decode->decode", {}).get("attended")
        if stats:
            lines.append(
                f"| {layer} | {stats['pairs']} | {fmt(stats['recall_next']['mean'])} "
                f"| {fmt(stats['recall_next']['median'])} | {fmt(stats['recall_next']['p05'])} "
                f"| {fmt(stats['delta_new']['mean'], 2)} |"
            )
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+",
                    help="trace dataset directory/directories or .jsonl file(s)")
    ap.add_argument("--out", help="write the JSON report here (default: stdout)")
    ap.add_argument("--markdown", help="also write a Markdown summary here")
    ap.add_argument("--lags", default="1",
                    help="comma-separated step lags to compare (default: 1)")
    args = ap.parse_args(argv)

    try:
        lags = [int(x) for x in args.lags.split(",") if x.strip()]
    except ValueError:
        lags = []
    if not lags or any(lag <= 0 for lag in lags) or len(set(lags)) != len(lags):
        print(f"error: --lags must be distinct positive ints, got {args.lags!r}",
              file=sys.stderr)
        return 2

    try:
        report = analyze(args.paths, lags)
    except trace_lib.TraceError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    if args.markdown:
        Path(args.markdown).write_text(render_markdown(report), encoding="utf-8")
        print(f"wrote {args.markdown}", file=sys.stderr)
    decode = report["decode_lag1"].get("lag1:decode->decode", {}).get("attended")
    if decode:
        print(
            f"decode lag-1 attended recall_next: mean={fmt(decode['recall_next']['mean'])} "
            f"median={fmt(decode['recall_next']['median'])} "
            f"p05={fmt(decode['recall_next']['p05'])} pairs={decode['pairs']}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
