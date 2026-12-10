"""Shared trace-format loading and validation.

A trace is a set of JSON-lines records, one per (entry, step, layer),
each carrying the set of indexer blocks (4 tokens each) selected for
that layer at that step. See FORMAT.md for the on-disk schema. This
module is the single validator used by both the capture driver and the
overlap analyzer, so a trace either validates everywhere or nowhere.
"""

from __future__ import annotations

import json
from pathlib import Path

FORMAT_VERSION = 2

# Fixed selection geometry of the target model: the indexer scores the
# context in blocks of 4 tokens and selects the top 512 of them, plus
# the current partial block. Physical allocation blocks hold 64 tokens
# (16 indexer blocks). Captures may override these via flags, in which
# case the values used are recorded in the manifest.
DEFAULT_INDEXER_BLOCK_TOKENS = 4
DEFAULT_TOP_BLOCKS = 512
DEFAULT_PHYSICAL_BLOCK_TOKENS = 64

PHASES = ("prefill", "decode")


class TraceError(RuntimeError):
    pass


def validate_geometry(indexer_block_tokens, top_blocks, physical_block_tokens):
    for name, value in (
        ("indexer_block_tokens", indexer_block_tokens),
        ("top_blocks", top_blocks),
        ("physical_block_tokens", physical_block_tokens),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise TraceError(f"{name} must be a positive int, got {value!r}")
    if physical_block_tokens % indexer_block_tokens != 0:
        raise TraceError(
            "physical_block_tokens must be a multiple of indexer_block_tokens "
            f"({physical_block_tokens} % {indexer_block_tokens} != 0)"
        )


def _check_int(value, field, where):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TraceError(f"{where}: {field} must be an int, got {value!r}")
    return value


def validate_record(rec, where, *, indexer_block_tokens=DEFAULT_INDEXER_BLOCK_TOKENS,
                    top_blocks=DEFAULT_TOP_BLOCKS):
    """Validate one selection record; return it unchanged on success."""
    if not isinstance(rec, dict):
        raise TraceError(f"{where}: record must be a JSON object, got {rec!r}")
    if rec.get("schema_version") != FORMAT_VERSION:
        raise TraceError(
            f"{where}: schema_version must be {FORMAT_VERSION}, "
            f"got {rec.get('schema_version')!r}"
        )
    for field in ("id", "suite", "step", "phase", "seq_len", "layer",
                  "block_ids", "partial_block", "position"):
        if field not in rec:
            raise TraceError(f"{where}: missing field {field!r}")
    if not isinstance(rec["id"], str) or not rec["id"]:
        raise TraceError(f"{where}: id must be a non-empty string")
    if not isinstance(rec["suite"], str) or not rec["suite"]:
        raise TraceError(f"{where}: suite must be a non-empty string")
    step = _check_int(rec["step"], "step", where)
    if step < 0:
        raise TraceError(f"{where}: step must be >= 0, got {step}")
    if rec["phase"] not in PHASES:
        raise TraceError(f"{where}: phase must be one of {PHASES}, got {rec['phase']!r}")
    seq_len = _check_int(rec["seq_len"], "seq_len", where)
    if seq_len < 1:
        raise TraceError(f"{where}: seq_len must be >= 1, got {seq_len}")
    # position is the absolute index of the query token whose indexer
    # selection this record is. Schema v2 carries it explicitly because a
    # prefill forward step processes many query tokens, each with its own
    # selection; with causal masking the context visible to that query is
    # exactly position+1 tokens, so position == seq_len-1 is required.
    position = _check_int(rec["position"], "position", where)
    if position < 0:
        raise TraceError(f"{where}: position must be >= 0, got {position}")
    if position != seq_len - 1:
        raise TraceError(
            f"{where}: position {position} != seq_len-1 ({seq_len - 1}); "
            "a record's selection is for the query token at `position`, "
            "which causally sees seq_len == position+1 tokens"
        )
    layer = _check_int(rec["layer"], "layer", where)
    if layer < 0:
        raise TraceError(f"{where}: layer must be >= 0, got {layer}")

    block_ids = rec["block_ids"]
    if not isinstance(block_ids, list):
        raise TraceError(f"{where}: block_ids must be a list")
    seen = set()
    for block in block_ids:
        _check_int(block, "block_ids entry", where)
        if block < 0:
            raise TraceError(f"{where}: block id must be >= 0, got {block}")
        if block in seen:
            raise TraceError(f"{where}: duplicate block id {block}")
        seen.add(block)
    if len(block_ids) > top_blocks:
        raise TraceError(
            f"{where}: {len(block_ids)} block_ids exceeds top_blocks={top_blocks}"
        )

    partial = rec["partial_block"]
    _check_int(partial, "partial_block", where)
    expected_partial = (seq_len - 1) // indexer_block_tokens
    if partial != expected_partial:
        raise TraceError(
            f"{where}: partial_block {partial} != indexer block of the last "
            f"token ({expected_partial} for seq_len={seq_len})"
        )
    if partial in seen:
        raise TraceError(f"{where}: partial_block {partial} also listed in block_ids")
    num_blocks = -(-seq_len // indexer_block_tokens)  # ceil
    for block in block_ids:
        if block >= num_blocks:
            raise TraceError(
                f"{where}: block id {block} out of range for seq_len={seq_len} "
                f"({num_blocks} indexer blocks exist)"
            )
    return rec


def validate_sequence(records, *, qsa_layers=None,
                      indexer_block_tokens=DEFAULT_INDEXER_BLOCK_TOKENS,
                      top_blocks=DEFAULT_TOP_BLOCKS):
    """Validate the records of one entry as a whole.

    Cross-record invariants: (step, layer, position) and (layer, position)
    unique, step indices contiguous from 0, the layer set identical at
    every step (and equal to ``qsa_layers`` when known), per-layer
    positions gap-free (a decode-only log is a gap-free suffix starting
    above 0), and phase never returning from decode to prefill as
    position increases. A prefill step contains one record per query
    position in its chunk, so seq_len/phase are per-record properties,
    not per-step ones (schema v2).
    """
    by_step = {}
    seen = set()
    seen_position = set()
    for rec in records:
        validate_record(rec, f"entry {rec.get('id')!r}",
                        indexer_block_tokens=indexer_block_tokens,
                        top_blocks=top_blocks)
        key = (rec["step"], rec["layer"], rec["position"])
        if key in seen:
            raise TraceError(
                f"entry {rec['id']!r}: duplicate record for step {rec['step']}, "
                f"layer {rec['layer']}, position {rec['position']}"
            )
        seen.add(key)
        pos_key = (rec["layer"], rec["position"])
        if pos_key in seen_position:
            raise TraceError(
                f"entry {rec['id']!r}: duplicate record for layer "
                f"{rec['layer']} at position {rec['position']}"
            )
        seen_position.add(pos_key)
        by_step.setdefault(rec["step"], []).append(rec)
    if not by_step:
        return records

    steps = sorted(by_step)
    if steps != list(range(steps[-1] + 1)):
        raise TraceError(
            f"entry {records[0]['id']!r}: step indices must be contiguous "
            f"from 0, got gaps in {steps[:20]}{'...' if len(steps) > 20 else ''}"
        )
    layer_sets = {frozenset(r["layer"] for r in by_step[s]) for s in steps}
    if len(layer_sets) != 1:
        raise TraceError(
            f"entry {records[0]['id']!r}: layer set differs across steps: "
            f"{[sorted(s) for s in layer_sets]}"
        )
    layers = layer_sets.pop()
    if qsa_layers is not None and layers != frozenset(qsa_layers):
        raise TraceError(
            f"entry {records[0]['id']!r}: layers {sorted(layers)} != expected "
            f"sparse-attention layers {sorted(qsa_layers)}"
        )

    # Per-layer positions must be gap-free: a dropped record would
    # silently shrink the overlap denominators.
    for layer in sorted(layers):
        positions = sorted(r["position"] for r in records if r["layer"] == layer)
        if positions != list(range(positions[0], positions[-1] + 1)):
            raise TraceError(
                f"entry {records[0]['id']!r}: layer {layer} positions have gaps "
                f"(first: {positions[:20]}{'...' if len(positions) > 20 else ''})"
            )

    # Phase is a function of position: prefill positions come first,
    # then decode positions; never the reverse.
    seen_decode = False
    for rec in sorted(records, key=lambda r: (r["position"], r["layer"])):
        if rec["phase"] == "decode":
            seen_decode = True
        elif seen_decode:
            raise TraceError(
                f"entry {records[0]['id']!r}: prefill record at position "
                f"{rec['position']} after decode records; phase must be "
                "monotone in position"
            )
    return records


def load_records(paths, *, qsa_layers=None,
                 indexer_block_tokens=DEFAULT_INDEXER_BLOCK_TOKENS,
                 top_blocks=DEFAULT_TOP_BLOCKS):
    """Load and validate every record from the given .jsonl files.

    Returns records grouped by entry id, preserving file order within
    each entry. Records are validated per entry (validate_sequence).
    """
    grouped = {}
    order = {}
    for path in paths:
        path = Path(path)
        if not path.is_file():
            raise TraceError(f"trace file not found: {path}")
        with path.open(encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                where = f"{path}:{lineno}"
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as e:
                    raise TraceError(f"{where}: invalid JSON: {e}") from e
                if isinstance(rec, dict) and "prompt_token_ids" in rec and "block_ids" not in rec:
                    continue  # entry metadata record (entries.jsonl), not a selection;
                    # anything else must validate as a selection record below
                validate_record(
                    rec, where,
                    indexer_block_tokens=indexer_block_tokens,
                    top_blocks=top_blocks,
                )
                grouped.setdefault(rec["id"], []).append(rec)
                order.setdefault(rec["id"], rec["suite"])
    for entry_id, records in grouped.items():
        validate_sequence(
            records, qsa_layers=qsa_layers,
            indexer_block_tokens=indexer_block_tokens,
            top_blocks=top_blocks,
        )
    return grouped


def index_by_step_layer(records):
    """Keyed by (step, layer, position): a prefill step holds one record
    per query position in its chunk, so (step, layer) alone is not unique."""
    return {(r["step"], r["layer"], r["position"]): r for r in records}


def index_by_layer_position(records):
    """Keyed by (layer, position) — the sequence the overlap analyzer
    compares step-to-step (consecutive query positions)."""
    return {(r["layer"], r["position"]): r for r in records}


def attended_set(rec, *, include_partial=True):
    out = set(rec["block_ids"])
    if include_partial and rec["partial_block"] is not None:
        out.add(rec["partial_block"])
    return out


def physical_set(indexer_blocks, *, indexer_block_tokens, physical_block_tokens):
    per_physical = physical_block_tokens // indexer_block_tokens
    return {block // per_physical for block in indexer_blocks}
