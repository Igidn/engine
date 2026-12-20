#!/usr/bin/env python3
"""Generate the committed SYNTHETIC smoke dataset under dataset/.

This exercises the full capture(import) -> validate -> analyze pipeline
end to end without a reference binary, model, or GPU. The selections
are deterministic pseudo-random sticky sets invented here; they are
NOT measurements and must never be cited as indexer-locality evidence
for Task 20. The real dataset comes from an instrumented llama.cpp
run on the V100 server (see instrumentation/README.md) and replaces
this one.

Usage:
    python3 tools/trace_indexer/make_synthetic_dataset.py [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_overlap as ao  # noqa: E402
import capture_trace as ct  # noqa: E402
import trace_lib  # noqa: E402

HERE = Path(__file__).resolve().parent
DATASET = HERE / "dataset"

# One small entry per suite; synthetic positions only (the marker token
# ids below are invented, import mode does not tokenize the prompts).
ENTRIES = ["agent-multiturn-recall", "code-completion-raw", "reasoning-needle-steps"]
LAYERS = [3, 7, 11]
PROMPT_LEN = 96
GENERATED_LEN = 48
BLOCK_TOKENS = trace_lib.DEFAULT_INDEXER_BLOCK_TOKENS


def synthetic_log(path: Path) -> None:
    objects = []
    for entry_id in ENTRIES:
        rng = random.Random(hashlib.sha256(entry_id.encode()).hexdigest())
        objects.append({
            "type": "entry_start",
            "entry_id": entry_id,
            "prompt_token_ids": [1000 + i for i in range(PROMPT_LEN)],
            "generated_token_ids": [5000 + i for i in range(GENERATED_LEN)],
        })
        total = PROMPT_LEN + GENERATED_LEN
        for layer in LAYERS:
            # sticky hot set: evolves slowly, so overlap is high but < 1
            hot = set()
            for pos in range(total):
                seq_len = pos + 1
                partial = pos // BLOCK_TOKENS
                n_blocks = -(-seq_len // BLOCK_TOKENS)
                want = min(trace_lib.DEFAULT_TOP_BLOCKS, max(0, n_blocks - 1), 20)
                hot = {b for b in hot if b < n_blocks and b != partial}
                while len(hot) < want:
                    cand = rng.randrange(n_blocks)
                    if cand != partial:
                        hot.add(cand)
                # churn ~10% per position
                for b in list(hot):
                    if rng.random() < 0.10:
                        hot.discard(b)
                chosen = sorted(hot)
                step = pos // 16 if pos < PROMPT_LEN else 6 + (pos - PROMPT_LEN)
                objects.append({
                    "step": step,
                    "phase": "prefill" if pos < PROMPT_LEN else "decode",
                    "seq_len": seq_len,
                    "position": pos,
                    "layer": layer,
                    "block_ids": chosen,
                    "partial_block": partial,
                    "entry_id": entry_id,
                })
        objects.append({"type": "entry_end", "entry_id": entry_id})
    with path.open("w", encoding="utf-8") as f:
        for obj in objects:
            f.write(json.dumps(obj) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing dataset (real captures included -- "
                         "only do this knowingly)")
    args = ap.parse_args(argv)

    if DATASET.exists() and any(DATASET.iterdir()) and not args.force:
        print(f"error: {DATASET} exists and is non-empty; pass --force to regenerate "
              "the SYNTHETIC dataset (this will destroy a real captured dataset "
              "if one is present)", file=sys.stderr)
        return 2

    scratch = DATASET.parent / (DATASET.name + ".synthetic-tmp")
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    log_path = scratch / "selections.jsonl"
    synthetic_log(log_path)
    captured = scratch / "dataset-out"

    if DATASET.exists():
        shutil.rmtree(DATASET)
    rc = ct.main([
        "--prompts-dir", str(HERE / "prompts"),
        "--out", str(captured),
        "--selection-log", str(log_path),
        "--only", ",".join(ENTRIES),
    ])
    if rc != 0:
        shutil.rmtree(scratch, ignore_errors=True)
        return rc
    captured.rename(DATASET)
    shutil.rmtree(scratch, ignore_errors=True)

    # Label the dataset synthetic in its manifest (suite/entry hashes
    # computed by the capture driver are unaffected).
    manifest_path = DATASET / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["synthetic"] = {
        "generated_by": "tools/trace_indexer/make_synthetic_dataset.py",
        "note": "Deterministic pseudo-random selections invented to smoke-test "
                "the capture->analysis pipeline. NOT a reference capture; "
                "do not cite as locality evidence for Task 20.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    (DATASET / "SYNTHETIC.md").write_text(
        "# SYNTHETIC SMOKE DATASET — NOT A REFERENCE CAPTURE\n\n"
        "Generated by `make_synthetic_dataset.py` from invented, deterministic\n"
        "sticky-set selections. It proves the capture/validation/analysis\n"
        "pipeline runs end to end; the overlap numbers in `overlap.json` /\n"
        "`overlap.md` describe the synthetic generator, not any model.\n\n"
        "Replace with a real instrumented capture on the V100 server per\n"
        "`instrumentation/README.md` before using Task 4 output to freeze\n"
        "the Task 20 prefetcher design.\n",
        encoding="utf-8",
    )

    # Overlap report over the synthetic dataset, labelled as such.
    report = ao.analyze([str(DATASET)], lags=[1, 2, 4])
    report["synthetic"] = True
    (DATASET / "overlap.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (DATASET / "overlap.md").write_text(
        "> **Synthetic smoke data — not a reference capture.** Numbers below\n"
        "> describe the generator in `make_synthetic_dataset.py`, not a model.\n\n"
        + ao.render_markdown(report),
        encoding="utf-8",
    )
    decode = report["decode_lag1"]["lag1:decode->decode"]["attended"]
    print(f"synthetic dataset written to {DATASET} "
          f"(decode lag-1 attended recall_next mean="
          f"{decode['recall_next']['mean']:.4f}, pairs={decode['pairs']})",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
