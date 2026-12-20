#!/usr/bin/env python3
"""Diff two activation dumps written by the engine's DebugDump format.

Records are (name, floats) entries; repeated names are paired in order.
Reports cosine similarity and max absolute difference per pair so the first
diverging stage stands out. Standard library only.
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
from pathlib import Path


def read_dump(path: Path) -> dict[str, list[tuple[float, ...]]]:
    records: dict[str, list[tuple[float, ...]]] = {}
    with path.open("rb") as handle:
        while True:
            header = handle.read(4)
            if len(header) < 4:
                break
            (name_length,) = struct.unpack("<I", header)
            name = handle.read(name_length).decode("utf-8")
            (count,) = struct.unpack("<Q", handle.read(8))
            values = struct.unpack(f"<{count}f", handle.read(4 * count))
            records.setdefault(name, []).append(values)
    return records


def cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return float("nan")
    return dot / (norm_a * norm_b)


def max_abs_diff(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference", type=Path)
    parser.add_argument("engine", type=Path)
    parser.add_argument("--threshold", type=float, default=1e-4,
                        help="max abs difference considered a match")
    parser.add_argument("--only", default="", help="substring filter on record names")
    args = parser.parse_args(argv)

    reference = read_dump(args.reference)
    engine = read_dump(args.engine)
    names = sorted(set(reference) | set(engine))
    first_divergence = None
    for name in names:
        if args.only and args.only not in name:
            continue
        left = reference.get(name, [])
        right = engine.get(name, [])
        if not left or not right:
            side = "reference" if not left else "engine"
            print(f"{name:28s} only in {side}")
            continue
        for index, (a, b) in enumerate(zip(left, right)):
            if len(a) != len(b):
                # The reference stores whole batches ([dim, n_tokens]); keep
                # the last token's slice, which is what the engine dumps.
                if len(a) > len(b) and len(a) % len(b) == 0:
                    a = a[len(a) - len(b):]
                elif len(b) > len(a) and len(b) % len(a) == 0:
                    b = b[len(b) - len(a):]
                else:
                    print(f"{name:28s} #{index} size {len(a)} vs {len(b)}")
                    continue
            diff = max_abs_diff(a, b)
            marker = "" if diff <= args.threshold else "  <-- diverged"
            print(f"{name:28s} #{index} n={len(a):6d} cos={cosine(a, b):+.6f} maxdiff={diff:.6g}{marker}")
            if diff > args.threshold and first_divergence is None:
                first_divergence = name
    if first_divergence is not None:
        print(f"\nfirst diverging stage: {first_divergence}")
        return 1
    print("\nno divergence above threshold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
