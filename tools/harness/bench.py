#!/usr/bin/env python3
"""Perf harness skeleton: throughput, TTFT/TPOT sweeps over filled length x concurrency.

Drives an OpenAI-compatible ``/v1/completions`` streaming endpoint (the
engine's API once wired, or the llama.cpp reference server) and reports, per
(filled length, concurrency) point:

- aggregate decode throughput (generated tokens / wall clock),
- per-request decode throughput,
- TTFT and TPOT (time per output token) distributions,
- prompt-processing throughput (prompt tokens / TTFT) when the server reports
  usage.

Prompts of a target filled length are built by repeating a filler sentence
(1 token ~ 4 characters); the exact prompt token count comes from the
server's usage report when available. Standard library only.

Examples::

    tools/harness/bench.py --dry-run
    tools/harness/bench.py --base-url http://127.0.0.1:8080 \\
        --filled-lengths 8192,32768 --concurrency 1,4 --max-tokens 64
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FILLER = "The quick brown fox jumps over the lazy dog, again and again. "
CHARS_PER_TOKEN = 4  # rough English estimate; usage overrides it when reported


def percentile(sorted_values: list[float], q: float) -> float | None:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = q * (len(sorted_values) - 1)
    low, high = math.floor(rank), math.ceil(rank)
    if low == high:
        return sorted_values[low]
    fraction = rank - low
    return sorted_values[low] * (1.0 - fraction) + sorted_values[high] * fraction


def summarize(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p90": None, "p95": None,
                "p99": None, "min": None, "max": None}
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "mean": sum(ordered) / len(ordered),
        "p50": percentile(ordered, 0.50),
        "p90": percentile(ordered, 0.90),
        "p95": percentile(ordered, 0.95),
        "p99": percentile(ordered, 0.99),
        "min": ordered[0],
        "max": ordered[-1],
    }


def build_prompt(target_tokens: int) -> str:
    target_chars = max(1, target_tokens * CHARS_PER_TOKEN)
    repeats = max(1, math.ceil(target_chars / len(FILLER)))
    return (FILLER * repeats)[:target_chars]


def stream_completion(base_url: str, model: str, prompt: str, max_tokens: int,
                      timeout: float) -> dict:
    """One streaming completion; returns timing and token counts."""
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    started = time.perf_counter()
    first_token = None
    arrivals: list[float] = []
    usage = None
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                if not choice.get("text"):
                    continue
                now = time.perf_counter()
                if first_token is None:
                    first_token = now
                arrivals.append(now)
    finished = time.perf_counter()

    if first_token is None:
        raise RuntimeError("server produced no tokens")

    decode_span = arrivals[-1] - arrivals[0] if len(arrivals) > 1 else 0.0
    generated = len(arrivals)
    prompt_tokens = (usage or {}).get("prompt_tokens") or math.ceil(len(prompt) / CHARS_PER_TOKEN)
    completion_tokens = (usage or {}).get("completion_tokens") or generated
    ttft = first_token - started
    inter_token = [(b - a) for a, b in zip(arrivals, arrivals[1:])]
    return {
        "ttft_s": ttft,
        "tpot_s": (sum(inter_token) / len(inter_token)) if inter_token else None,
        "decode_tok_s": ((generated - 1) / decode_span) if decode_span > 0 else None,
        "prompt_tok_s": prompt_tokens / ttft if ttft > 0 else None,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_s": finished - started,
    }


def run_point(base_url: str, model: str, prompt: str, concurrency: int,
              max_tokens: int, timeout: float) -> dict:
    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(stream_completion, base_url, model, prompt, max_tokens, timeout)
            for _ in range(concurrency)
        ]
        runs = []
        for future in futures:
            try:
                runs.append(future.result())
            except Exception as error:  # noqa: BLE001 - recorded per request
                runs.append({"error": str(error)})
    wall = time.perf_counter() - wall_start

    ok = [run for run in runs if "error" not in run]
    generated = sum(run["completion_tokens"] for run in ok)
    return {
        "concurrency": concurrency,
        "wall_s": wall,
        "ok_requests": len(ok),
        "failed_requests": len(runs) - len(ok),
        "aggregate_decode_tok_s": generated / wall if wall > 0 else None,
        "ttft_s": summarize([run["ttft_s"] for run in ok]),
        "tpot_s": summarize([run["tpot_s"] for run in ok if run["tpot_s"] is not None]),
        "decode_tok_s": summarize([run["decode_tok_s"] for run in ok if run["decode_tok_s"] is not None]),
        "prompt_tok_s": summarize([run["prompt_tok_s"] for run in ok if run["prompt_tok_s"] is not None]),
        "errors": [run["error"] for run in runs if "error" in run],
    }


def run_sweep(args: argparse.Namespace) -> dict:
    report = {"config": {
        "base_url": args.base_url,
        "model": args.model,
        "filled_lengths": args.filled_lengths,
        "concurrency": args.concurrency,
        "max_tokens": args.max_tokens,
    }, "sweeps": []}

    for filled_length in args.filled_lengths:
        prompt = build_prompt(filled_length)
        for concurrency in args.concurrency:
            point = run_point(args.base_url, args.model, prompt, concurrency,
                              args.max_tokens, args.timeout)
            point["filled_length"] = filled_length
            point["prompt_chars"] = len(prompt)
            report["sweeps"].append(point)
            print(f"filled={filled_length:>7} conc={concurrency:>2} "
                  f"agg={_fmt(point['aggregate_decode_tok_s'])} tok/s "
                  f"ttft_p50={_fmt(point['ttft_s']['p50'])}s "
                  f"tpot_p50={_fmt(point['tpot_s']['p50'])}s "
                  f"ok={point['ok_requests']}/{point['ok_requests'] + point['failed_requests']}")
    return report


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def format_markdown(report: dict) -> str:
    lines = [
        "| filled | conc | agg tok/s | decode tok/s p50 | TTFT p50 (s) | TPOT p50 (s) | ok |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for point in report["sweeps"]:
        lines.append(
            f"| {point['filled_length']} | {point['concurrency']} "
            f"| {_fmt(point['aggregate_decode_tok_s'])} "
            f"| {_fmt(point['decode_tok_s']['p50'])} "
            f"| {_fmt(point['ttft_s']['p50'])} "
            f"| {_fmt(point['tpot_s']['p50'])} "
            f"| {point['ok_requests']}/{point['ok_requests'] + point['failed_requests']} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="default")
    parser.add_argument("--filled-lengths", type=lambda s: [int(x) for x in s.split(",")],
                        default=[8192, 32768, 131072, 524288],
                        help="comma-separated approximate prompt token counts")
    parser.add_argument("--concurrency", type=lambda s: [int(x) for x in s.split(",")],
                        default=[1, 2, 4, 8, 16], help="comma-separated stream counts")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--out", type=Path, default=Path("tools/harness/reports/bench.json"))
    parser.add_argument("--markdown", type=Path, default=None,
                        help="also write a Markdown table here")
    parser.add_argument("--dry-run", action="store_true",
                        help="build prompts and print the sweep plan without a server")
    args = parser.parse_args(argv)

    if args.dry_run:
        for filled in args.filled_lengths:
            prompt = build_prompt(filled)
            print(f"filled={filled} prompt_chars={len(prompt)} "
                  f"concurrency={args.concurrency}")
        return 0

    report = run_sweep(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report: {args.out}")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(format_markdown(report), encoding="utf-8")
        print(f"markdown: {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
