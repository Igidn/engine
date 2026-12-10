#!/usr/bin/env python3
"""Build a validated indexer-selection trace dataset from a reference run.

Two operating modes, both ending in the same validated dataset (see
FORMAT.md):

- server mode (--model managed, or --base-url attached): the driver
  tokenizes each workload prompt and runs a greedy completion against
  a reference server, one entry at a time. Selections are collected
  from a selection log the reference binary appends to while serving:
  JSON-lines records with {step, phase, seq_len, layer, block_ids,
  partial_block} (entry_id optional). The bytes appended during each
  entry's completion are attributed to that entry; an entry that
  produces no selection records fails the capture outright, because a
  stock server that only computes outputs cannot produce a trace.
- import mode (no --model/--base-url): no server is involved. The
  selection log must carry entry markers,
  {"type": "entry_start", "entry_id": ..., "prompt_token_ids": [...],
   "generated_token_ids": [...]}, bracketing each entry's records.

Schema validation of every record (and of each entry's step/layer/
seq_len sequence as a whole) is hard-failing: a degraded trace aborts
the capture instead of being committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trace_lib  # noqa: E402

PINNED_SAMPLING = {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "repeat_penalty": 1.0}
DEFAULT_N_PREDICT = {"chat": 128, "raw": 64}
FORBIDDEN_ENTRY_KEYS = {
    "temperature", "top_k", "top_p", "n_probs", "logprobs",
    "top_logprobs", "min_p", "mirostat", "typical_p", "repeat_penalty",
}


class CaptureError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Workload suites (same entry shape as the golden-output suites)
# --------------------------------------------------------------------------

def expand_parts(parts) -> str:
    if not isinstance(parts, list) or not parts:
        raise CaptureError("prompt_parts must be a non-empty list")
    out = []
    for part in parts:
        if not isinstance(part, dict):
            raise CaptureError(f"prompt_part must be an object, got {part!r}")
        if "text" in part:
            if set(part) != {"text"} or not isinstance(part["text"], str):
                raise CaptureError(f"text prompt_part must be exactly {{'text': str}}, got {part!r}")
            out.append(part["text"])
        elif "repeat" in part:
            if set(part) != {"repeat", "count"}:
                raise CaptureError(f"repeat prompt_part must be exactly {{'repeat', 'count'}}, got {part!r}")
            count = part["count"]
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                raise CaptureError(f"repeat count must be a non-negative int, got {part!r}")
            out.append(part["repeat"] * count)
        else:
            raise CaptureError(f"prompt_part needs 'text' or 'repeat', got {part!r}")
    return "".join(out)


def expand_content(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, dict) and "parts" in content:
        if set(content) != {"parts"}:
            raise CaptureError(f"content object must be exactly {{'parts': [...]}}, got {content!r}")
        return expand_parts(content["parts"])
    raise CaptureError(f"message content must be a string or {{'parts': [...]}}, got {content!r}")


def validate_entry(entry, seen_ids):
    if not isinstance(entry, dict):
        raise CaptureError(f"suite entry must be an object, got {entry!r}")
    entry_id = entry.get("id")
    if not isinstance(entry_id, str) or not entry_id:
        raise CaptureError(f"entry needs a non-empty string 'id', got {entry!r}")
    if entry_id in seen_ids:
        raise CaptureError(f"duplicate entry id {entry_id!r}")
    seen_ids.add(entry_id)
    bad = FORBIDDEN_ENTRY_KEYS & set(entry)
    if bad:
        raise CaptureError(
            f"entry {entry_id!r} sets sampling key(s) {sorted(bad)}; sampling is "
            "pinned by the capture flags (see FORMAT.md)"
        )
    kind = entry.get("kind")
    if kind not in ("chat", "raw"):
        raise CaptureError(f"entry {entry_id!r}: 'kind' must be 'chat' or 'raw', got {kind!r}")
    if kind == "chat":
        messages = entry.get("messages")
        if not isinstance(messages, list) or not messages:
            raise CaptureError(f"entry {entry_id!r}: chat entry needs a non-empty 'messages' list")
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") not in ("system", "user", "assistant"):
                raise CaptureError(f"entry {entry_id!r}: bad message {msg!r}")
            expand_content(msg.get("content"))
    else:
        if ("prompt" in entry) == ("prompt_parts" in entry):
            raise CaptureError(
                f"entry {entry_id!r}: raw entry needs exactly one of 'prompt' / 'prompt_parts'"
            )
        if "prompt" in entry and not isinstance(entry["prompt"], str):
            raise CaptureError(f"entry {entry_id!r}: 'prompt' must be a string")
        if "prompt_parts" in entry:
            expand_parts(entry["prompt_parts"])
    n_predict = entry.get("n_predict", DEFAULT_N_PREDICT[kind])
    if not isinstance(n_predict, int) or isinstance(n_predict, bool) or not 1 <= n_predict <= 4096:
        raise CaptureError(f"entry {entry_id!r}: 'n_predict' must be an int in [1, 4096], got {n_predict!r}")
    if "ctx_size" in entry:
        cs = entry["ctx_size"]
        if not isinstance(cs, int) or isinstance(cs, bool) or cs <= 0:
            raise CaptureError(f"entry {entry_id!r}: 'ctx_size' must be a positive int, got {cs!r}")
    if "seed" in entry and (not isinstance(entry["seed"], int) or isinstance(entry["seed"], bool)):
        raise CaptureError(f"entry {entry_id!r}: 'seed' must be an int")


def load_suites(prompts_dir: Path, only_suites, only_ids):
    suites = {}
    seen = set()
    for path in sorted(p for p in prompts_dir.glob("*.jsonl") if not p.name.startswith(".")):
        name = path.stem
        if only_suites and name not in only_suites:
            continue
        entries = []
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as e:
                raise CaptureError(f"{path}:{lineno}: invalid JSON: {e}") from e
            validate_entry(entry, seen)
            if only_ids and entry["id"] not in only_ids:
                continue
            entries.append(entry)
        suites[name] = {"path": path, "entries": entries}
    if only_ids:
        captured = {e["id"] for s in suites.values() for e in s["entries"]}
        missing = only_ids - captured
        if missing:
            raise CaptureError(f"--only id(s) not found in selected suites: {sorted(missing)}")
    return suites


# --------------------------------------------------------------------------
# Selection log
# --------------------------------------------------------------------------

def read_log_lines(path: Path, start_byte=0, end_byte=None):
    """JSON objects appended to the selection log in [start_byte, end_byte)."""
    if not path.is_file():
        return []
    with path.open("rb") as f:
        f.seek(start_byte)
        data = f.read() if end_byte is None else f.read(end_byte - start_byte)
    out = []
    for lineno, line in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise CaptureError(
                f"selection log {path} (byte offset {start_byte}, line {lineno}): {e}"
            ) from e
    return out


def log_size(path: Path):
    return path.stat().st_size if path.is_file() else 0


def records_for_entry(raw_objects, entry_id, suite, log_path, prompt_len=None):
    """Tag and schema-check the raw selection records of one entry.

    `position` (schema v2) comes from the log when the instrumented
    binary emits it (one record per query token); otherwise it is
    derived as seq_len-1, which is exact for decode records and for
    prefill records logged per position. When prompt_len is known
    (server mode), phase is relabelled from position — prefill iff
    position < prompt_len — which is exact regardless of how the
    reference labelled its ubatches.
    """
    records = []
    for obj in raw_objects:
        if not isinstance(obj, dict):
            raise CaptureError(f"selection log {log_path}: record must be an object, got {obj!r}")
        if obj.get("type") in ("entry_start", "entry_end"):
            continue
        rec_entry = obj.get("entry_id", entry_id)
        if rec_entry != entry_id:
            raise CaptureError(
                f"selection log {log_path}: record for entry {rec_entry!r} "
                f"attributed to entry {entry_id!r}"
            )
        seq_len = obj.get("seq_len")
        position = obj.get("position")
        if position is None and isinstance(seq_len, int):
            position = seq_len - 1
        phase = obj.get("phase")
        if prompt_len is not None and isinstance(position, int):
            phase = "prefill" if position < prompt_len else "decode"
        rec = {
            "schema_version": trace_lib.FORMAT_VERSION,
            "id": entry_id,
            "suite": suite,
            "step": obj.get("step"),
            "phase": phase,
            "seq_len": seq_len,
            "layer": obj.get("layer"),
            "block_ids": obj.get("block_ids"),
            "partial_block": obj.get("partial_block"),
            "position": position,
        }
        records.append(rec)
    return records


def wait_log_stable(log_path, timeout_s=30.0, quiet_s=0.5):
    """Wait until the selection log stops growing (flush barrier).

    The instrumented binary fflush()es per record, but an HTTP response
    can still race the last writes; reading immediately could attribute
    stragglers to the next entry. Poll until no growth for quiet_s.
    """
    deadline = time.time() + timeout_s
    last_size = -1
    last_change = time.time()
    while time.time() < deadline:
        size = log_size(log_path)
        now = time.time()
        if size != last_size:
            last_size = size
            last_change = now
        elif now - last_change >= quiet_s:
            return size
        time.sleep(0.05)
    raise CaptureError(
        f"selection log {log_path} still growing after {timeout_s}s; "
        "refusing to attribute a moving log tail to an entry"
    )


def append_entry_end_marker(log_path, entry_id):
    """Append an entry_end marker after the flush barrier, so the next
    entry's byte window starts after a visible boundary in the log."""
    with Path(log_path).open("a", encoding="utf-8") as f:
        f.write(json.dumps({"type": "entry_end", "entry_id": entry_id,
                            "capture_driver": True}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def effective_ctx_size(cli_ctx, suites):
    """Managed-server context: at least the CLI default and at least
    every selected entry's ctx_size (entries may pin larger contexts,
    e.g. the 200K workload)."""
    needed = [cli_ctx]
    for suite in suites.values():
        for entry in suite["entries"]:
            if isinstance(entry.get("ctx_size"), int):
                needed.append(entry["ctx_size"])
    return max(needed)


# --------------------------------------------------------------------------
# Reference server (server mode)
# --------------------------------------------------------------------------

class Server:
    def __init__(self, base_url: str, timeout: float):
        self.base = base_url.rstrip("/")
        self.timeout = timeout

    def request(self, method, path, payload=None):
        data = None
        headers = {"Content-Type": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:2000]
            raise CaptureError(f"{method} {path} -> HTTP {e.code}: {body}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            raise CaptureError(f"{method} {path} failed: {e}") from e

    def wait_healthy(self, deadline_s=900):
        deadline = time.time() + deadline_s
        last = None
        while time.time() < deadline:
            try:
                self.request("GET", "/health")
                return
            except CaptureError as e:
                last = e
                time.sleep(2)
        raise CaptureError(f"server at {self.base} did not become healthy: {last}")

    def tokenize(self, content: str, add_special: bool):
        resp = self.request("POST", "/tokenize",
                              {"content": content, "add_special": add_special, "parse_special": True})
        tokens = resp.get("tokens")
        if not isinstance(tokens, list):
            raise CaptureError(f"/tokenize response has no 'tokens' list: {str(resp)[:500]}")
        return tokens

    def apply_template(self, messages):
        resp = self.request("POST", "/apply-template",
                              {"messages": messages, "add_generation_prompt": True})
        prompt = resp.get("prompt")
        if not isinstance(prompt, str):
            raise CaptureError(f"/apply-template response has no 'prompt' string: {str(resp)[:500]}")
        return prompt


def run_entry_greedy(server: Server, entry, *, seed):
    """Tokenize the prompt, run one greedy completion, return its ids."""
    if entry["kind"] == "chat":
        messages = [{"role": m["role"], "content": expand_content(m["content"])}
                    for m in entry["messages"]]
        rendered = server.apply_template(messages)
        prompt_ids = server.tokenize(rendered, add_special=False)
    else:
        prompt_text = (expand_parts(entry["prompt_parts"])
                       if "prompt_parts" in entry else entry["prompt"])
        prompt_ids = server.tokenize(prompt_text, add_special=True)
    n_predict = entry.get("n_predict", DEFAULT_N_PREDICT[entry["kind"]])
    resp = server.request("POST", "/completion", {
        "prompt": prompt_ids,
        "n_predict": n_predict,
        "temperature": PINNED_SAMPLING["temperature"],
        "top_k": PINNED_SAMPLING["top_k"],
        "top_p": PINNED_SAMPLING["top_p"],
        "repeat_penalty": PINNED_SAMPLING["repeat_penalty"],
        "seed": seed,
        "cache_prompt": False,
        "stream": False,
    })
    generated = resp.get("tokens") or [i.get("id") for i in resp.get("completion_probabilities") or []]
    if not isinstance(generated, list) or not generated or None in generated:
        raise CaptureError(
            f"entry {entry['id']!r}: completion response carries no generated token ids"
        )
    return prompt_ids, list(generated)


# --------------------------------------------------------------------------
# Provenance helpers
# --------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_files(model_arg):
    p = Path(model_arg).expanduser()
    if p.is_dir():
        files = sorted(p.glob("*.gguf"))
        if not files:
            raise CaptureError(f"--model directory {p} contains no .gguf files")
        first = next((f for f in files if "00001" in f.name), files[0])
        return first, files
    if p.is_file():
        return p, [p]
    raise CaptureError(f"--model path does not exist: {p}")


def detect_git_commit(binary: Path):
    for parent in [binary.parent, *binary.parents]:
        if (parent / ".git").exists():
            try:
                out = subprocess.run(
                    ["git", "-C", str(parent), "rev-parse", "HEAD"],
                    capture_output=True, text=True, timeout=15,
                )
                if out.returncode == 0:
                    remote = subprocess.run(
                        ["git", "-C", str(parent), "remote", "get-url", "origin"],
                        capture_output=True, text=True, timeout=15,
                    )
                    url = remote.stdout.strip().lower() if remote.returncode == 0 else ""
                    if "llama" not in url and "llama" not in parent.name.lower():
                        break
                    desc = subprocess.run(
                        ["git", "-C", str(parent), "describe", "--tags", "--always"],
                        capture_output=True, text=True, timeout=15,
                    )
                    return {
                        "commit": out.stdout.strip(),
                        "remote": remote.stdout.strip() if remote.returncode == 0 else None,
                        "describe": desc.stdout.strip() if desc.returncode == 0 else None,
                        "checkout": str(parent),
                    }
            except (OSError, subprocess.SubprocessError):
                pass
            break
    return None


def binary_version(binary: Path):
    try:
        out = subprocess.run([str(binary), "--version"], capture_output=True, text=True, timeout=30)
        text = (out.stdout + out.stderr).strip()
        return text.splitlines()[0] if text else None
    except (OSError, subprocess.SubprocessError):
        return None


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def parse_qsa_layers(text):
    if not text:
        return None
    try:
        layers = [int(x) for x in text.split(",") if x.strip()]
    except ValueError as e:
        raise CaptureError(f"--qsa-layers must be comma-separated ints: {e}") from e
    if not layers or len(set(layers)) != len(layers) or any(layer < 0 for layer in layers):
        raise CaptureError(f"--qsa-layers must be distinct non-negative ints, got {text!r}")
    return layers


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompts-dir", default=str(Path(__file__).parent / "prompts"))
    ap.add_argument("--out", default=str(Path(__file__).parent / "dataset"),
                    help="output trace directory (must not exist unless --force)")
    ap.add_argument("--selection-log", required=False,
                    help="JSON-lines selection log written by the instrumented reference run")
    ap.add_argument("--model", help="GGUF file or directory of split .gguf files (managed-server mode)")
    ap.add_argument("--server-bin", default=os.environ.get("LLAMA_SERVER", "llama-server"))
    ap.add_argument("--base-url", help="attach to an already-running reference server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--ctx-size", type=int, default=131072)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--cache-type-k", default="q8_0")
    ap.add_argument("--cache-type-v", default="q8_0")
    ap.add_argument("--flash-attn", default="on", choices=["on", "off", "auto"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--suite", action="append", dest="suites", help="only this suite (repeatable)")
    ap.add_argument("--only", help="comma-separated entry ids to capture")
    ap.add_argument("--validate-only", action="store_true",
                    help="validate the workload suites (and the geometry flags) and exit")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output directory")
    ap.add_argument("--skip-model-hash", action="store_true")
    ap.add_argument("--request-timeout", type=float, default=1800.0)
    ap.add_argument("--indexer-block-tokens", type=int,
                    default=trace_lib.DEFAULT_INDEXER_BLOCK_TOKENS)
    ap.add_argument("--top-blocks", type=int, default=trace_lib.DEFAULT_TOP_BLOCKS)
    ap.add_argument("--physical-block-tokens", type=int,
                    default=trace_lib.DEFAULT_PHYSICAL_BLOCK_TOKENS)
    ap.add_argument("--qsa-layers",
                    help="comma-separated sparse-attention layer ids the trace must contain")
    args = ap.parse_args(argv)

    geometry = {
        "indexer_block_tokens": args.indexer_block_tokens,
        "top_blocks": args.top_blocks,
        "physical_block_tokens": args.physical_block_tokens,
        "qsa_layers": None,
    }
    try:
        trace_lib.validate_geometry(
            geometry["indexer_block_tokens"], geometry["top_blocks"],
            geometry["physical_block_tokens"],
        )
        geometry["qsa_layers"] = parse_qsa_layers(args.qsa_layers)
    except (trace_lib.TraceError, CaptureError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    only_ids = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    prompts_dir = Path(args.prompts_dir)
    if not prompts_dir.is_dir():
        print(f"error: prompts dir not found: {prompts_dir}", file=sys.stderr)
        return 2
    try:
        suites = load_suites(prompts_dir, set(args.suites) if args.suites else None, only_ids)
    except CaptureError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    total = sum(len(s["entries"]) for s in suites.values())
    if args.validate_only:
        for name, s in suites.items():
            print(f"{name}: {len(s['entries'])} entries")
        print(f"ok: {total} entries validated")
        return 0

    if not args.selection_log:
        print("error: --selection-log is required to capture a trace "
              "(or run with --validate-only)", file=sys.stderr)
        return 2
    log_path = Path(args.selection_log).expanduser()
    server_mode = bool(args.model or args.base_url)
    if not server_mode and not log_path.is_file():
        print(f"error: selection log not found: {log_path} "
              "(import mode reads a pre-recorded instrumented run)", file=sys.stderr)
        return 2

    out_dir = Path(args.out)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        print(f"error: output dir {out_dir} exists and is non-empty; "
              "pass --force to overwrite the trace dataset", file=sys.stderr)
        return 2

    proc = None
    server_argv = None
    model_entry = None
    try:
        first_model = None
        if args.model:
            first_model, files = model_files(args.model)
            model_entry = {"files": [], "hashed": not args.skip_model_hash}
            for f in files:
                rec = {"name": f.name, "size_bytes": f.stat().st_size}
                if not args.skip_model_hash:
                    rec["sha256"] = sha256_file(f)
                model_entry["files"].append(rec)

        server = None
        if server_mode:
            if args.base_url:
                base_url = args.base_url
            else:
                binary = Path(shutil.which(args.server_bin) or args.server_bin).expanduser()
                if not binary.is_file():
                    print(f"error: server binary not found: {args.server_bin}", file=sys.stderr)
                    return 2
                base_url = f"http://{args.host}:{args.port}"
                server_argv = [
                    str(binary), "-m", str(first_model),
                    "--host", args.host, "--port", str(args.port),
                    "-c", str(effective_ctx_size(args.ctx_size, suites)),
                    "-np", "1",
                    "-ngl", str(args.ngl),
                    "--kv-offload",
                    "-ctk", args.cache_type_k,
                    "-ctv", args.cache_type_v,
                    "-fa", args.flash_attn,
                ]
                print(f"launching: {' '.join(server_argv)}", file=sys.stderr)
                out_dir.parent.mkdir(parents=True, exist_ok=True)
                server_log = (out_dir.parent / (out_dir.name + ".server.log")).open("wb")
                # The instrumented binary learns where to append from the
                # environment (see instrumentation/README.md); without
                # this plumbing a managed capture can never produce records.
                server_env = {
                    **os.environ,
                    "LLAMA_INDEXER_SELECTION_LOG": str(log_path),
                    "LLAMA_INDEXER_BLOCK_TOKENS": str(geometry["indexer_block_tokens"]),
                }
                proc = subprocess.Popen(server_argv, stdout=server_log, stderr=server_log,
                                        start_new_session=True, env=server_env)
            server = Server(base_url, args.request_timeout)
            server.wait_healthy()

        # Import mode: parse the whole log up front, keyed by entry markers.
        import_entries = {}
        if not server_mode:
            current = None
            for obj in read_log_lines(log_path):
                if not isinstance(obj, dict):
                    raise CaptureError(f"selection log {log_path}: record must be an object")
                if obj.get("type") == "entry_start":
                    entry_id = obj.get("entry_id")
                    if not isinstance(entry_id, str) or not entry_id:
                        raise CaptureError(
                            f"selection log {log_path}: entry_start needs a string entry_id"
                        )
                    if entry_id in import_entries:
                        raise CaptureError(
                            f"selection log {log_path}: duplicate entry_start for {entry_id!r}"
                        )
                    current = {
                        "prompt_token_ids": obj.get("prompt_token_ids"),
                        "generated_token_ids": obj.get("generated_token_ids"),
                        "objects": [],
                    }
                    import_entries[entry_id] = current
                elif obj.get("type") == "entry_end":
                    if current is None or import_entries.get(obj.get("entry_id")) is not current:
                        raise CaptureError(
                            f"selection log {log_path}: entry_end without a matching entry_start"
                        )
                    current = None
                else:
                    if current is None:
                        raise CaptureError(
                            f"selection log {log_path}: selection record outside any "
                            "entry_start/entry_end block"
                        )
                    current["objects"].append(obj)
            if current is not None:
                raise CaptureError(
                    f"selection log {log_path}: last entry block is never closed by entry_end"
                )

        if out_dir.exists() and args.force:
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        def validate_entry_records(records, entry_id):
            try:
                trace_lib.validate_sequence(
                    records, qsa_layers=geometry["qsa_layers"],
                    indexer_block_tokens=geometry["indexer_block_tokens"],
                    top_blocks=geometry["top_blocks"],
                )
            except trace_lib.TraceError as e:
                raise CaptureError(f"entry {entry_id!r}: {e}") from e

        manifest_suites = {}
        entry_index = []
        entries_meta = []
        for name in sorted(suites):
            suite = suites[name]
            if not suite["entries"]:
                continue
            suite_records = []
            for entry in suite["entries"]:
                seed = entry.get("seed", args.seed)
                if server_mode:
                    start = log_size(log_path)
                    prompt_ids, generated_ids = run_entry_greedy(server, entry, seed=seed)
                    wait_log_stable(log_path)
                    raw = read_log_lines(log_path, start_byte=start)
                    append_entry_end_marker(log_path, entry["id"])
                    records = records_for_entry(raw, entry["id"], name, log_path,
                                                  prompt_len=len(prompt_ids))
                else:
                    imported = import_entries.get(entry["id"])
                    if imported is None:
                        raise CaptureError(
                            f"entry {entry['id']!r}: no entry block in selection log {log_path}"
                        )
                    prompt_ids = imported["prompt_token_ids"]
                    generated_ids = imported["generated_token_ids"]
                    if not isinstance(prompt_ids, list) or not isinstance(generated_ids, list):
                        raise CaptureError(
                            f"entry {entry['id']!r}: entry_start must carry "
                            "prompt_token_ids and generated_token_ids lists"
                        )
                    records = records_for_entry(
                        imported["objects"], entry["id"], name, log_path)
                if not records:
                    raise CaptureError(
                        f"entry {entry['id']!r}: completion produced no records in "
                        f"selection log {log_path}; the reference binary must be "
                        "instrumented to append per-(step, layer) selections there "
                        "(see FORMAT.md) -- a stock server cannot produce a trace"
                    )
                validate_entry_records(records, entry["id"])
                suite_records.extend(records)
                steps = sorted({r["step"] for r in records})
                phases = {}
                for r in records:
                    phases[r["phase"]] = phases.get(r["phase"], 0) + 1
                meta = {
                    "id": entry["id"],
                    "suite": name,
                    "kind": entry["kind"],
                    "ctx_size": entry.get("ctx_size"),
                    "seed": seed,
                    "prompt_token_ids": prompt_ids,
                    "generated_token_ids": generated_ids,
                    "steps": len(steps),
                    "layers": sorted({r["layer"] for r in records}),
                    "records": len(records),
                    "phase_records": phases,
                }
                entries_meta.append(meta)
                entry_index.append({
                    "id": entry["id"], "suite": name, "kind": entry["kind"],
                    "prompt_tokens": len(prompt_ids),
                    "generated_tokens": len(generated_ids),
                    "steps": len(steps), "records": len(records),
                })
                print(f"[{name}] {entry['id']}: {len(prompt_ids)} prompt tok, "
                      f"{len(generated_ids)} generated tok, {len(steps)} steps, "
                      f"{len(records)} selection records", file=sys.stderr)

            suite_path = out_dir / f"{name}.jsonl"
            with suite_path.open("w", encoding="utf-8") as f:
                for rec in suite_records:
                    f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            manifest_suites[name] = {
                "file": suite_path.name,
                "sha256": sha256_file(suite_path),
                "entries": sum(1 for m in entries_meta if m["suite"] == name),
                "records": len(suite_records),
            }

        entries_path = out_dir / "entries.jsonl"
        with entries_path.open("w", encoding="utf-8") as f:
            for meta in entries_meta:
                f.write(json.dumps(meta, ensure_ascii=False, separators=(",", ":")) + "\n")

        binary_path = None
        version_output = None
        git_info = None
        if server_argv is not None:
            binary_path = server_argv[0]
            version_output = binary_version(Path(binary_path))
            git_info = detect_git_commit(Path(binary_path))

        if server_argv is not None:
            capture_info = {
                "mode": "managed",
                "base_url": base_url,
                "server_argv": server_argv,
                "ctx_size": effective_ctx_size(args.ctx_size, suites),
                "slot_ctx_size": effective_ctx_size(args.ctx_size, suites),
                "ngl": args.ngl,
                "parallel_slots": 1,
                "kv_offload": True,
                "kv_cache_types": {"k": args.cache_type_k, "v": args.cache_type_v},
                "flash_attn": args.flash_attn,
            }
        elif server_mode:
            capture_info = {
                "mode": "attached",
                "base_url": base_url,
                "server_argv": None,
                "ctx_size": None,
                "slot_ctx_size": None,
                "ngl": None,
                "parallel_slots": None,
                "kv_offload": None,
                "kv_cache_types": None,
                "flash_attn": None,
            }
        else:
            capture_info = {"mode": "import"}
        capture_info.update({
            "sampling": {**PINNED_SAMPLING, "seed": args.seed},
            "geometry": geometry,
            "selection_log": {
                "path": str(log_path),
                "sha256": sha256_file(log_path),
                "size_bytes": log_path.stat().st_size,
            },
        })

        manifest = {
            "format_version": trace_lib.FORMAT_VERSION,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "capture": capture_info,
            "reference": {
                "binary": binary_path,
                "version_output": version_output,
                "git": git_info,
            },
            "model": model_entry,
            "suites": manifest_suites,
            "entries_file": entries_path.name,
            "entries_sha256": sha256_file(entries_path),
            "entries": entry_index,
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {total} entries to {out_dir}", file=sys.stderr)
        return 0
    except (CaptureError, trace_lib.TraceError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=15)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass


if __name__ == "__main__":
    sys.exit(main())
