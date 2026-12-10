#!/usr/bin/env python3
"""Capture golden outputs from a llama.cpp reference server.

Implements the dataset format specified in FORMAT.md (schema v1).
Standard library only. See FORMAT.md for the full contract.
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

FORMAT_VERSION = 1
PINNED_SAMPLING = {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "repeat_penalty": 1.0}
FORBIDDEN_ENTRY_KEYS = {
    "temperature", "top_k", "top_p", "n_probs", "logprobs",
    "top_logprobs", "min_p", "mirostat", "typical_p", "repeat_penalty",
}
DEFAULT_N_PREDICT = {"chat": 128, "raw": 64}


class CaptureError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Prompt suites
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
            f"entry {entry_id!r} sets sampling key(s) {sorted(bad)}; sampling is pinned "
            "by the capture flags (see FORMAT.md) and may not be overridden per-entry"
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
            expand_content(msg.get("content"))  # validates; raises CaptureError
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
# HTTP client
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
        # add_generation_prompt defaults to true on both /apply-template and
        # /v1/chat/completions; pin it explicitly so a server default change
        # cannot silently diverge the rendered prompt from the chat request.
        resp = self.request("POST", "/apply-template",
                            {"messages": messages, "add_generation_prompt": True})
        prompt = resp.get("prompt")
        if not isinstance(prompt, str):
            raise CaptureError(f"/apply-template response has no 'prompt' string: {str(resp)[:500]}")
        return prompt


# --------------------------------------------------------------------------
# Per-entry capture
# --------------------------------------------------------------------------

def normalize_top(top_list, entry_id, expected=None):
    out = []
    for item in top_list or []:
        if "id" not in item or "logprob" not in item:
            raise CaptureError(
                f"entry {entry_id!r}: top-logprobs item lacks 'id'/'logprob' ({item!r}); "
                "reference server version does not match FORMAT.md assumptions"
            )
        out.append({"token_id": item["id"], "logprob": float(item["logprob"])})
    if expected is not None and len(out) != expected:
        raise CaptureError(
            f"entry {entry_id!r}: expected {expected} top logprobs per token, "
            f"got {len(out)}; the server is not honoring the requested top-k "
            "(its KL signal would be silently degraded)"
        )
    return out


def check_prompt_fits_ctx(entry_id, prompt_ids, ctx_size):
    if ctx_size is not None and len(prompt_ids) >= ctx_size:
        raise CaptureError(
            f"entry {entry_id!r}: prompt alone is {len(prompt_ids)} tokens, "
            f"not below the effective context size {ctx_size}; refusing to "
            "capture a context-truncated entry as golden"
        )


def check_token_in_top(entry_id, token_id, top_logprobs):
    # Greedy (temperature 0, top_k 1) sampling picks the argmax, so the
    # generated token must be present in its own pre-sampling top-k.
    if top_logprobs and token_id not in {t["token_id"] for t in top_logprobs}:
        raise CaptureError(
            f"entry {entry_id!r}: generated token {token_id} absent from its "
            "top logprobs; token/probability misalignment in server response"
        )


def verify_chat_prompt_ids(server: Server, entry_id, prompt_ids, expected_ids, *, seed):
    """Prove the recorded chat prompt ids reproduce the chat generation.

    The chat endpoint re-renders and re-tokenizes internally, so the ids from
    /apply-template + /tokenize are only inferred to be what it consumed.
    Replaying those exact ids through /completion (greedy, same seed) must
    reproduce the chat token stream token-for-token; any mismatch (e.g. a
    BOS difference) fails the capture instead of committing a silently
    invalid oracle entry. Tasks 13/18 replay prompt_token_ids, so this
    equivalence is what makes chat entries valid replay inputs.
    """
    resp = server.request("POST", "/completion", {
        "prompt": prompt_ids,
        "n_predict": len(expected_ids),
        "temperature": PINNED_SAMPLING["temperature"],
        "top_k": PINNED_SAMPLING["top_k"],
        "top_p": PINNED_SAMPLING["top_p"],
        "repeat_penalty": PINNED_SAMPLING["repeat_penalty"],
        "seed": seed,
        "n_probs": 1,
        "cache_prompt": False,
        "stream": False,
    })
    replay_ids = resp.get("tokens") or [i.get("id") for i in resp.get("completion_probabilities") or []]
    if replay_ids != expected_ids:
        raise CaptureError(
            f"entry {entry_id!r}: recorded prompt_token_ids do not reproduce the "
            f"chat generation via /completion replay (chat={expected_ids!r}, "
            f"replay={replay_ids!r}); refusing to commit an entry whose replay "
            "input differs from what the reference consumed"
        )


def capture_chat(server: Server, entry, *, top_k_logprobs, seed, ctx_size):
    messages = [{"role": m["role"], "content": expand_content(m["content"])}
                for m in entry["messages"]]
    rendered = server.apply_template(messages)
    # Template output already carries BOS/special tokens; do not add another BOS.
    prompt_ids = server.tokenize(rendered, add_special=False)
    check_prompt_fits_ctx(entry["id"], prompt_ids, ctx_size)
    n_predict = entry.get("n_predict", DEFAULT_N_PREDICT["chat"])
    resp = server.request("POST", "/v1/chat/completions", {
        "messages": messages,
        "temperature": PINNED_SAMPLING["temperature"],
        "top_k": PINNED_SAMPLING["top_k"],
        "top_p": PINNED_SAMPLING["top_p"],
        "repeat_penalty": PINNED_SAMPLING["repeat_penalty"],
        "seed": seed,
        "max_tokens": n_predict,
        "logprobs": True,
        "top_logprobs": top_k_logprobs,
        "stream": False,
        "cache_prompt": False,
    })
    try:
        choice = resp["choices"][0]
        content = choice["logprobs"]["content"]
        text = choice["message"]["content"]
        reasoning_text = choice["message"].get("reasoning_content")
    except (KeyError, IndexError, TypeError) as e:
        raise CaptureError(f"entry {entry['id']!r}: unexpected chat response shape: {e}") from e
    if not content:
        raise CaptureError(f"entry {entry['id']!r}: chat response has no generated tokens")
    tokens = []
    for item in content:
        if "id" not in item:
            raise CaptureError(
                f"entry {entry['id']!r}: chat logprobs item lacks token 'id' ({item!r}); "
                "reference server version does not match FORMAT.md assumptions"
            )
        top = normalize_top(item.get("top_logprobs"), entry["id"], expected=top_k_logprobs)
        check_token_in_top(entry["id"], item["id"], top)
        tokens.append({
            "token_id": item["id"],
            "text": item.get("token", ""),
            "bytes": item.get("bytes"),
            "logprob": float(item["logprob"]) if "logprob" in item else None,
            "top_logprobs": top,
        })
    verify_chat_prompt_ids(server, entry["id"], prompt_ids,
                           [t["token_id"] for t in tokens], seed=seed)
    return {
        "rendered_prompt": rendered,
        "prompt_token_ids": prompt_ids,
        "generated_text": text,
        "reasoning_text": reasoning_text,
        "generated_tokens": tokens,
        "finish_reason": choice.get("finish_reason"),
        "usage": resp.get("usage"),
        "timings": resp.get("timings"),
    }


def capture_raw(server: Server, entry, *, top_k_logprobs, seed, ctx_size):
    if "prompt_parts" in entry:
        prompt_text = expand_parts(entry["prompt_parts"])
    else:
        prompt_text = entry["prompt"]
    # Reference consumes the prompt as token ids, so the recorded ids are
    # exactly the ids sent. add_special=True: BOS handling matches a string
    # prompt submitted to llama.cpp CLI/server (recorded in the manifest).
    prompt_ids = server.tokenize(prompt_text, add_special=True)
    check_prompt_fits_ctx(entry["id"], prompt_ids, ctx_size)
    n_predict = entry.get("n_predict", DEFAULT_N_PREDICT["raw"])
    resp = server.request("POST", "/completion", {
        "prompt": prompt_ids,
        "n_predict": n_predict,
        "temperature": PINNED_SAMPLING["temperature"],
        "top_k": PINNED_SAMPLING["top_k"],
        "top_p": PINNED_SAMPLING["top_p"],
        "repeat_penalty": PINNED_SAMPLING["repeat_penalty"],
        "seed": seed,
        "n_probs": top_k_logprobs,
        "cache_prompt": False,
        "stream": False,
    })
    probs = resp.get("completion_probabilities")
    if not isinstance(probs, list) or not probs:
        raise CaptureError(
            f"entry {entry['id']!r}: /completion response has no 'completion_probabilities'; "
            "n_probs unsupported by this server version (see FORMAT.md)"
        )
    # Some server builds return an empty top-level "tokens" list; the
    # generated ids are then taken from completion_probabilities[].id.
    # When "tokens" is populated it must agree exactly.
    prob_ids = []
    for item in probs:
        if "id" not in item:
            raise CaptureError(f"entry {entry['id']!r}: completion_probabilities item lacks 'id': {item!r}")
        prob_ids.append(item["id"])
    token_ids = resp.get("tokens") or prob_ids
    if token_ids != prob_ids:
        raise CaptureError(
            f"entry {entry['id']!r}: token/probability misalignment: "
            f"tokens={token_ids!r} vs completion_probabilities ids={prob_ids!r}"
        )
    tokens = []
    for tok_id, item in zip(token_ids, probs):
        if item.get("id") != tok_id:
            raise CaptureError(
                f"entry {entry['id']!r}: token/probability id mismatch: {tok_id} vs {item.get('id')!r}"
            )
        top = normalize_top(item.get("top_logprobs"), entry["id"], expected=top_k_logprobs)
        check_token_in_top(entry["id"], tok_id, top)
        tokens.append({
            "token_id": tok_id,
            "text": item.get("token", ""),
            "bytes": item.get("bytes"),
            "logprob": float(item["logprob"]) if "logprob" in item else None,
            "top_logprobs": top,
        })
    return {
        "rendered_prompt": prompt_text,
        "prompt_token_ids": prompt_ids,
        "generated_text": resp.get("content", ""),
        "generated_tokens": tokens,
        "finish_reason": resp.get("stop_type"),
        "usage": {
            "prompt_tokens": resp.get("tokens_evaluated"),
            "completion_tokens": resp.get("tokens_predicted"),
        },
        "timings": resp.get("timings"),
    }


# --------------------------------------------------------------------------
# Provenance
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
        # Split GGUFs: the -00001-of-... part is the entry the server loads
        # (it pulls the remaining splits itself); prefer it over any
        # alphabetically-earlier auxiliary file (e.g. n-gram/PLE files).
        first = next((f for f in files if "00001" in f.name), files[0])
        return first, files
    if p.is_file():
        return p, [p]
    raise CaptureError(f"--model path does not exist: {p}")


def detect_git_commit(binary: Path):
    # Walk up from the binary looking for a checkout (e.g. /tmp/llama.cpp).
    for parent in [binary.parent, *binary.parents]:
        if (parent / ".git").exists():
            try:
                out = subprocess.run(
                    ["git", "-C", str(parent), "rev-parse", "HEAD"],
                    capture_output=True, text=True, timeout=15,
                )
                if out.returncode == 0:
                    # Only trust the checkout if it plausibly *is* llama.cpp;
                    # e.g. a Homebrew-installed binary sits inside the
                    # unrelated homebrew/brew git repo.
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

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompts-dir", default=str(Path(__file__).parent / "prompts"))
    ap.add_argument("--out", default=str(Path(__file__).parent / "dataset"),
                    help="output dataset directory (must not exist unless --force)")
    ap.add_argument("--model", help="GGUF file or directory of split .gguf files (managed-server mode)")
    ap.add_argument("--server-bin", default=os.environ.get("LLAMA_SERVER", "llama-server"))
    ap.add_argument("--base-url", help="attach to an already-running server instead of launching one")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--ctx-size", type=int, default=131072)
    ap.add_argument("--ngl", type=int, default=99, help="layers to offload to GPU (default: 99 = all)")
    ap.add_argument("--cache-type-k", default="q8_0",
                    help="server KV cache type for K (default: q8_0, the DESIGN baseline)")
    ap.add_argument("--cache-type-v", default="q8_0",
                    help="server KV cache type for V (default: q8_0, the DESIGN baseline)")
    ap.add_argument("--flash-attn", default="on", choices=["on", "off", "auto"],
                    help="server flash-attention setting (default: on, the DESIGN baseline)")
    ap.add_argument("--top-k-logprobs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--suite", action="append", dest="suites", help="only this suite (repeatable)")
    ap.add_argument("--only", help="comma-separated entry ids to capture")
    ap.add_argument("--validate-only", action="store_true", help="validate suites and exit")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output directory")
    ap.add_argument("--skip-model-hash", action="store_true")
    ap.add_argument("--request-timeout", type=float, default=1800.0)
    args = ap.parse_args(argv)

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

    out_dir = Path(args.out)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        print(f"error: output dir {out_dir} exists and is non-empty; "
              "pass --force to overwrite the golden dataset", file=sys.stderr)
        return 2
    if not args.base_url and not args.model:
        print("error: either --model (managed server) or --base-url (attached server) is required",
              file=sys.stderr)
        return 2
    if args.top_k_logprobs < 1:
        print("error: --top-k-logprobs must be >= 1", file=sys.stderr)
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
                "-c", str(args.ctx_size),
                "-np", "1",
                "-ngl", str(args.ngl),
                "--kv-offload",
                "-ctk", args.cache_type_k,
                "-ctv", args.cache_type_v,
                "-fa", args.flash_attn,
            ]
            print(f"launching: {' '.join(server_argv)}", file=sys.stderr)
            server_log_path = out_dir.parent / (out_dir.name + ".server.log")
            server_log_path.parent.mkdir(parents=True, exist_ok=True)
            server_log = server_log_path.open("wb")
            proc = subprocess.Popen(server_argv, stdout=server_log, stderr=server_log,
                                    start_new_session=True)

        server = Server(base_url, args.request_timeout)
        server.wait_healthy()

        # Server-reported info, when available (newer llama.cpp). In attached
        # mode this is the only provenance source: /props reports the slot
        # context size and slot count, but not KV-offload/cache-type/flash-attn,
        # so those are recorded as null (unknown) rather than assumed from
        # CLI defaults. Managed mode records the exact argv instead.
        props = {}
        try:
            props = server.request("GET", "/props") or {}
        except CaptureError:
            pass
        build_info = props.get("build_info") or props.get("system_info")
        managed = server_argv is not None
        slot_ctx = None
        total_slots = props.get("total_slots")
        if not isinstance(total_slots, int) or isinstance(total_slots, bool):
            total_slots = None
        dgs = props.get("default_generation_settings")
        if isinstance(dgs, dict) and isinstance(dgs.get("n_ctx"), int):
            slot_ctx = dgs["n_ctx"]
        # Effective per-request context cap: managed launches one slot, so
        # --ctx-size is the slot size; attached, only the reported slot size
        # is a fact (None = unknown, overflow checks are then skipped and
        # records carry ctx_size: null rather than a guessed number).
        effective_slot_ctx = args.ctx_size if managed else slot_ctx
        attached_total_ctx = (slot_ctx * total_slots
                              if slot_ctx is not None and total_slots is not None else None)

        if out_dir.exists() and args.force:
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        manifest_suites = {}
        index = []
        for name in sorted(suites):
            suite = suites[name]
            if not suite["entries"]:
                continue  # filtered out by --only/--suite; not part of this capture
            records = []
            for entry in suite["entries"]:
                seed = entry.get("seed", args.seed)
                if entry["kind"] == "chat":
                    result = capture_chat(server, entry, top_k_logprobs=args.top_k_logprobs,
                                          seed=seed, ctx_size=effective_slot_ctx)
                else:
                    result = capture_raw(server, entry, top_k_logprobs=args.top_k_logprobs,
                                         seed=seed, ctx_size=effective_slot_ctx)
                needed = len(result["prompt_token_ids"]) + len(result["generated_tokens"])
                if effective_slot_ctx is not None and needed > effective_slot_ctx:
                    raise CaptureError(
                        f"entry {entry['id']!r} used {needed} tokens > effective "
                        f"context size {effective_slot_ctx}; refusing to commit a "
                        "context-truncated entry as golden (raise --ctx-size "
                        "or fix the entry's ctx_size)"
                    )
                record = {
                    "schema_version": FORMAT_VERSION,
                    "id": entry["id"],
                    "suite": name,
                    "kind": entry["kind"],
                    "ctx_size": effective_slot_ctx,
                    "n_predict_requested": entry.get("n_predict", DEFAULT_N_PREDICT[entry["kind"]]),
                    "sampling": {**PINNED_SAMPLING, "seed": seed},
                    "prompt_sha256": hashlib.sha256(
                        result["rendered_prompt"].encode("utf-8")).hexdigest(),
                    "prompt_token_ids": result["prompt_token_ids"],
                    "generated_text": result["generated_text"],
                    "generated_tokens": result["generated_tokens"],
                    "finish_reason": result["finish_reason"],
                    "usage": result["usage"],
                    "timings": result["timings"],
                }
                if entry["kind"] == "chat":
                    record["messages"] = [{"role": m["role"], "content": expand_content(m["content"])}
                                          for m in entry["messages"]]
                    record["reasoning_text"] = result.get("reasoning_text")
                else:
                    record["prompt_text"] = result["rendered_prompt"]
                record["rendered_prompt"] = result["rendered_prompt"]
                records.append(record)
                index.append({
                    "id": entry["id"], "suite": name, "kind": entry["kind"],
                    "prompt_tokens": len(result["prompt_token_ids"]),
                    "generated_tokens": len(result["generated_tokens"]),
                    "finish_reason": result["finish_reason"],
                })
                print(f"[{name}] {entry['id']}: {len(result['prompt_token_ids'])} prompt tok, "
                      f"{len(result['generated_tokens'])} generated tok", file=sys.stderr)

            suite_path = out_dir / f"{name}.jsonl"
            with suite_path.open("w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            manifest_suites[name] = {
                "file": suite_path.name,
                "sha256": sha256_file(suite_path),
                "entries": len(records),
            }

        binary_path = None
        version_output = None
        git_info = None
        if server_argv is not None:
            binary_path = server_argv[0]
            version_output = binary_version(Path(binary_path))
            git_info = detect_git_commit(Path(binary_path))

        if managed:
            capture_info = {
                "mode": "managed",
                "base_url": base_url,
                "server_argv": server_argv,
                "ctx_size": args.ctx_size,
                "slot_ctx_size": args.ctx_size,
                "ngl": args.ngl,
                "parallel_slots": 1,
                "kv_offload": True,
                "kv_cache_types": {"k": args.cache_type_k, "v": args.cache_type_v},
                "flash_attn": args.flash_attn,
            }
        else:
            # Attached: record only what /props actually reported; fields it
            # does not expose (ngl, kv_offload, cache types, flash-attn) are
            # null, never the CLI defaults for a server we did not launch.
            capture_info = {
                "mode": "attached",
                "base_url": base_url,
                "server_argv": None,
                "ctx_size": attached_total_ctx,
                "slot_ctx_size": slot_ctx,
                "ngl": None,
                "parallel_slots": total_slots,
                "kv_offload": None,
                "kv_cache_types": None,
                "flash_attn": None,
            }
        capture_info.update({
            "top_k_logprobs": args.top_k_logprobs,
            # Default seed only; per-entry overrides are in each record.
            "sampling": {**PINNED_SAMPLING, "seed": args.seed},
            "bos_handling": "raw prompts tokenized with add_special=true; "
                            "chat prompts tokenized from template output with "
                            "add_special=false, then verified by /completion "
                            "replay of the recorded ids (capture_chat)",
        })

        manifest = {
            "format_version": FORMAT_VERSION,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "capture": capture_info,
            "reference": {
                "binary": binary_path,
                "version_output": version_output,
                "build_info": build_info,
                "git": git_info,
            },
            "model": model_entry,
            "suites": manifest_suites,
            "entries": index,
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {total} entries to {out_dir}", file=sys.stderr)
        return 0
    except CaptureError as e:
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
