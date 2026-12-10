"""Stub-server tests for the golden capture driver.

Run: python3 -m unittest discover -s tools/golden/tests -v
No llama.cpp, model, or GPU required: a canned HTTP server implements
/health, /props, /tokenize, /apply-template, /completion and
/v1/chat/completions with deterministic responses.
"""

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import capture_golden as cg  # noqa: E402


def canned_probs(token_ids, k=2):
    out = []
    for i, tid in enumerate(token_ids):
        tops = [{"id": tid, "token": f"<{tid}>", "bytes": [], "logprob": -0.25 * (i + 1)}]
        for j in range(k - 1):
            tops.append({"id": tid + 1000 + j, "token": "<alt>", "bytes": [], "logprob": -2.5 - j})
        out.append({
            "id": tid,
            "token": f"<{tid}>",
            "bytes": [ord("<"), ord(str(tid)[0]), ord(">")],
            "logprob": -0.25 * (i + 1),
            "top_logprobs": tops,
        })
    return out


class StubHandler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._json({"status": "ok"})
        elif self.path == "/props":
            self._json({
                "build_info": "stub-build-1",
                "total_slots": 1,
                "default_generation_settings": {"n_ctx": 4096},
            })
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/tokenize":
            ids = [100 + (b % 50) for b in body["content"].encode()]
            if body.get("add_special"):
                ids = [2] + ids
            self._json({"tokens": ids})
        elif self.path == "/apply-template":
            assert body.get("add_generation_prompt") is True
            prompt = "".join(m["content"] for m in body["messages"])
            self._json({"prompt": "TEMPLATE[" + prompt + "]"})
        elif self.path == "/completion":
            assert body["temperature"] == 0.0 and body["top_k"] == 1
            assert body["repeat_penalty"] == 1.0
            assert body["cache_prompt"] is False
            # n_probs=1 requests are capture_chat's prompt-id replay check;
            # they must reproduce the stub chat stream [301, 302].
            gen = [301, 302] if body.get("n_probs") == 1 else [201, 202, 203]
            self._json({
                "content": "abc", "tokens": gen,
                "completion_probabilities": canned_probs(gen, k=body.get("n_probs") or 1),
                "stop_type": "eos", "tokens_evaluated": len(body["prompt"]),
                "tokens_predicted": len(gen),
            })
        elif self.path == "/v1/chat/completions":
            assert body["temperature"] == 0.0 and body["logprobs"] is True
            gen = [301, 302]
            self._json({
                "choices": [{
                    "message": {"content": "hi", "reasoning_content": "thinking aloud"},
                    "finish_reason": "stop",
                    "logprobs": {"content": canned_probs(gen, k=body.get("top_logprobs") or 1)},
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            })
        else:
            self.send_error(404)


SUITES = {
    "s_chat": [
        {"id": "c1", "kind": "chat", "n_predict": 8,
         "messages": [{"role": "user", "content": "hello"}]},
    ],
    "s_raw": [
        {"id": "r1", "kind": "raw", "prompt_parts": [
            {"repeat": "ab", "count": 3}, {"text": "!"}]},
    ],
}


class CaptureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def _write_suites(self, root):
        prompts = Path(root) / "prompts"
        prompts.mkdir(parents=True)
        for name, entries in SUITES.items():
            with (prompts / f"{name}.jsonl").open("w") as f:
                for e in entries:
                    f.write(json.dumps(e) + "\n")
        return prompts

    def test_expand_parts(self):
        self.assertEqual(
            cg.expand_parts([{"repeat": "ab", "count": 3}, {"text": "!"}]), "ababab!")
        with self.assertRaises(cg.CaptureError):
            cg.expand_parts([{"repeat": "ab"}])

    def test_capture_end_to_end(self):
        with TemporaryDirectory() as td:
            prompts = self._write_suites(td)
            out = Path(td) / "dataset"
            rc = cg.main([
                "--prompts-dir", str(prompts), "--out", str(out),
                "--base-url", f"http://127.0.0.1:{self.port}",
                # Attached mode: --ctx-size is a CLI guess, not a fact; the
                # effective ctx must come from /props (4096 in the stub).
                "--ctx-size", "2048", "--top-k-logprobs", "5",
            ])
            self.assertEqual(rc, 0)

            chat = json.loads((out / "s_chat.jsonl").read_text().strip())
            self.assertEqual(chat["id"], "c1")
            self.assertTrue(chat["rendered_prompt"].startswith("TEMPLATE["))
            self.assertEqual(
                [t["token_id"] for t in chat["generated_tokens"]], [301, 302])
            self.assertEqual(chat["generated_tokens"][0]["top_logprobs"][0],
                             {"token_id": 301, "logprob": -0.25})
            self.assertEqual(chat["reasoning_text"], "thinking aloud")
            self.assertNotIn(2, chat["prompt_token_ids"])  # chat: no extra BOS

            raw = json.loads((out / "s_raw.jsonl").read_text().strip())
            self.assertEqual(raw["prompt_text"], "ababab!")
            self.assertEqual(raw["prompt_token_ids"][0], 2)  # raw: BOS added
            self.assertEqual(
                [t["token_id"] for t in raw["generated_tokens"]], [201, 202, 203])

            self.assertEqual(chat["ctx_size"], 4096)  # from /props, not --ctx-size
            self.assertEqual(len(chat["generated_tokens"][0]["top_logprobs"]), 5)

            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["format_version"], 1)
            self.assertEqual(manifest["reference"]["build_info"], "stub-build-1")
            self.assertEqual(manifest["suites"]["s_raw"]["entries"], 1)
            self.assertEqual(len(manifest["entries"]), 2)
            # Attached provenance: /props-reported facts only, never CLI defaults.
            cap = manifest["capture"]
            self.assertEqual(cap["mode"], "attached")
            self.assertEqual(cap["parallel_slots"], 1)       # from /props total_slots
            self.assertEqual(cap["ctx_size"], 4096)          # slot_ctx * total_slots
            self.assertEqual(cap["slot_ctx_size"], 4096)
            self.assertIsNone(cap["kv_offload"])             # not exposed by /props
            self.assertIsNone(cap["kv_cache_types"])
            self.assertIsNone(cap["flash_attn"])
            self.assertIsNone(cap["ngl"])
            self.assertIsNone(cap["server_argv"])

            # Refuse to overwrite without --force.
            rc = cg.main([
                "--prompts-dir", str(prompts), "--out", str(out),
                "--base-url", f"http://127.0.0.1:{self.port}",
            ])
            self.assertNotEqual(rc, 0)

    def test_validate_only(self):
        with TemporaryDirectory() as td:
            prompts = self._write_suites(td)
            rc = cg.main(["--prompts-dir", str(prompts), "--validate-only"])
            self.assertEqual(rc, 0)


class ValidationTest(unittest.TestCase):
    def test_sampling_override_rejected(self):
        with self.assertRaises(cg.CaptureError):
            cg.validate_entry(
                {"id": "x", "kind": "raw", "prompt": "p", "temperature": 0.7}, set())

    def test_duplicate_id_rejected(self):
        seen = set()
        cg.validate_entry({"id": "x", "kind": "raw", "prompt": "p"}, seen)
        with self.assertRaises(cg.CaptureError):
            cg.validate_entry({"id": "x", "kind": "raw", "prompt": "q"}, seen)

    def test_top_logprobs_length_enforced(self):
        # A server ignoring the requested top-k must fail, not silently
        # degrade the KL signal (empty or short top lists).
        with self.assertRaises(cg.CaptureError):
            cg.normalize_top([], "x", expected=20)
        with self.assertRaises(cg.CaptureError):
            cg.normalize_top([{"id": 1, "logprob": -0.1}], "x", expected=20)
        out = cg.normalize_top([{"id": 1, "logprob": -0.1}], "x", expected=1)
        self.assertEqual(out, [{"token_id": 1, "logprob": -0.1}])

    def test_prompt_exceeding_ctx_rejected(self):
        with self.assertRaises(cg.CaptureError):
            cg.check_prompt_fits_ctx("x", [1, 2, 3], ctx_size=3)
        cg.check_prompt_fits_ctx("x", [1, 2], ctx_size=3)     # fits
        cg.check_prompt_fits_ctx("x", [1, 2, 3], ctx_size=None)  # unknown cap: skip


class ChatReplayTest(unittest.TestCase):
    def test_replay_mismatch_rejected(self):
        class FakeServer:
            def apply_template(self, messages):
                return "tmpl"

            def tokenize(self, content, add_special):
                return [1, 2]

            def request(self, method, path, payload=None):
                if path == "/v1/chat/completions":
                    return {
                        "choices": [{
                            "message": {"content": "x"},
                            "finish_reason": "stop",
                            "logprobs": {"content": canned_probs([301])},
                        }],
                        "usage": {},
                    }
                if path == "/completion":
                    return {"tokens": [999], "completion_probabilities": canned_probs([999], k=1)}
                raise AssertionError(path)

        entry = {"id": "c1", "kind": "chat",
                 "messages": [{"role": "user", "content": "hi"}]}
        with self.assertRaises(cg.CaptureError):
            cg.capture_chat(FakeServer(), entry, top_k_logprobs=2, seed=42, ctx_size=4096)


if __name__ == "__main__":
    unittest.main()
