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


def canned_probs(token_ids):
    return [
        {
            "id": tid,
            "token": f"<{tid}>",
            "bytes": [ord("<"), ord(str(tid)[0]), ord(">")],
            "logprob": -0.25 * (i + 1),
            "top_logprobs": [
                {"id": tid, "token": f"<{tid}>", "bytes": [], "logprob": -0.25 * (i + 1)},
                {"id": tid + 1000, "token": "<alt>", "bytes": [], "logprob": -2.5},
            ],
        }
        for i, tid in enumerate(token_ids)
    ]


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
            self._json({"build_info": "stub-build-1"})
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
            prompt = "".join(m["content"] for m in body["messages"])
            self._json({"prompt": "TEMPLATE[" + prompt + "]"})
        elif self.path == "/completion":
            assert body["temperature"] == 0.0 and body["top_k"] == 1
            assert body["repeat_penalty"] == 1.0
            assert body["cache_prompt"] is False
            gen = [201, 202, 203]
            self._json({
                "content": "abc", "tokens": gen,
                "completion_probabilities": canned_probs(gen),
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
                    "logprobs": {"content": canned_probs(gen)},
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
                "--ctx-size", "4096", "--top-k-logprobs", "5",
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

            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["format_version"], 1)
            self.assertEqual(manifest["reference"]["build_info"], "stub-build-1")
            self.assertEqual(manifest["suites"]["s_raw"]["entries"], 1)
            self.assertEqual(len(manifest["entries"]), 2)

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


if __name__ == "__main__":
    unittest.main()
