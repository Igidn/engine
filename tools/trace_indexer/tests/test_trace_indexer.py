"""Tests for the trace capture driver and the overlap analyzer.

Run: python3 -m unittest discover -s tools/trace_indexer/tests -v
No reference binary, model, or GPU required: capture runs against a
pre-recorded selection log (import mode) or a stub HTTP server that
appends selection records to the log while serving, and the analyzer
runs on handcrafted traces with known overlaps.
"""

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze_overlap as ao  # noqa: E402
import capture_trace as ct  # noqa: E402
import trace_lib  # noqa: E402


def make_record(entry_id, suite, step, phase, seq_len, layer, block_ids):
    partial = (seq_len - 1) // 4 if seq_len > 0 else None
    return {
        "schema_version": 2,
        "id": entry_id,
        "suite": suite,
        "step": step,
        "phase": phase,
        "seq_len": seq_len,
        "layer": layer,
        "block_ids": list(block_ids),
        "partial_block": partial,
        "position": seq_len - 1,
    }


def write_jsonl(path, objects):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for obj in objects:
            f.write(json.dumps(obj) + "\n")


def sample_trace():
    """Two decode steps over seq_len 16 -> 17, layers 3 and 7.

    Layer 3, step 0: blocks {0,1} + partial 3; step 1: {1,2} + partial 4.
    Attended recall_next = |{1}| / |{1,2,4}| = 1/3, delta_new = 2 (2, 4).
    Layer 7 keeps blocks {0,1} but its partial advances 3 -> 4, so its
    attended recall is 2/3 with one new block (the new partial).
    Physical (16 blocks each): both steps touch only physical block 0,
    so physical recall is 1.0 for both layers.
    """
    return [
        make_record("e1", "s1", 0, "decode", 16, 3, [0, 1]),
        make_record("e1", "s1", 0, "decode", 16, 7, [0, 1]),
        make_record("e1", "s1", 1, "decode", 17, 3, [1, 2]),
        make_record("e1", "s1", 1, "decode", 17, 7, [0, 1]),
    ]


class AnalyzerTest(unittest.TestCase):
    def test_pair_metrics_and_aggregates(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "s1.jsonl"
            write_jsonl(path, sample_trace())
            report = ao.analyze([path], lags=[1])

        decode = report["decode_lag1"]["lag1:decode->decode"]
        attended = decode["attended"]
        self.assertEqual(attended["pairs"], 2)
        # attended recall values are 1/3 (layer 3) and 2/3 (layer 7)
        self.assertAlmostEqual(attended["recall_next"]["mean"], 0.5)
        self.assertAlmostEqual(attended["recall_next"]["max"], 2 / 3)
        self.assertAlmostEqual(attended["delta_new"]["mean"], 1.5)  # 2 and 1
        physical = decode["physical"]
        self.assertAlmostEqual(physical["recall_next"]["mean"], 1.0)
        # blocks (partial excluded): layer 3 recall 1/2, layer 7 recall 1.0
        self.assertAlmostEqual(decode["blocks"]["recall_next"]["mean"], 0.75)
        self.assertAlmostEqual(decode["blocks"]["delta_new"]["mean"], 0.5)
        self.assertEqual(report["inputs"]["entries"], 1)
        self.assertEqual(report["inputs"]["layers"], [3, 7])
        markdown = ao.render_markdown(report)
        self.assertIn("decode lag-1", markdown)
        self.assertIn("| 3 |", markdown)

    def test_by_layer_grouping(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "s1.jsonl"
            write_jsonl(path, sample_trace())
            report = ao.analyze([path], lags=[1])
        layer3 = report["by_layer"]["3"]["lag1:decode->decode"]["attended"]
        self.assertAlmostEqual(layer3["recall_next"]["mean"], 1 / 3)
        self.assertEqual(layer3["delta_new"]["mean"], 2.0)
        self.assertEqual(layer3["delta_dropped"]["mean"], 2.0)  # {0,1,3}->{1,2,4}: dropped {0,3}

    def test_phase_split_and_lag(self):
        # prefill step (seq_len 8) then two decode steps (9, 10)
        records = [
            make_record("e1", "s1", 0, "prefill", 8, 3, [0]),
            make_record("e1", "s1", 1, "decode", 9, 3, [0]),
            make_record("e1", "s1", 2, "decode", 10, 3, [0, 1]),
        ]
        with TemporaryDirectory() as td:
            path = Path(td) / "s1.jsonl"
            write_jsonl(path, records)
            report = ao.analyze([path], lags=[1, 2])
        self.assertIn("lag1:prefill->decode", report["overall"])
        self.assertIn("lag1:decode->decode", report["overall"])
        self.assertIn("lag2:prefill->decode", report["overall"])
        # decode lag-1 attended: {0,2}->{0,1,2}: recall 2/3
        stats = report["decode_lag1"]["lag1:decode->decode"]["attended"]
        self.assertAlmostEqual(stats["recall_next"]["mean"], 2 / 3)


class ValidationTest(unittest.TestCase):
    def _load(self, records):
        with TemporaryDirectory() as td:
            path = Path(td) / "s.jsonl"
            write_jsonl(path, records)
            return trace_lib.load_records([path])

    def test_valid_trace_loads(self):
        grouped = self._load(sample_trace())
        self.assertEqual(len(grouped["e1"]), 4)

    def test_duplicate_block_rejected(self):
        records = sample_trace()
        records[0]["block_ids"] = [0, 0]
        with self.assertRaises(trace_lib.TraceError):
            self._load(records)

    def test_partial_in_block_ids_rejected(self):
        records = sample_trace()
        records[0]["block_ids"] = [0, 3]  # 3 is the partial block at seq_len 16
        with self.assertRaises(trace_lib.TraceError):
            self._load(records)

    def test_out_of_range_block_rejected(self):
        records = sample_trace()
        records[0]["block_ids"] = [4]  # only blocks 0..3 exist at seq_len 16
        with self.assertRaises(trace_lib.TraceError):
            self._load(records)

    def test_wrong_partial_rejected(self):
        records = sample_trace()
        records[0]["partial_block"] = 2
        with self.assertRaises(trace_lib.TraceError):
            self._load(records)

    def test_step_gap_rejected(self):
        records = [r for r in sample_trace() if r["step"] == 0]
        for r in list(records):
            r2 = dict(r, step=2, seq_len=18)
            r2["partial_block"] = 4
            records.append(r2)
        with self.assertRaises(trace_lib.TraceError):
            self._load(records)

    def test_layer_set_change_rejected(self):
        records = sample_trace()
        records[3]["layer"] = 11  # step 1 now has layers {3, 11}
        with self.assertRaises(trace_lib.TraceError):
            self._load(records)

    def test_decode_seq_len_jump_rejected(self):
        records = sample_trace()
        for r in records:
            if r["step"] == 1:
                r["seq_len"] = 20
                r["partial_block"] = 4
        with self.assertRaises(trace_lib.TraceError):
            self._load(records)

    def test_position_required(self):
        records = sample_trace()
        del records[0]["position"]
        with self.assertRaises(trace_lib.TraceError):
            self._load(records)

    def test_position_must_match_seq_len(self):
        records = sample_trace()
        records[0]["position"] = records[0]["seq_len"] - 2
        with self.assertRaises(trace_lib.TraceError):
            self._load(records)

    def test_seq_len_zero_rejected(self):
        rec = make_record("e1", "s1", 0, "prefill", 0, 3, [0])
        with self.assertRaises(trace_lib.TraceError):
            trace_lib.validate_record(rec, "t")

    def test_malformed_record_not_silently_skipped(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "s.jsonl"
            path.write_text('{"bogus": 1}\n')
            with self.assertRaises(trace_lib.TraceError):
                trace_lib.load_records([path])

    def test_position_gap_rejected(self):
        records = sample_trace()
        # drop layer 3's position-15 record from step 0 -> gap for layer 3
        records = [r for r in records if not (r["layer"] == 3 and r["position"] == 15)]
        records.append(make_record("e1", "s1", 2, "decode", 18, 3, [0, 1]))
        with self.assertRaises(trace_lib.TraceError):
            self._load(records)

    def test_prefill_chunk_multiple_positions_validates(self):
        # one prefill step, two query positions (positions 7 and 8)
        records = [
            make_record("e1", "s1", 0, "prefill", 8, 3, [0]),
            make_record("e1", "s1", 0, "prefill", 9, 3, [0, 1]),
            make_record("e1", "s1", 1, "decode", 10, 3, [0, 1]),
        ]
        grouped = self._load(records)
        self.assertEqual(len(grouped["e1"]), 3)

    def test_top_blocks_cap_rejected(self):
        records = sample_trace()
        records[0]["block_ids"] = list(range(20))
        with self.assertRaises(trace_lib.TraceError):
            trace_lib.validate_record(records[0], "t", top_blocks=10)


IMPORT_PROMPTS = [
    {"id": "e1", "kind": "raw", "n_predict": 2, "prompt": "hello"},
    {"id": "e2", "kind": "chat", "n_predict": 2,
     "messages": [{"role": "user", "content": "hi"}]},
]


def import_log_objects():
    def raw(rec):
        return {k: rec[k] for k in
                ("step", "phase", "seq_len", "layer", "block_ids", "partial_block")}
    out = []
    for entry_id, suite in (("e1", "s_raw"), ("e2", "s_chat")):
        out.append({"type": "entry_start", "entry_id": entry_id,
                    "prompt_token_ids": [10, 11], "generated_token_ids": [20, 21]})
        for rec in sample_trace():
            obj = raw(rec)
            obj["entry_id"] = entry_id
            out.append(obj)
        out.append({"type": "entry_end", "entry_id": entry_id})
    return out


class ImportCaptureTest(unittest.TestCase):
    def _capture(self, td, log_objects, extra_args=()):
        root = Path(td)
        prompts = root / "prompts"
        prompts.mkdir(parents=True)
        write_jsonl(prompts / "s_raw.jsonl", [IMPORT_PROMPTS[0]])
        write_jsonl(prompts / "s_chat.jsonl", [IMPORT_PROMPTS[1]])
        log = root / "selections.jsonl"
        write_jsonl(log, log_objects)
        out = root / "dataset"
        rc = ct.main([
            "--prompts-dir", str(prompts), "--out", str(out),
            "--selection-log", str(log), *extra_args,
        ])
        return rc, out, log

    def test_import_end_to_end_then_analyze(self):
        with TemporaryDirectory() as td:
            rc, out, log = self._capture(td, import_log_objects())
            self.assertEqual(rc, 0)
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["format_version"], trace_lib.FORMAT_VERSION)
            self.assertEqual(manifest["capture"]["mode"], "import")
            self.assertEqual(manifest["capture"]["selection_log"]["sha256"],
                             ct.sha256_file(log))
            self.assertEqual(manifest["suites"]["s_raw"]["records"], 4)
            entries = [json.loads(l) for l in (out / "entries.jsonl").read_text().splitlines()]
            self.assertEqual({e["id"] for e in entries}, {"e1", "e2"})
            self.assertEqual(entries[0]["prompt_token_ids"], [10, 11])
            self.assertEqual(entries[0]["steps"], 2)

            report_path = Path(td) / "overlap.json"
            md_path = Path(td) / "overlap.md"
            rc = ao.main([str(out), "--out", str(report_path),
                          "--markdown", str(md_path)])
            self.assertEqual(rc, 0)
            report = json.loads(report_path.read_text())
            self.assertEqual(report["inputs"]["entries"], 2)
            self.assertTrue(md_path.read_text().startswith("# Indexer selection overlap"))

            # Refuse to overwrite without --force.
            rc = ct.main(["--prompts-dir", str(Path(td) / "prompts"),
                          "--out", str(out), "--selection-log", str(log)])
            self.assertNotEqual(rc, 0)

    def test_import_missing_entry_block_fails(self):
        objects = [o for o in import_log_objects()
                   if not (o.get("entry_id") == "e2" and o.get("type") == "entry_start")
                   and not (o.get("entry_id") == "e2" and o.get("type") == "entry_end")
                   and o.get("entry_id") != "e2"]
        with TemporaryDirectory() as td:
            rc, _, _ = self._capture(td, objects)
            self.assertNotEqual(rc, 0)

    def test_import_record_outside_entry_block_fails(self):
        objects = import_log_objects()
        stray = dict(objects[1])
        objects.insert(0, stray)
        with TemporaryDirectory() as td:
            rc, _, _ = self._capture(td, objects)
            self.assertNotEqual(rc, 0)


class ManagedServerTest(unittest.TestCase):
    def test_effective_ctx_size_honors_entry_ctx(self):
        suites = {"s": {"entries": [{"ctx_size": 262144}, {}, {"ctx_size": 8192}]}}
        self.assertEqual(ct.effective_ctx_size(131072, suites), 262144)
        self.assertEqual(ct.effective_ctx_size(300000, suites), 300000)


SELECTION_LOG = None  # path set by ServerCaptureTest
DELAY_SELECTIONS_S = 0.0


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
            if SELECTION_LOG is not None:
                def emit():
                    with Path(SELECTION_LOG).open("a", encoding="utf-8") as f:
                        for rec in sample_trace():
                            f.write(json.dumps(
                                {k: rec[k] for k in ("step", "phase", "seq_len", "layer",
                                                      "block_ids", "partial_block")}) + "\n")
                if DELAY_SELECTIONS_S > 0:
                    threading.Timer(DELAY_SELECTIONS_S, emit).start()
                else:
                    emit()
            self._json({"content": "abc", "tokens": [201, 202],
                        "stop_type": "eos", "tokens_evaluated": len(body["prompt"]),
                        "tokens_predicted": 2})
        else:
            self.send_error(404)


class ServerCaptureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def _run(self, td, *, emit_selections=True, delay_s=0.0):
        global SELECTION_LOG, DELAY_SELECTIONS_S
        DELAY_SELECTIONS_S = delay_s
        root = Path(td)
        prompts = root / "prompts"
        prompts.mkdir(parents=True)
        write_jsonl(prompts / "s_raw.jsonl", [IMPORT_PROMPTS[0]])
        log = root / "selections.jsonl"
        log.write_text("", encoding="utf-8")
        SELECTION_LOG = str(log) if emit_selections else None
        try:
            return ct.main([
                "--prompts-dir", str(prompts), "--out", str(root / "dataset"),
                "--base-url", f"http://127.0.0.1:{self.port}",
                "--selection-log", str(log),
            ]), root / "dataset"
        finally:
            SELECTION_LOG = None
            DELAY_SELECTIONS_S = 0.0

    def test_server_capture_tags_appended_records(self):
        with TemporaryDirectory() as td:
            rc, out = self._run(td)
            self.assertEqual(rc, 0)
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["capture"]["mode"], "attached")
            records = [json.loads(l) for l in (out / "s_raw.jsonl").read_text().splitlines()]
            self.assertEqual(len(records), 4)
            self.assertTrue(all(r["id"] == "e1" for r in records))

    def test_server_capture_waits_for_delayed_flush(self):
        # Selections appended 0.2s AFTER the HTTP response must still be
        # attributed to this entry (wait_log_stable flush barrier), not
        # lost or leaked into the next entry.
        with TemporaryDirectory() as td:
            rc, out = self._run(td, delay_s=0.2)
            self.assertEqual(rc, 0)
            records = [json.loads(l) for l in (out / "s_raw.jsonl").read_text().splitlines()]
            self.assertEqual(len(records), 4)
            # position derived from seq_len in the raw log (stub emits none)
            self.assertTrue(all(r["position"] == r["seq_len"] - 1 for r in records))

    def test_server_capture_without_selections_fails(self):
        with TemporaryDirectory() as td:
            rc, _ = self._run(td, emit_selections=False)
            self.assertNotEqual(rc, 0)


class WorkloadTest(unittest.TestCase):
    def test_repo_workloads_validate(self):
        prompts = Path(__file__).resolve().parent.parent / "prompts"
        rc = ct.main(["--prompts-dir", str(prompts), "--validate-only"])
        self.assertEqual(rc, 0)

    def test_repo_workload_categories_present(self):
        prompts = Path(__file__).resolve().parent.parent / "prompts"
        names = {p.stem for p in prompts.glob("*.jsonl")}
        self.assertEqual(names, {"agent_conversation", "code", "reasoning"})


if __name__ == "__main__":
    unittest.main()
