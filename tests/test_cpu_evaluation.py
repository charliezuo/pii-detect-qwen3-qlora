import contextlib
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from pii_core import digest
from test_pii_core import test_directory, row_for

SPEC = importlib.util.spec_from_file_location("cpu_evaluation", Path(__file__).resolve().parents[1] / "scripts/evaluate_cpu.py")
cpu = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cpu)


class CpuEvaluationTests(unittest.TestCase):
    def test_cache_rejects_wrong_text_or_engine_and_reuses_valid_output(self):
        rows = [row_for("hello", [], "one")]
        with test_directory() as directory:
            path = directory / "predictions.jsonl"
            candidates = [
                {"id": "one", "text_hash": digest("wrong"), "fingerprint": "current", "raw": '{"entities":[]}'},
                {"id": "one", "text_hash": digest("hello"), "fingerprint": "old", "raw": '{"entities":[]}'},
            ]
            cpu.write_jsonl(path, candidates)
            self.assertEqual(cpu.load_cache(path, rows, "current"), {})
            valid = {"id": "one", "text_hash": digest("hello"), "fingerprint": "current", "raw": '{"entities":[]}'}
            cpu.write_jsonl(path, [valid])
            self.assertEqual(cpu.load_cache(path, rows, "current")["one"], valid)

    def test_score_only_refuses_missing_cases(self):
        with test_directory() as directory:
            with self.assertRaises(RuntimeError):
                cpu.evaluate_suite("test", [row_for("hello", [], "one")], directory, None)

    def test_resumption_avoids_inference_and_keeps_invalid_output_failure(self):
        rows = [row_for("Email a@example.org", [(6, 19, "EMAIL")], "one")]
        with test_directory() as directory:
            cpu.write_jsonl(directory / "cpu_q8_tuned_test_predictions.jsonl", [{
                "id": "one", "text_hash": digest(rows[0]["text"]), "fingerprint": "current", "raw": "not json"}])
            def forbidden(*args):
                raise AssertionError("A matching cached generation must not be rerun")
            with contextlib.redirect_stdout(io.StringIO()):
                report, scored = cpu.evaluate_suite("test", rows, directory, "current", forbidden)
            self.assertEqual(report["entity_micro"]["fn"], 1)
            self.assertEqual(report["valid_schema_rate"], 0)
            self.assertEqual(report["sensitive_character_leak_rate"], 1)

    def test_request_contract_and_input_truncation_guard(self):
        client = cpu.LlamaClient("http://127.0.0.1:8765")
        with patch.object(client, "request", return_value={"content": '{"entities":[]}', "tokens_predicted": 5, "stop_type": "eos"}) as request:
            client.generate([1, 2, 3], 1.0)
            body = request.call_args.args[1]
            self.assertEqual(body["prompt"], [1, 2, 3])
            self.assertEqual(body["lora"], [{"id": 0, "scale": 1.0}])
            self.assertEqual(body["n_predict"], 512)
            self.assertNotIn("grammar", body)
        with patch.object(client, "request", return_value={"truncated": True}):
            with self.assertRaises(RuntimeError):
                client.generate([1], 1.0)

    def test_reference_client_does_not_send_messages_to_external_hosts(self):
        for url in ("https://example.com", "http://user:secret@localhost:8765", "http://127.0.0.1:8765/path"):
            with self.assertRaises(ValueError):
                cpu.validate_server_url(url)


if __name__ == "__main__":
    unittest.main()
