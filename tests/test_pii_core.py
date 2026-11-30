"""Meaningful offline checks of annotation, leakage, parsing and metric behavior."""
import json
import math
import unittest
from contextlib import contextmanager
from pathlib import Path
import shutil
import uuid
from pii_core import *


@contextmanager
def test_directory():
    # Inherit workspace ACLs; Windows' private tempfile ACL can exclude a
    # sandboxed process even when its parent is writable.
    parent = Path(__file__).resolve().parent
    root = parent / ("_pii_test_" + uuid.uuid4().hex)
    root.mkdir()
    try:
        yield root
    finally:
        assert root.resolve().is_relative_to(parent) and root.name.startswith("_pii_test_")
        shutil.rmtree(root)


def row_for(text, triples, identifier="example"):
    return {"id": identifier, "text": text, "spans": [span_dict(Span(*s)) for s in triples],
            "group": identifier, "provenance": "test_fixture"}


def prediction(entities):
    return {"raw": json.dumps({"entities": [{"label": k, "text": v} for k, v in entities]})}


class AnnotationTests(unittest.TestCase):
    def test_hf_name_address_merge_and_no_socialnumber_to_sin(self):
        text = "Ana Li, 12 Pine St, Ottawa. SSN 123-45-6789; DL A1234567"
        raw = []
        for value, label in [("Ana", "GIVENNAME1"), ("Li", "LASTNAME1"), ("12", "BUILDING"),
                             ("Pine St", "STREET"), ("Ottawa", "CITY"),
                             ("123-45-6789", "SOCIALNUMBER"), ("A1234567", "DRIVERLICENSE")]:
            start = text.index(value)
            raw.append({"start": start, "end": start + len(value), "label": label, "value": value})
        row = normalize_hf({"source_text": text, "privacy_mask": raw, "language": "English"}, "a")
        pairs = [(s.label, text[s.start:s.end]) for s in spans_of(row)]
        self.assertEqual(pairs, [("PERSON", "Ana Li"), ("ADDRESS", "12 Pine St, Ottawa"), ("DRIVER_LICENSE", "A1234567")])
        self.assertNotIn("SIN", {s.label for s in spans_of(row)})

    def test_bad_annotation_not_repaired_by_guessing(self):
        with self.assertRaisesRegex(ValueError, "mismatch"):
            normalize_hf({"source_text": "Anna", "language": "en", "privacy_mask":
                          [{"start": 0, "end": 3, "value": "Anna", "label": "GIVENNAME1"}]}, "a")

    def test_non_english_rejected(self):
        self.assertIsNone(normalize_hf({"language": "French"}, "a"))

    def test_all_raw_classes_masked_in_template_groups(self):
        a = template_key("Contact Ana password abc123", [Span(8, 11, "PERSON"), Span(21, 27, "PASS")])
        b = template_key("Contact Bob password xyz999", [Span(8, 11, "PERSON"), Span(21, 27, "PASS")])
        self.assertEqual(a, b)
        self.assertEqual(split_for(a), split_for(b))

    def test_leakage_guard(self):
        row = row_for("Hello", [], "same")
        with self.assertRaisesRegex(AssertionError, "leakage"):
            assert_disjoint({"train": [row], "test": [row]})

    def test_synthetic_split_and_entity_surface_separation(self):
        data = {s: synthetic_rows(s, 120) for s in ("train", "dev", "test")}
        data["challenge"] = challenge_rows()
        assert_disjoint(data)
        for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]:
            for label in LABELS:
                av = {r["text"][s.start:s.end] for r in data[a] for s in spans_of(r) if s.label == label}
                bv = {r["text"][s.start:s.end] for r in data[b] for s in spans_of(r) if s.label == label}
                self.assertFalse(av & bv, (a, b, label))
        for rows in data.values():
            for r in rows:
                validate_spans(r["text"], spans_of(r))
                self.assertTrue(parse_prediction(gold_answer(r), r["text"])["schema_valid"])
        self.assertEqual(math.gcd(104729, 90_000_000), 1)


class ParsingTests(unittest.TestCase):
    def test_repeated_substrings_are_all_masked(self):
        parsed = parse_prediction(prediction([("PERSON", "Ana")])["raw"], "Ana and Ana")
        self.assertEqual([(s.start, s.end) for s in spans_of(parsed)], [(0, 3), (8, 11)])
        self.assertEqual(redact("Ana and Ana", parsed)["redacted_text"], "███ and ███")

    def test_json_fences_and_truncated_json_are_invalid(self):
        for raw in ['```json\n{"entities":[]}\n```', '{"entities":[', '{"entities":NaN}']:
            self.assertFalse(parse_prediction(raw, "Hello")["json_valid"])

    def test_hallucination_invalidates_entire_output(self):
        parsed = parse_prediction(prediction([("PERSON", "Ana"), ("PERSON", "Zoe")])["raw"], "Ana")
        self.assertTrue(parsed["json_valid"])
        self.assertFalse(parsed["schema_valid"])
        self.assertEqual(parsed["spans"], [])
        self.assertEqual(redact("Ana", parsed), {"status": "needs_review", "redacted_text": None})

    def test_duplicate_keys_and_entities_rejected(self):
        self.assertFalse(parse_prediction('{"entities":[],"entities":[]}', "x")["schema_valid"])
        raw = prediction([("PERSON", "Ana"), ("PERSON", "Ana")])["raw"]
        self.assertFalse(parse_prediction(raw, "Ana")["schema_valid"])

    def test_wrong_types_and_unknown_labels(self):
        for obj in [{"entities": [{"label": [], "text": "a"}]}, {"entities": [{"label": "SSN", "text": "a"}]},
                    {"entities": None}, [], {"entities": [{"label": "PERSON", "text": 9}]}]:
            self.assertFalse(parse_prediction(json.dumps(obj), "a")["schema_valid"])


class MetricTests(unittest.TestCase):
    def test_perfect_prediction(self):
        row = row_for("Ana arrived", [(0, 3, "PERSON")])
        metrics = aggregate([score_one(row, prediction([("PERSON", "Ana")]))])
        self.assertEqual(metrics["entity_micro"]["f1"], 1)
        self.assertEqual(metrics["entity_miss_rate_after_redaction"], 0)
        self.assertEqual(metrics["sensitive_character_leak_rate"], 0)

    def test_partial_redaction_leaks_and_counts_detection_error(self):
        row = row_for("Ana Li arrived", [(0, 6, "PERSON")])
        s = score_one(row, prediction([("PERSON", "Ana")]))
        self.assertEqual((s["tp"], s["fp"], s["fn"]), (0, 1, 1))
        self.assertEqual(s["missed_entities_after_redaction"], 1)
        self.assertEqual(s["leaked_chars"], 3)

    def test_wrong_label_is_detection_failure_but_can_mask_pii(self):
        row = row_for("Ana arrived", [(0, 3, "PERSON")])
        s = score_one(row, prediction([("ADDRESS", "Ana")]))
        self.assertEqual(s["fn"], 1)
        self.assertEqual(s["leaked_chars"], 0)
        self.assertEqual(s["missed_entities_after_redaction"], 0)

    def test_invalid_output_is_not_privacy_success(self):
        row = row_for("Ana arrived", [(0, 3, "PERSON")])
        s = score_one(row, {"raw": "bad json"})
        self.assertEqual(s["leaked_chars"], 3)
        self.assertEqual(s["fn"], 1)
        self.assertFalse(s["schema_valid"])

    def test_clean_message_false_alarm_and_empty_denominators(self):
        row = row_for("Order 12345", [])
        metrics = aggregate([score_one(row, prediction([("SIN", "12345")]))])
        self.assertEqual(metrics["clean_message_false_alarm_rate"], 1)
        self.assertEqual(metrics["unnecessary_character_redaction_rate"], 5 / 11)
        self.assertIsNone(metrics["sensitive_character_leak_rate"])
        self.assertIsNone(metrics["per_entity"]["SIN"]["recall"])

    def test_overlapping_predictions_do_not_double_count_masked_characters(self):
        row = row_for("Ana Li", [(0, 6, "PERSON")])
        s = score_one(row, prediction([("PERSON", "Ana Li"), ("ADDRESS", "Ana")]))
        self.assertEqual(s["unnecessary_redacted_chars"], 0)
        self.assertEqual(s["leaked_chars"], 0)

    def test_bootstrap_paired_order_and_improvement(self):
        row = row_for("Ana arrived", [(0, 3, "PERSON")])
        base = score_one(row, prediction([]))
        tuned = score_one(row, prediction([("PERSON", "Ana")]))
        ci = paired_bootstrap([base], [tuned], rounds=20)
        self.assertEqual(ci["ci95_low"], -1)
        self.assertEqual(ci["ci95_high"], -1)
        with self.assertRaises(ValueError):
            paired_bootstrap([base], [{**tuned, "id": "other"}], rounds=2)


class RuntimePureTests(unittest.TestCase):
    def test_native_bf16_detection_rejects_emulation_on_t4(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        from pii_runtime import native_bf16_supported
        calls = []
        def is_bf16_supported(including_emulation=True):
            calls.append(including_emulation)
            return including_emulation
        fake = SimpleNamespace(cuda=SimpleNamespace(is_bf16_supported=is_bf16_supported))
        with patch.dict(sys.modules, {"torch": fake}):
            self.assertFalse(native_bf16_supported())
        self.assertEqual(calls, [False])

    def test_validation_diagnostics_do_not_remove_headline_failures(self):
        row = row_for("Ana arrived", [(0, 3, "PERSON")])
        good = score_one(row, prediction([("PERSON", "Ana")]))
        bad = score_one(row, {"raw": "not json"})
        m = aggregate([good, bad])
        self.assertEqual(m["entity_micro"]["recall"], .5)
        self.assertEqual(m["valid_outputs_only_diagnostic"]["entity_micro"]["recall"], 1)
        self.assertEqual(m["validation_error_counts"], {"invalid_json": 1})

    def test_near_template_removal(self):
        from pii_runtime import remove_near_templates
        text = "a sufficiently long template with several words and private entity fields"
        candidates = [{"template": text}, {"template": "completely different short message"}]
        kept, dropped = remove_near_templates(candidates, [{"template": text}])
        self.assertEqual(dropped, 1)
        self.assertEqual(len(kept), 1)

    def test_completion_only_masking(self):
        from pii_runtime import encode_example
        class Tokenizer:
            eos_token_id = 999
            def apply_chat_template(self, messages, **kwargs):
                return "PROMPT:" + messages[-1]["content"] + "ANSWER:"
            def encode(self, value, **kwargs):
                return [ord(c) for c in value]
        encoded = encode_example(Tokenizer(), row_for("Hello", []))
        n = encoded["prefix_length"]
        self.assertTrue(all(x == -100 for x in encoded["labels"][:n]))
        self.assertEqual(encoded["labels"][n:], encoded["input_ids"][n:])
        self.assertEqual(encoded["input_ids"][-1], 999)

    def test_data_preparation_freeze_and_integrity(self):
        from pathlib import Path
        from unittest.mock import patch
        from pii_runtime import prepare_data

        class Tokenizer:
            eos_token_id = 999
            def apply_chat_template(self, messages, **kwargs):
                return "PROMPT:" + messages[-1]["content"] + "ANSWER:"
            def encode(self, value, **kwargs):
                return [ord(c) for c in value]

        config = dict(seed=42, max_length=1024, max_new_tokens=384,
                      hf_train=4, hf_dev=4, hf_test=4,
                      synthetic_train=24, synthetic_dev=24, synthetic_test=24)
        raw = []
        for split in ("train", "dev", "test"):
            for i in range(8):
                text = f"{split} unique message {i} for Ada"
                row = row_for(text, [(len(text) - 3, len(text), "PERSON")], f"{split}:{i}")
                row.update(split=split, template=f"{split} {i} unique example wording", provenance="hf_english")
                raw.append(row)
        with test_directory() as directory:
            root = Path(directory)
            assert root.resolve().is_relative_to(Path(__file__).resolve().parent)
            with patch("pii_runtime.load_english_hf", return_value=(raw, {})):
                data = prepare_data(config, {}, root, Tokenizer())
                self.assertEqual(len(data["train"]), 28)
                self.assertEqual(prepare_data(config, {}, root, Tokenizer()), data)
                altered = json.loads((root / "prepared_data.json").read_text(encoding="utf-8"))
                altered["test"][0]["text"] += " edited"
                (root / "prepared_data.json").write_text(json.dumps(altered), encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "changed"):
                    prepare_data(config, {}, root, Tokenizer())

    def test_report_export_preserves_missing_class_support(self):
        from pathlib import Path
        from pii_runtime import export_results
        row = row_for("Ana arrived", [(0, 3, "PERSON")])
        metrics = aggregate([score_one(row, prediction([("PERSON", "Ana")]))])
        with test_directory() as directory:
            root = Path(directory)
            assert root.resolve().is_relative_to(Path(__file__).resolve().parent)
            rows, status = export_results(root, {"baseline": {"hf_test": metrics}, "tuned": {"hf_test": metrics}}, {})
            self.assertEqual(status["hf_test"]["status"], "insufficient_evidence")
            self.assertIn("SIN", status["hf_test"]["absent_classes"])
            self.assertTrue((root / "comparison.csv").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
