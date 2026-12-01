import json
import unittest

from app_presenter import InputError, highlighted_segments, present, validate_input


class AppPresentationTests(unittest.TestCase):
    def test_utf8_limit_is_bytes_and_never_truncates(self):
        self.assertEqual(validate_input("é" * 2560), "é" * 2560)
        with self.assertRaises(InputError):
            validate_input("é" * 2561)
        with self.assertRaises(InputError):
            validate_input(" ")

    def test_repeated_entities_keep_all_occurrences(self):
        text = "Mail a@example.org; repeat a@example.org."
        raw = json.dumps({"entities": [{"label": "EMAIL", "text": "a@example.org"}]})
        result = present(text, {"raw": raw})
        self.assertEqual(len(result.entities), 2)
        self.assertNotIn("a@example.org", result.redacted_text)
        self.assertEqual("".join(x[0] for x in result.segments), text)

    def test_invalid_and_truncated_outputs_never_provide_redaction(self):
        for prediction in ({"raw": "not json"}, {"raw": '{"entities":[]}', "generation_truncated": True}):
            result = present("My name is Taylor Reed.", prediction)
            self.assertEqual(result.status, "needs_review")
            self.assertEqual(result.redacted_text, "")
            self.assertEqual(result.entities, [])

    def test_valid_empty_output_is_not_an_all_clear_result(self):
        result = present("Canadian SIN 900000001", {"raw": '{"entities":[]}'})
        self.assertEqual(result.status, "no_entities_detected")
        self.assertEqual(result.redacted_text, "")
        self.assertIn("does not establish", result.notice)

    def test_overlapping_labels_and_markup_remain_literal_text(self):
        text = "<script>alert(1)</script> Alex"
        spans = [{"label": "PERSON", "start": 26, "end": 30}, {"label": "ADDRESS", "start": 27, "end": 30}]
        segments = highlighted_segments(text, spans)
        self.assertEqual("".join(x[0] for x in segments), text)
        self.assertTrue(any(label == "ADDRESS / PERSON" for _, label in segments))


if __name__ == "__main__":
    unittest.main()
