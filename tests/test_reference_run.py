import json
from pathlib import Path
import unittest

from reference_run import prepare_reference_manifest
from test_pii_core import test_directory

REFERENCE = json.loads((Path(__file__).resolve().parents[1] / "configs/v2_experiment.json").read_text(encoding="utf-8"))


class ReferenceManifestTests(unittest.TestCase):
    def test_pins_revisions_and_preserves_existing_manifest(self):
        with test_directory() as directory:
            config = {"output_root": str(directory), "run_name": "reference"}
            root = prepare_reference_manifest(config, REFERENCE)
            path = root / "manifest.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["model_revision"], REFERENCE["model_revision"])
            self.assertEqual(manifest["dataset_revision"], REFERENCE["dataset_revision"])
            manifest["human_note"] = "retain this"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            prepare_reference_manifest(config, REFERENCE)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["human_note"], "retain this")

    def test_evaluation_only_cannot_start_a_new_run(self):
        with test_directory() as directory:
            config = {"output_root": str(directory), "run_name": "not_trained"}
            with self.assertRaises(RuntimeError):
                prepare_reference_manifest(config, REFERENCE, evaluation_only=True)
            self.assertFalse((directory / "not_trained").exists())

    def test_changed_reference_hash_is_rejected_before_writing(self):
        with test_directory() as directory:
            config = {"output_root": str(directory), "run_name": "changed"}
            with self.assertRaises(RuntimeError):
                prepare_reference_manifest(config, {**REFERENCE, "scientific_code_hash": "0" * 64})
            self.assertFalse((directory / "changed").exists())

    def test_existing_other_upstream_commit_is_not_silently_reused(self):
        with test_directory() as directory:
            config = {"output_root": str(directory), "run_name": "reference"}
            root = prepare_reference_manifest(config, REFERENCE)
            path = root / "manifest.json"
            value = json.loads(path.read_text(encoding="utf-8"))
            value["model_revision"] = "different"
            path.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                prepare_reference_manifest(config, REFERENCE)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["model_revision"], "different")


if __name__ == "__main__":
    unittest.main()
