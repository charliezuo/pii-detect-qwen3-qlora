"""Initialize new reference runs with recorded upstream commits.

This helper preserves the original scientific modules and never overwrites a
run manifest. GPU/environment checks remain in pii_runtime.setup_run().
"""
from pathlib import Path
import json
import time

from pii_core import POLICY_VERSION, SYSTEM_PROMPT, digest


def prepare_reference_manifest(config, reference, *, evaluation_only=False):
    root = Path(config["output_root"]) / config["run_name"]
    if evaluation_only:
        required = [root / "training_complete.json", root / "adapter/adapter_config.json",
                    root / "adapter/adapter_model.safetensors", root / "prepared_data.json"]
        if not all(p.is_file() for p in required):
            raise RuntimeError("Evaluation-only requires the completed adapter, tokenizer/run files and frozen data. Check the run name and output root; no training was started.")
    source = Path(__file__).resolve().parent
    code_hash = digest((source / "pii_runtime.py").read_text(encoding="utf-8") +
                       (source / "pii_core.py").read_text(encoding="utf-8"))
    if code_hash != reference["scientific_code_hash"] or digest(SYSTEM_PROMPT) != reference["policy_hash"]:
        raise RuntimeError("Scientific code/policy differs from the recorded reference. Use a separately documented experiment instead of relabeling it v2.")
    path = root / "manifest.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        for key in ("model_revision", "dataset_revision"):
            if existing[key] != reference[key]:
                raise RuntimeError("Existing upstream revisions differ from this reference; the existing run was not changed.")
        return root
    if evaluation_only:
        raise RuntimeError("Evaluation-only requires the original manifest; no new manifest was written.")
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"config": config, "model_revision": reference["model_revision"],
                "dataset_revision": reference["dataset_revision"], "policy_version": POLICY_VERSION,
                "policy_hash": digest(SYSTEM_PROMPT), "code_hash": code_hash,
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return root
