"""Offline checks: no GPU, network access, training or inference is performed."""
import ast
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    reference = json.loads((ROOT / "configs/v2_experiment.json").read_text(encoding="utf-8"))
    scientific_code = (ROOT / "src/pii_runtime.py").read_text(encoding="utf-8") + (ROOT / "src/pii_core.py").read_text(encoding="utf-8")
    assert hashlib.sha256(scientific_code.encode()).hexdigest() == reference["scientific_code_hash"]
    for directory in ("src", "scripts", "tests"):
        for path in (ROOT / directory).rglob("*.py"):
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
    subprocess.check_call([sys.executable, str(ROOT / "scripts/build_notebook.py"), "--check"])
    subprocess.check_call([sys.executable, str(ROOT / "scripts/build_ettin_notebook.py"), "--check"])
    subprocess.check_call([sys.executable, str(ROOT / "scripts/build_ettin_v2_notebook.py"), "--check"])
    subprocess.check_call([sys.executable, str(ROOT / "scripts/build_ettin_precision_notebook.py"), "--check"])
    subprocess.check_call([sys.executable, str(ROOT / "scripts/build_ettin_export_notebook.py"), "--check"])
    notebook = json.loads((ROOT / "notebooks/01_train_and_evaluate.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4 and len({c["id"] for c in notebook["cells"]}) == len(notebook["cells"])
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and cell["outputs"] == []
            source = "".join(cell["source"])
            assert "%%writefile" not in source
            ast.parse(source)
    configuration = next("".join(c["source"]) for c in notebook["cells"] if "configuration" in c["metadata"].get("tags", []))
    for mode in ("smoke", "full"):
        namespace = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(configuration.replace('MODE = "smoke"', f'MODE = "{mode}"'), namespace)
        config = namespace["CONFIG"]
        assert config["mode"] == mode and config["max_new_tokens"] == 512
        assert namespace["EVALUATION_ONLY"] is False and namespace["SAVE_TO_DRIVE"] is True
        if mode == "full":
            for key, value in reference["configuration"].items():
                if key != "run_name":
                    assert config[key] == value, (key, config[key], value)
        else:
            assert config["max_steps"] == 30
    reports = json.loads((ROOT / "reports/v2/cpu_tuned_report.json").read_text(encoding="utf-8"))
    assert {k: v["messages"] for k, v in reports.items()} == {"hf_test": 200, "canadian_synthetic_test": 160, "authored_challenge": 20}
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for report in reports.values():
        e = report["entity_micro"]
        assert abs(e["f1"] - 2 * e["tp"] / (2 * e["tp"] + e["fp"] + e["fn"])) < 1e-12
        assert f"{100 * e['f1']:.1f}%" in readme
    with (ROOT / "reports/v2/per_entity.csv").open(encoding="utf-8", newline="") as f:
        assert len(list(csv.DictReader(f))) == 45
    parity = json.loads((ROOT / "reports/v2/scorer_parity_check.json").read_text(encoding="utf-8"))
    assert all(v["exact_report_match"] for v in parity.values() if isinstance(v, dict))
    forbidden_suffixes = {".gguf", ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".zip"}
    secrets = re.compile(r"(?:ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{30,})")
    machine_path = re.compile(r"C:[\\/]Users[\\/]", re.IGNORECASE)
    for path in ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts or "__pycache__" in path.parts:
            continue
        assert path.suffix.lower() not in forbidden_suffixes, path
        assert not path.name.endswith(("_predictions.jsonl", "_scored.jsonl", "_errors.jsonl")), path
        assert path.name not in {"prepared_data.json", "secrets.toml", ".env"}, path
        text = path.read_text(encoding="utf-8")
        assert not secrets.search(text), f"Credential-shaped value in {path.relative_to(ROOT)}"
        assert not machine_path.search(text), f"Machine-specific path in {path.relative_to(ROOT)}"
        if path.suffix == ".md":
            for target in re.findall(r"\]\(([^)]+)\)", text):
                if re.match(r"(?:https?://|mailto:|#)", target):
                    continue
                local = target.split("#", 1)[0]
                assert (path.parent / local).exists(), (path.relative_to(ROOT), target)
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    fixture_output = io.StringIO()
    with contextlib.redirect_stdout(fixture_output):
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        print(fixture_output.getvalue())
        raise SystemExit(1)
    print(f"PASS: {result.testsRun} offline tests; clean notebook/configuration, preserved v2 source hash, report consistency, local links and publication checks.")
    print("GPU training and model inference were not executed by these checks.")


if __name__ == "__main__":
    main()
