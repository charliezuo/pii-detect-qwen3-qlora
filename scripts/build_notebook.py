"""Build the thin, output-free Colab reference notebook deterministically."""
import argparse
import hashlib
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]


def build():
    cells = []

    def add(kind, content, tags=()):
        source = textwrap.dedent(content).strip() + "\n"
        cell = {"cell_type": kind, "id": hashlib.sha256((str(len(cells)) + source).encode()).hexdigest()[:12],
                "metadata": {"tags": list(tags)} if tags else {}, "source": source.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    md = lambda content: add("markdown", content)
    code = lambda content, tags=(): add("code", content, tags)
    md('''
        # English PII extraction with Qwen3-1.7B and QLoRA

        A readable reference workflow for **PERSON, EMAIL, ADDRESS, Canadian SIN, DRIVER_LICENSE**.
        Implementation lives in `src/`; this notebook shows configuration, data audits, training,
        evaluation and interpretation without embedding thousands of lines of source code.

        **Recorded v2:** T4 training completed for two epochs / 370 optimizer steps. A later CPU
        evaluation verified 380 frozen test/challenge messages: HF F1 **68.4%**, generated Canadian
        F1 **89.6%**, challenge F1 **90.9%**. CPU Q8 and Colab NF4 are different inference backends.
        Address misses and instructions embedded in message data remain significant failures.

        [Training guide](https://github.com/charliezuo/pii-detect-qwen3-qlora/blob/main/docs/training.md)
        · [Evaluation](https://github.com/charliezuo/pii-detect-qwen3-qlora/blob/main/docs/evaluation.md)
        · [Model card](https://github.com/charliezuo/pii-detect-qwen3-qlora/blob/main/docs/model_card.md)

        This cleaned notebook has no captured outputs. Opening it does not retrain or publish a model.
    ''')
    md('''
        ## 1. Choose a new experiment or an existing completed run

        Start in a fresh **Colab GPU runtime**. The default is a new smoke run (30 optimizer steps).
        Full mode uses 1,480 training messages and two epochs. Test/challenge generation for the
        original and adapted models also consumes GPU time.

        To evaluate the original completed Drive run, choose `MODE="full"`,
        `RUN_NAME="qwen3_pii_v2"`, `EVALUATION_ONLY=True`, and the original output root.
        A new name is required for changes to scientific code, policy or configuration.
    ''')
    code('''
        # @title Experiment configuration
        MODE = "smoke"  # @param ["smoke", "full"]
        RUN_NAME = ""  # @param {type:"string"}
        SAVE_TO_DRIVE = True  # @param {type:"boolean"}
        EVALUATION_ONLY = False  # @param {type:"boolean"}
        GENERATE_DEV_PREDICTIONS = True  # @param {type:"boolean"}
        REPOSITORY_URL = "https://github.com/charliezuo/pii-detect-qwen3-qlora.git"
        REPOSITORY_REF = "main"  # branch or tag used for a fresh Colab checkout
        SEED = 42

        PRESETS = {
            "smoke": dict(hf_train=256, hf_dev=48, hf_test=48,
                          synthetic_train=120, synthetic_dev=36, synthetic_test=48,
                          epochs=1, max_steps=30),
            "full": dict(hf_train=1000, hf_dev=150, hf_test=200,
                         synthetic_train=480, synthetic_dev=90, synthetic_test=160,
                         epochs=2, max_steps=-1),
        }
        assert MODE in PRESETS
        CONFIG = dict(model_id="Qwen/Qwen3-1.7B", dataset_id="ai4privacy/pii-masking-300k",
            seed=SEED, run_name=RUN_NAME.strip() or f"qwen3_pii_{MODE}_reference", mode=MODE,
            max_length=1024, max_new_tokens=512, **PRESETS[MODE])
        assert CONFIG["run_name"].replace("_", "").replace("-", "").isalnum()
        print(CONFIG)
    ''', tags=["configuration"])
    md('''
        ## 2. Locate the source checkout and run offline checks

        Colab opened from GitHub does not automatically clone the source tree. This cell uses an
        existing checkout when present, or clones the selected branch/tag into temporary Colab
        storage. It never pulls over an existing checkout. Its printed commit identifies the source
        used. Locally, open the notebook from this repository.
    ''')
    code('''
        from pathlib import Path
        import json
        import os
        import subprocess
        import sys

        try:
            import google.colab
            IN_COLAB = True
        except ImportError:
            IN_COLAB = False
        candidates = [Path.cwd(), Path.cwd().parent, Path("/content/pii-detect-qwen3-qlora")]
        PROJECT_ROOT = next((p for p in candidates if (p / "src/pii_runtime.py").is_file()), None)
        if PROJECT_ROOT is None:
            if not IN_COLAB:
                raise RuntimeError("Open this notebook from a local repository checkout, or use Colab.")
            PROJECT_ROOT = Path("/content/pii-detect-qwen3-qlora")
            subprocess.check_call(["git", "clone", "--depth", "1", "--branch", REPOSITORY_REF,
                                   "--", REPOSITORY_URL, str(PROJECT_ROOT)])
        PROJECT_ROOT = PROJECT_ROOT.resolve()
        sys.path.insert(0, str(PROJECT_ROOT / "src"))
        REFERENCE = json.loads((PROJECT_ROOT / "configs/v2_experiment.json").read_text())
        try:
            source_commit = subprocess.check_output(["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
                                                   stderr=subprocess.DEVNULL).decode().strip()
        except subprocess.CalledProcessError:
            source_commit = "uncommitted checkout"
        print("Project:", PROJECT_ROOT)
        print("Source commit:", source_commit)
        test_env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "src")}
        subprocess.check_call([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                              cwd=PROJECT_ROOT, env=test_env)
    ''')
    md('''
        ## 3. Install the recorded Hugging Face stack

        In a fresh Colab kernel, retain its CUDA-enabled PyTorch. The installer removes optional
        vision/audio packages in the temporary Colab environment to avoid incompatible text-model
        imports, then installs the pinned training requirements. If model libraries were already
        imported, restart the kernel and rerun the setup cells.

        A local GPU environment should install CUDA PyTorch and `requirements-train.txt` separately;
        this cell does not uninstall packages locally. The offline checks do not need these packages.
    ''')
    code('''
        if IN_COLAB:
            subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "-y",
                                   "torchvision", "torchaudio", "librosa"])
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "-r",
                                   str(PROJECT_ROOT / "requirements-train.txt")])
        else:
            print("Local environment: install CUDA PyTorch and requirements-train.txt manually.")
    ''')
    md('''
        ## 4. Select persistent storage and initialize pinned revisions

        Drive access is requested by Colab when enabled. Keep frozen data, raw predictions/errors,
        checkpoints and adapter weights private. The [dataset terms](https://huggingface.co/datasets/ai4privacy/pii-masking-300k/blob/main/LICENSE.md)
        require resolving redistribution and derivative-product rights before public model serving.

        The helper pins new runs to the recorded model/dataset commits and never overwrites an
        existing manifest. The original runtime validates configuration and scientific-code hashes.
        Evaluation-only mode fails early if the completed private run is unavailable.
    ''')
    code('''
        if SAVE_TO_DRIVE:
            if not IN_COLAB:
                raise RuntimeError("For local use, set SAVE_TO_DRIVE=False and select your private run directory.")
            from google.colab import drive
            drive.mount("/content/drive")
            CONFIG["output_root"] = "/content/drive/MyDrive/pii_qwen3_runs"
        else:
            CONFIG["output_root"] = str(PROJECT_ROOT / "runs")

        import pii_core as core
        import pii_runtime as runtime
        from reference_run import prepare_reference_manifest
        from transformers import AutoTokenizer

        prepare_reference_manifest(CONFIG, REFERENCE, evaluation_only=EVALUATION_ONLY)
        ROOT, MANIFEST = runtime.setup_run(CONFIG)
        tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_id"], revision=MANIFEST["model_revision"])
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        print("Model revision:", MANIFEST["model_revision"])
        print("Dataset revision:", MANIFEST["dataset_revision"])
    ''')
    md('''
        ## 5. Prepare and audit the frozen data

        English HF rows are normalized with exact offset/value checks, template-group splits and
        lexical near-template filtering. Names and adjacent postal components follow the documented
        span-merging rule. Country-only mentions and generic US/UK social numbers are excluded from
        the corresponding target labels; generic `SOCIALNUMBER` is never relabeled as Canadian SIN.

        Generated Canadian fixtures supply SIN supervision. Split templates and complete identifiers
        are disjoint, but the small template pool limits evidence. Long examples are excluded and
        counted, never truncated. Inspect the audit and gold-target round-trip diagnostic before training.
    ''')
    code('''
        DATA = runtime.prepare_data(CONFIG, MANIFEST, ROOT, tokenizer)
        for split, rows in DATA.items():
            print(split, core.coverage(rows))
        print(json.dumps(json.loads((ROOT / "data_audit.json").read_text()), indent=2))
    ''')
    md('''
        ## 6. Establish comparators on the frozen suites

        The conservative regex comparator detects email and some context-labeled IDs; it has no
        person/address recognizer. The original Qwen comparator uses the same prepared NF4 backbone,
        prompt, greedy decoding and strict parser as the adapted model in this GPU workflow.

        Outputs are saved after every generation and reused only when runtime/model/policy/text
        fingerprints match. Baseline/test outputs characterize this experiment; use development
        examples for further tuning and a new holdout for the next experimental cycle.
    ''')
    code('''
        model = runtime.load_model(CONFIG, MANIFEST)
        SUITES = runtime.frozen_suites(DATA)
        regex_reports, regex_scored = runtime.evaluate_model(
            None, None, SUITES, CONFIG, MANIFEST, ROOT, "regex")
        baseline_reports, baseline_scored = runtime.evaluate_model(
            model, tokenizer, SUITES, CONFIG, MANIFEST, ROOT, "baseline")
    ''')
    md('''
        ## 7. Train, resume, or reload the completed adapter

        The frozen backbone is 4-bit NF4. Rank-8 / alpha-16 LoRA targets all linear layers, with
        effective batch size 8 and learning rate 1e-4. Only JSON target and EOS tokens contribute to
        loss; prompt/padding tokens are ignored. T4 uses FP16; native BF16 support is checked separately
        from emulation. Checkpoints retain full trainer state every 25 steps.

        A completion marker reloads the saved adapter without repeating training. Otherwise the
        runtime resumes the latest checkpoint. Evaluation-only mode was already checked in step 4.
    ''')
    code('''
        model = runtime.train_adapter(model, tokenizer, DATA, CONFIG, ROOT)
        ADAPTER_HASH = runtime.adapter_digest(ROOT)
        print("Adapter SHA-256:", ADAPTER_HASH)
        print(json.dumps(json.loads((ROOT / "training_complete.json").read_text()), indent=2))
    ''')
    md('''
        ## 8. Generate development predictions when needed

        Teacher-forced evaluation loss and free-generation extraction accuracy are different. This
        optional cell measures the latter on development messages. Disable it for a test-only replay
        of a completed adapter; that does not turn a saved partial development report into a full one.
    ''')
    code('''
        if GENERATE_DEV_PREDICTIONS:
            dev_reports, dev_scored = runtime.evaluate_model(
                model, tokenizer, {"dev": DATA["dev"]}, CONFIG, MANIFEST, ROOT, "tuned_dev", ADAPTER_HASH)
            print(json.dumps(dev_reports["dev"], indent=2))
        else:
            print("Development generation skipped by configuration.")
    ''')
    md('''
        ## 9. Evaluate behavior and export held-out results

        Strict headline scoring retains every invalid output as a failure. Label/boundary precision,
        recall and F1 are reported with support. Redaction measures any uncovered entity/character,
        unnecessary masking and clean-message false alarms. JSON validity, review rates and output
        exhaustion are separate. No output cleanup, deduplication or fuzzy copying is applied.

        All exact substring occurrences are masked; this can over-redact. Invalid output returns a
        review state, not sanitized text. A valid empty output may still miss PII, as the v2 trailing-
        instruction cases demonstrate. Report HF, generated Canadian and authored challenge separately.

        GPU timing excludes loading/tokenization and follows warm-up. Paired bootstrap intervals
        resample template groups. Small generated template pools limit generalization claims.
    ''')
    code('''
        tuned_reports, tuned_scored = runtime.evaluate_model(
            model, tokenizer, SUITES, CONFIG, MANIFEST, ROOT, "tuned", ADAPTER_HASH)
        comparisons = runtime.compare_reports(baseline_scored, tuned_scored, ROOT)
        table_rows, learning_status = runtime.export_results(
            ROOT, {"regex": regex_reports, "baseline": baseline_reports, "tuned": tuned_reports}, comparisons)
        error_count = runtime.export_errors(DATA, tuned_scored, ROOT)
        for suite, report in tuned_reports.items():
            if suite != "runtime":
                print(suite, json.dumps({"messages": report["messages"], **report["entity_micro"],
                    "valid_schema_rate": report["valid_schema_rate"],
                    "entity_redaction_miss_rate": report["entity_miss_rate_after_redaction"]}))
        print("Learning checks:", json.dumps(learning_status, indent=2))
        print("Private error cases saved:", error_count)
    ''')
    md('''
        ## 10. Inspect failures and demonstrate the parser

        Private error logs preserve source messages and spans for review. Do not commit them.
        Inspect address coverage, exact copying, split names, number-type confusion and instructions
        inside messages separately. High token-loss or JSON-format scores cannot substitute for recall.

        The demonstration below uses an authored generated case and its saved prediction; it does not
        print raw HF records or perform additional generation.
    ''')
    code('''
        for suite, scored in tuned_scored.items():
            print(suite, {
                "messages_with_entity_misses": sum(s["fn"] > 0 for s in scored),
                "invalid_outputs": sum(not s["schema_valid"] for s in scored),
                "messages_with_potential_leaks": sum(s["message_has_leak"] for s in scored),
            })
        demo = DATA["challenge"][8]
        saved = [json.loads(line) for line in (ROOT / "tuned_authored_challenge_predictions.jsonl").read_text().splitlines()]
        prediction = next(p for p in saved if p["id"] == demo["id"])
        parsed = core.parse_prediction(prediction["raw"], demo["text"])
        print("Authored generated example:", demo["text"])
        print("Raw model output:", prediction["raw"])
        print("Application result:", core.redact(demo["text"], parsed))
    ''')
    md('''
        ## 11. Download aggregate summaries

        This explicit allowlist excludes raw records, prepared data, row-level predictions/errors and
        weights. The summary is for your run; review configuration/provenance before publishing it.
        The public repository uses a separate curated aggregate report set.
    ''')
    code('''
        import zipfile
        summary_names = [
            "manifest.json", "data_audit.json", "training_complete.json", "training_history.json",
            "regex_report.json", "baseline_report.json", "tuned_dev_report.json", "tuned_report.json",
            "paired_comparison.json", "learning_targets.json", "comparison.csv", "per_entity.csv", "RESULTS.txt",
        ]
        archive = PROJECT_ROOT / f"{CONFIG['run_name']}_summary.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
            for name in summary_names:
                if (ROOT / name).is_file():
                    bundle.write(ROOT / name, arcname=name)
        print("Private run:", ROOT)
        print("Summary:", archive)
        if IN_COLAB:
            from google.colab import files
            files.download(str(archive))
    ''')
    md('''
        ## Read the recorded results before the next iteration

        v2's published scores come from the recorded run and later CPU deployment evaluation, not
        an execution of this cleaned notebook. Cross-backend NF4/Q8 scores do not isolate fine-tuning.
        The 46-message saved Colab development prefix is incomplete. The CPU run verified all 380
        frozen test/challenge cases; supplementary normalization and one counterfactual remain separate.

        For another experiment, use dev cases to design address/name diversity, exact-copy reliability
        and resistance to embedded instructions, then validate on a new independent holdout. Canadian
        SIN evidence remains generated-template evidence. A Streamlit deployment is a separate step
        requiring serving feasibility checks and resolution of dataset/adapter distribution rights.
    ''')
    return {"nbformat": 4, "nbformat_minor": 5, "cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "accelerator": "GPU",
        "colab": {"name": "01_train_and_evaluate.ipynb", "gpuType": "T4", "provenance": []}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = json.dumps(build(), ensure_ascii=False, indent=1) + "\n"
    path = ROOT / "notebooks/01_train_and_evaluate.ipynb"
    if args.check:
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            raise SystemExit("Notebook differs from its builder; run python scripts/build_notebook.py")
        print("Notebook matches its deterministic builder.")
    else:
        path.write_text(content, encoding="utf-8", newline="\n")
        print("Built", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
