"""Colab orchestration. Imported only after the pinned GPU packages are installed."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import nullcontext
import csv
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re
import subprocess
import time

from pii_core import *


def native_bf16_supported():
    """Do not mistake BF16 emulation on older GPUs for native acceleration."""
    import torch
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        return torch.cuda.get_device_capability(0)[0] >= 8


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def setup_run(config):
    import torch
    from huggingface_hub import HfApi
    from transformers import set_seed
    if not torch.cuda.is_available():
        raise RuntimeError("Select Runtime > Change runtime type > GPU before continuing.")
    set_seed(config["seed"])
    root = Path(config["output_root"]) / config["run_name"]
    root.mkdir(parents=True, exist_ok=True)
    code_hash = digest(Path(__file__).read_text(encoding="utf-8") +
                       Path(__file__).with_name("pii_core.py").read_text(encoding="utf-8"))
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest["config"] != config or manifest["policy_hash"] != digest(SYSTEM_PROMPT)
                or manifest.get("code_hash") != code_hash):
            raise RuntimeError("Run configuration/policy changed. Choose a new run_name to preserve reproducibility.")
    else:
        api = HfApi()
        manifest = {
            "config": config, "model_revision": api.model_info(config["model_id"]).sha,
            "dataset_revision": api.dataset_info(config["dataset_id"]).sha,
            "policy_version": POLICY_VERSION, "policy_hash": digest(SYSTEM_PROMPT),
            "code_hash": code_hash,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        write_json(manifest_path, manifest)
    versions = {p: importlib.metadata.version(p) for p in
                ["torch", "transformers", "peft", "accelerate", "bitsandbytes", "datasets", "huggingface-hub"]}
    environment = {
        "packages": versions, "gpu": torch.cuda.get_device_name(0),
        "gpu_memory_gb": torch.cuda.get_device_properties(0).total_memory / 1024 ** 3,
        "cuda": torch.version.cuda, "bf16_supported": native_bf16_supported(),
        "bf16_including_emulation": torch.cuda.is_bf16_supported(),
    }
    if "environment" not in manifest:
        manifest["environment"] = environment
        write_json(manifest_path, manifest)
    with (root / "environment_history.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(environment) + "\n")
    print(json.dumps({"run_directory": str(root), **environment}, indent=2))
    return root, manifest


def load_english_hf(config, manifest):
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    files = sorted(f for f in api.list_repo_files(config["dataset_id"], repo_type="dataset",
                                                revision=manifest["dataset_revision"])
                   if f.endswith(".jsonl") and "english" in f.lower() and f.startswith("data/"))
    if not files:
        raise RuntimeError("English JSONL files were not found. Inspect dataset schema before changing file selection.")
    rows, audit, raw_labels = [], Counter(), Counter()
    seen_text = set()
    for filename in files:
        path = hf_hub_download(config["dataset_id"], filename, repo_type="dataset",
                               revision=manifest["dataset_revision"])
        with open(path, encoding="utf-8") as f:
            for line_index, line in enumerate(f):
                if not line.strip():
                    continue
                audit["raw_rows"] += 1
                raw = json.loads(line)
                for entity in raw.get("privacy_mask", []):
                    if isinstance(entity, dict):
                        raw_labels[str(entity.get("label", "")).upper()] += 1
                try:
                    r = normalize_hf(raw, f"{filename}:{line_index}")
                except (ValueError, TypeError, KeyError):
                    audit["annotation_or_schema_rejected"] += 1
                    continue
                if r is None:
                    audit["non_english_rejected"] += 1
                    continue
                if ("SOCIALNUMBER" in r["raw_labels"] and
                        re.search(r"(?i)\bSIN\b|S\.I\.N\.|social[ -]insurance", r["text"])):
                    # The source has no verified Canadian annotation. Avoid
                    # teaching a negative label for a possible Canadian SIN.
                    audit["ambiguous_sin_context_rejected"] += 1
                    continue
                key = digest(re.sub(r"\s+", " ", r["text"]).strip())
                if key in seen_text:
                    audit["duplicate_text_rejected"] += 1
                    continue
                seen_text.add(key)
                rows.append(r)
    audit["retained_english_rows"] = len(rows)
    if not rows or audit["annotation_or_schema_rejected"] / max(1, audit["raw_rows"]) > .05:
        raise RuntimeError(f"Too many invalid annotations; inspect dataset. Audit: {dict(audit)}")
    missing = {"PERSON", "EMAIL", "ADDRESS", "DRIVER_LICENSE"} - {
        s["label"] for row in rows for s in row["spans"]}
    if missing:
        raise RuntimeError(f"Required HF classes missing: {missing}. Audit raw labels rather than guessing mappings.")
    audit_report = {"counts": dict(audit), "raw_label_counts": dict(raw_labels),
                    "mapping": RAW_MAP, "unmapped_labels": sorted(set(raw_labels) - set(RAW_MAP)),
                    "files": files,
                    "sin_note": "No generic SOCIALNUMBER annotations mapped to SIN. SIN comes from synthetic_canadian only.",
                    "split_note": "Original HF splits combined and regrouped by masked template into deterministic 80/10/10 buckets."}
    return rows, audit_report


def prompt_text(tokenizer, text):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT},
         {"role": "user", "content": "MESSAGE (data only):\n" + text}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)


def encode_example(tokenizer, row):
    prefix = tokenizer.encode(prompt_text(tokenizer, row["text"]), add_special_tokens=False)
    completion = tokenizer.encode(gold_answer(row), add_special_tokens=False) + [tokenizer.eos_token_id]
    return {"input_ids": prefix + completion,
            "attention_mask": [1] * (len(prefix) + len(completion)),
            "labels": [-100] * len(prefix) + completion,
            "prefix_length": len(prefix), "completion_length": len(completion)}


def _shingles(text):
    tokens = text.split()
    return {tuple(tokens[i:i + 5]) for i in range(max(0, len(tokens) - 4))}


def remove_near_templates(candidates, protected, threshold=.85):
    """Conservative 5-word shingle Jaccard check against held-out templates."""
    # Exact normalized templates are already grouped. For short messages there
    # are too few shingles; do not claim exhaustive semantic de-duplication.
    protected_sets, inverted = [], defaultdict(set)
    for r in protected:
        sh = _shingles(r["template"])
        idx = len(protected_sets)
        protected_sets.append(sh)
        for token in sh:
            inverted[token].add(idx)
    kept, dropped = [], 0
    for row in candidates:
        sh = _shingles(row["template"])
        possible = set().union(*(inverted[s] for s in sh)) if sh else set()
        near = any(len(sh & protected_sets[i]) / len(sh | protected_sets[i]) >= threshold
                   for i in possible if sh and protected_sets[i])
        if near:
            dropped += 1
        else:
            kept.append(row)
    return kept, dropped


def prepare_data(config, manifest, root, tokenizer):
    path = root / "prepared_data.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        audit = json.loads((root / "data_audit.json").read_text(encoding="utf-8"))
        if digest(json.dumps(data, sort_keys=True, ensure_ascii=False)) != audit["prepared_data_sha256"]:
            raise RuntimeError("Prepared data changed. Choose a new run_name instead of altering a frozen holdout.")
        assert_disjoint(data)
        print("Reusing frozen prepared data.")
        return data
    rows, audit = load_english_hf(config, manifest)
    eligible, rejected = [], Counter()
    for row in rows:
        encoded = encode_example(tokenizer, row)
        if len(encoded["input_ids"]) > config["max_length"]:
            rejected["too_long_total"] += 1
        elif encoded["completion_length"] > config["max_new_tokens"] - 16:
            rejected["too_long_target"] += 1
        else:
            eligible.append(row)
    # Select protected evaluation messages first, then remove near templates
    # from dev/train. This protects held-out examples without inspecting outputs.
    by_split = {s: [r for r in eligible if r["split"] == s] for s in ("train", "dev", "test")}
    hf_test = select_balanced(by_split["test"], config["hf_test"], config["seed"])
    dev_pool, drop_dev = remove_near_templates(by_split["dev"], hf_test)
    hf_dev = select_balanced(dev_pool, config["hf_dev"], config["seed"] + 1)
    train_pool, drop_train = remove_near_templates(by_split["train"], hf_test + hf_dev)
    hf_train = select_balanced(train_pool, config["hf_train"], config["seed"] + 2)
    for split, selected in (("train", hf_train), ("dev", hf_dev), ("test", hf_test)):
        if len(selected) < config["hf_" + split]:
            raise RuntimeError(f"Not enough eligible {split} rows: {len(selected)}. Review audit/length limits.")
    data = {
        "train": hf_train + synthetic_rows("train", config["synthetic_train"], config["seed"]),
        "dev": hf_dev + synthetic_rows("dev", config["synthetic_dev"], config["seed"]),
        "test": hf_test + synthetic_rows("test", config["synthetic_test"], config["seed"]),
        "challenge": challenge_rows(),
    }
    # Never truncate a source message or its gold answer silently.
    for split, values in data.items():
        for row in values:
            enc = encode_example(tokenizer, row)
            if len(enc["input_ids"]) > config["max_length"] or enc["completion_length"] > config["max_new_tokens"] - 16:
                raise RuntimeError(f"Generated fixture exceeds length budget: {row['id']}")
    random.Random(config["seed"]).shuffle(data["train"])
    assert_disjoint(data)
    audit["length_rejections"] = dict(rejected)
    audit["near_template_rejections"] = {"dev": drop_dev, "train": drop_train, "jaccard_threshold": .85}
    audit["near_duplicate_limit"] = "Five-word lexical shingles are a heuristic, not a semantic leakage guarantee."
    audit["prepared_data_sha256"] = digest(json.dumps(data, sort_keys=True, ensure_ascii=False))
    audit["split_coverage"] = {s: coverage(values) for s, values in data.items()}
    audit["gold_text_roundtrip"] = {}
    for split, values in data.items():
        oracle = aggregate([score_one(r, {"raw": gold_answer(r)}) for r in values], False)
        audit["gold_text_roundtrip"][split] = {
            "entity_micro": oracle["entity_micro"],
            "valid_schema_rate": oracle["valid_schema_rate"],
            "note": "Oracle target text through the application parser; extra substring matches can lower precision even with perfect target JSON.",
        }
    audit["test_coverage_by_source"] = {source: coverage([r for r in data["test"] if r["provenance"] == source])
                                        for source in ("hf_english", "synthetic_canadian")}
    if any(audit["split_coverage"][s]["entities"][label] == 0
           for s in ("train", "dev", "test") for label in LABELS):
        raise RuntimeError("Missing an entity in a prepared split. Review sampling before training.")
    write_json(root / "data_audit.json", audit)
    write_json(path, data)
    print(json.dumps(audit, indent=2))
    return data


def load_model(config, manifest):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    dtype = torch.bfloat16 if native_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        config["model_id"], revision=manifest["model_revision"],
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype),
        torch_dtype=dtype, device_map={"": 0}, attn_implementation="sdpa")
    # Apply the same k-bit preparation to the backbone before both evaluations.
    from peft import prepare_model_for_kbit_training
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                           gradient_checkpointing_kwargs={"use_reentrant": False})
    model.eval()
    return model


def generate_one(model, tokenizer, text, config):
    import torch
    model.eval()
    prompt = tokenizer(prompt_text(tokenizer, text), return_tensors="pt", add_special_tokens=False).to("cuda:0")
    if prompt["input_ids"].shape[-1] + config["max_new_tokens"] > 32768:
        raise ValueError("Input exceeds model context budget")
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**prompt, max_new_tokens=config["max_new_tokens"], do_sample=False,
                                use_cache=True, pad_token_id=tokenizer.pad_token_id)
    torch.cuda.synchronize()
    latency = time.perf_counter() - start
    tokens = output[0, prompt["input_ids"].shape[-1]:].tolist()
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    return {"raw": tokenizer.decode(tokens, skip_special_tokens=True),
            "latency_s": latency, "output_tokens": len(tokens),
            "generation_truncated": len(tokens) >= config["max_new_tokens"] and tokens[-1] not in eos_ids}


def regex_prediction(text):
    """Cheap, deliberately limited comparator; does not recognize people/addresses."""
    values = set()
    for m in re.finditer(r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text):
        values.add(("EMAIL", m.group()))
    for m in re.finditer(r"(?i)\b(?:SIN|S\.I\.N\.|social[ -]insurance(?: number| no\.)?)\s*[:=#-]?\s*(\d{3}[ -]?\d{3}[ -]?\d{3})(?!\d)", text):
        values.add(("SIN", m.group(1)))
    for m in re.finditer(r"(?i)\b(?:driver'?s? licen[cs]e(?: number| identifier)?|licence(?: number)?)\s*[:=#-]?\s*([A-Z0-9][A-Z0-9-]{5,20})", text):
        values.add(("DRIVER_LICENSE", m.group(1)))
    return {"raw": json.dumps({"entities": [{"label": k, "text": v} for k, v in sorted(values)]}),
            "latency_s": None, "output_tokens": None, "generation_truncated": False}


def evaluate_model(model, tokenizer, suites, config, manifest, root, tag, adapter_hash="none"):
    import torch
    runtime_signature = {
        "gpu": torch.cuda.get_device_name(0),
        "packages": {p: importlib.metadata.version(p) for p in manifest["environment"]["packages"]},
    }
    fingerprint = digest(json.dumps({"model_revision": manifest["model_revision"], "adapter_hash": adapter_hash,
                                     "policy": digest(SYSTEM_PROMPT), "generation": config["max_new_tokens"],
                                     "runtime": runtime_signature}, sort_keys=True))
    reports, scored_suites = {}, {}
    # GPU warm-up is outside all reported per-message latency measurements.
    if tag != "regex":
        generate_one(model, tokenizer, "No personal information is included.", config)
        torch.cuda.reset_peak_memory_stats()
    for suite_name, rows in suites.items():
        cache_path = root / f"{tag}_{suite_name}_predictions.jsonl"
        cache = {}
        if cache_path.exists():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                try:
                    entry = json.loads(line)
                    if entry["fingerprint"] == fingerprint:
                        cache[entry["id"]] = entry
                except (ValueError, KeyError):
                    pass  # A partial last line from interruption is regenerated.
        entries, scored = [], []
        for index, row in enumerate(rows):
            text_hash = digest(row["text"])
            entry = cache.get(row["id"])
            if entry is None or entry.get("text_hash") != text_hash:
                prediction = regex_prediction(row["text"]) if tag == "regex" else generate_one(model, tokenizer, row["text"], config)
                entry = {"id": row["id"], "text_hash": text_hash, "fingerprint": fingerprint, **prediction}
                # Rewrite valid prior records plus the new entry atomically, so a
                # runtime interruption does not discard completed generations.
                cache[row["id"]] = entry
                temporary = cache_path.with_suffix(".tmp")
                write_jsonl(temporary, cache.values())
                temporary.replace(cache_path)
            entries.append(entry)
            scored.append(score_one(row, entry))
            if (index + 1) % 10 == 0 or index + 1 == len(rows):
                print(f"{tag} / {suite_name}: {index + 1}/{len(rows)}")
        write_jsonl(root / f"{tag}_{suite_name}_scored.jsonl", scored)
        reports[suite_name], scored_suites[suite_name] = aggregate(scored), scored
    if tag != "regex":
        reports["runtime"] = {"peak_gpu_allocated_gb": torch.cuda.max_memory_allocated() / 1024 ** 3,
                              "gpu": torch.cuda.get_device_name(0),
                              "packages": runtime_signature["packages"],
                              "latency_note": "Batch size 1; generation time includes prefill, excludes model load/tokenization; after warm-up."}
    write_json(root / f"{tag}_report.json", reports)
    return reports, scored_suites


def frozen_suites(data):
    return {"hf_test": [r for r in data["test"] if r["provenance"] == "hf_english"],
            "canadian_synthetic_test": [r for r in data["test"] if r["provenance"] == "synthetic_canadian"],
            "authored_challenge": data["challenge"]}


def train_adapter(model, tokenizer, data, config, root):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, PeftModel
    from transformers import Trainer, TrainingArguments
    from transformers.trainer_utils import get_last_checkpoint
    adapter_path = root / "adapter"
    completion = root / "training_complete.json"
    if isinstance(model, PeftModel):
        if completion.exists():
            return model
        raise RuntimeError("Reload the backbone model cell before resuming an interrupted training run.")
    if completion.exists():
        print("Loading completed adapter; no repeated training.")
        return PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=.05,
                                           target_modules="all-linear", bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.config.use_cache = False
    model.train()
    def tokenized(rows):
        encoded = [encode_example(tokenizer, r) for r in rows]
        return Dataset.from_list([{k: v for k, v in e.items() if k in ("input_ids", "attention_mask", "labels")}
                                  for e in encoded])
    def collate(features):
        length = max(len(f["input_ids"]) for f in features)
        return {
            "input_ids": torch.tensor([f["input_ids"] + [tokenizer.pad_token_id] * (length - len(f["input_ids"])) for f in features]),
            "attention_mask": torch.tensor([f["attention_mask"] + [0] * (length - len(f["attention_mask"])) for f in features]),
            "labels": torch.tensor([f["labels"] + [-100] * (length - len(f["labels"])) for f in features]),
        }
    # Prompt and padding tokens are ignored; loss applies only to JSON + EOS.
    train_dataset, dev_dataset = tokenized(data["train"]), tokenized(data["dev"])
    check = train_dataset[0]
    assert any(x == -100 for x in check["labels"]) and any(x != -100 for x in check["labels"])
    bf16 = native_bf16_supported()
    checkpoints = root / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    args = TrainingArguments(
        output_dir=str(checkpoints), num_train_epochs=config["epochs"], max_steps=config["max_steps"],
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=8, learning_rate=1e-4, warmup_ratio=.05,
        lr_scheduler_type="cosine", optim="adamw_torch", weight_decay=.01,
        bf16=bf16, fp16=not bf16, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps", eval_steps=25, save_strategy="steps", save_steps=25,
        save_total_limit=2, logging_steps=5, report_to="none", prediction_loss_only=True,
        seed=config["seed"], data_seed=config["seed"], remove_unused_columns=False,
        dataloader_num_workers=0, max_grad_norm=1.0,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_dataset, eval_dataset=dev_dataset,
                      data_collator=collate, processing_class=tokenizer)
    checkpoint = get_last_checkpoint(str(checkpoints))
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=checkpoint if checkpoint else None)
    dev_metrics = trainer.evaluate()
    trainer.save_model(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))
    write_json(root / "training_history.json", trainer.state.log_history)
    record = {"metrics": result.metrics, "dev_loss_metrics": dev_metrics,
              "elapsed_this_session_s": time.perf_counter() - started,
              "peak_gpu_allocated_gb": torch.cuda.max_memory_allocated() / 1024 ** 3,
              "resumed_from_checkpoint": checkpoint,
              "completed_optimizer_steps": trainer.state.global_step}
    write_json(completion, record)
    trainer.model.config.use_cache = True
    trainer.model.eval()
    trained = trainer.model
    del trainer, train_dataset, dev_dataset
    gc.collect()
    torch.cuda.empty_cache()
    print(json.dumps(record, indent=2))
    return trained


def adapter_digest(root):
    path = root / "adapter" / "adapter_model.safetensors"
    if not path.exists():
        raise RuntimeError("Adapter weights missing; training did not finish.")
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def compare_reports(baseline_scored, tuned_scored, root):
    comparisons = {}
    for suite in baseline_scored:
        comparisons[suite] = {
            "miss_rate": paired_bootstrap(baseline_scored[suite], tuned_scored[suite]),
            "over_redaction": paired_bootstrap(baseline_scored[suite], tuned_scored[suite],
                                                metric="unnecessary_character_redaction_rate"),
            "warning": "Cluster intervals resample normalized template groups. Small synthetic tests have limited external validity.",
        }
    write_json(root / "paired_comparison.json", comparisons)
    return comparisons


def export_results(root, reports_by_model, comparisons):
    rows = []
    for model_name, reports in reports_by_model.items():
        for suite, report in reports.items():
            if suite == "runtime":
                continue
            rows.append({"model": model_name, "suite": suite, "messages": report["messages"],
                         "entity_f1": report["entity_micro"]["f1"],
                         **{k: report[k] for k in ["entity_miss_rate_after_redaction", "pii_message_leak_rate",
                            "sensitive_character_leak_rate", "unnecessary_character_redaction_rate",
                            "clean_message_false_alarm_rate", "valid_json_rate", "valid_schema_rate",
                            "needs_review_rate", "generation_truncation_rate", "latency_median_s", "latency_p95_s"]}})
    with (root / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    detail = []
    for model_name, reports in reports_by_model.items():
        for suite, report in reports.items():
            if suite != "runtime":
                detail.extend({"model": model_name, "suite": suite, "entity": label, **metrics}
                              for label, metrics in report["per_entity"].items())
    with (root / "per_entity.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)
    # Learning targets, never a deployment or privacy certification.
    targets = {"min_support_per_class": 30, "recall": .90, "sin_driver_recall": .95,
               "max_entity_miss_rate": .05, "min_valid_schema_rate": .99,
               "max_clean_false_alarm_rate": .05}
    statuses = {}
    for suite, report in reports_by_model["tuned"].items():
        if suite == "runtime":
            continue
        supported = {label: m for label, m in report["per_entity"].items() if m["support"]}
        insufficient = [label for label, m in supported.items() if m["support"] < targets["min_support_per_class"]]
        checks = {
            "enough_support_for_present_classes": not insufficient,
            "entity_recall": bool(supported) and all(m["recall"] is not None and m["recall"] >=
                (targets["sin_driver_recall"] if label in {"SIN", "DRIVER_LICENSE"} else targets["recall"])
                for label, m in supported.items()),
            "redaction_miss_rate": report["entity_miss_rate_after_redaction"] is not None and report["entity_miss_rate_after_redaction"] <= .05,
            "schema_validity": report["valid_schema_rate"] >= .99,
            "clean_false_alarms": report["clean_message_false_alarm_rate"] is not None and report["clean_message_false_alarm_rate"] <= .05,
        }
        statuses[suite] = {"checks": checks, "under_supported_classes": insufficient,
                           "absent_classes": [label for label in LABELS if label not in supported],
                           "status": "insufficient_evidence" if insufficient else "meets_learning_targets" if all(checks.values()) else "needs_improvement"}
    write_json(root / "learning_targets.json", {"targets": targets, "results": statuses,
                                               "note": "Not a deployment certification. SIN has no native Canadian HF benchmark coverage."})
    lines = ["PII post-training experiment", "", "Results are separated by source; no headline score pools synthetic and HF data.",
             "The HF dataset does not establish Canadian SIN performance. Canadian SIN evidence is generated synthetic data only.",
             "A schema failure is blocked for review, counted as a detection miss, and given no redaction credit.",
             "Potential leakage is scored as if the unredacted source were returned; the demo actually blocks invalid outputs.",
             "Exact entity detection and character-level redaction are distinct: a wrong entity label can still mask sensitive text.",
             "All repeated exact substrings are masked. Unnecessary redaction measures this policy's cost.",
             "Missing denominators are null, never perfect scores. Smaller miss rates/false alarms/latency are better.",
             "", "Metrics:"]
    for r in rows:
        lines.append(json.dumps(r))
    lines.extend(["", "Learning targets:", json.dumps(statuses, indent=2), "", "Paired bootstrap:", json.dumps(comparisons, indent=2),
                  "", "Limitations: synthetic domain, limited template variety, lexical de-duplication heuristic, no real-message validation.",
                  "Do not repeatedly tune against frozen test/challenge outputs. Use a new holdout for another experimental cycle.",
                  "No claims about real-world privacy protection can be made from these fixtures alone."])
    (root / "RESULTS.txt").write_text("\n".join(lines), encoding="utf-8")
    return rows, statuses


def export_errors(data, scored_suites, root):
    lookup = {r["id"]: r for r in data["test"] + data["challenge"]}
    errors = []
    for suite, scored in scored_suites.items():
        for s in scored:
            if not s["exact_match"]:
                row = lookup[s["id"]]
                errors.append({"suite": suite, "id": s["id"], "text": row["text"],
                               "gold_spans": row["spans"], **s})
    write_jsonl(root / "tuned_errors.jsonl", errors)
    return len(errors)
