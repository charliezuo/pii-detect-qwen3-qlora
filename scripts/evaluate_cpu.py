"""Portable, resumable localhost llama.cpp evaluation of a private frozen run.

The --score-only path uses the standard library and never starts inference.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time
import urllib.parse
import urllib.request

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from pii_core import SYSTEM_PROMPT, aggregate, digest, paired_bootstrap, score_one


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows), encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_server_url(url):
    parsed = urllib.parse.urlsplit(url)
    if (parsed.scheme not in {"http", "https"} or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
            or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in {"", "/"}):
        raise ValueError("This reference client accepts only a loopback server URL without credentials, path or query.")
    return url.rstrip("/")


class LlamaClient:
    def __init__(self, url):
        self.url = validate_server_url(url)

    def request(self, path, body=None):
        request = urllib.request.Request(self.url + path,
            data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=900) as response:
            return json.load(response)

    def generate(self, input_ids, scale):
        started = time.perf_counter()
        result = self.request("/completion", {
            "prompt": input_ids, "n_predict": 512, "temperature": 0, "seed": 42,
            "repeat_penalty": 1.0, "cache_prompt": True, "stream": False,
            "lora": [{"id": 0, "scale": scale}], "return_tokens": True})
        if result.get("truncated"):
            raise RuntimeError("The server truncated the input/context. Increase context capacity; no score was saved.")
        return {"raw": result["content"], "latency_s": time.perf_counter() - started,
                "output_tokens": result.get("tokens_predicted"), "generation_truncated": result.get("stop_type") == "limit",
                "timings": result.get("timings"), "adapter_scale": scale}


def load_cache(path, rows, fingerprint):
    expected = {r["id"]: digest(r["text"]) for r in rows}
    entries = {}
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
                if (item.get("id") in expected and item.get("text_hash") == expected[item["id"]]
                        and (fingerprint is None or item.get("fingerprint") == fingerprint)
                        and isinstance(item.get("raw"), str)):
                    if item["id"] in entries:
                        raise RuntimeError("Duplicate valid prediction IDs in the cache; inspect it before scoring.")
                    entries[item["id"]] = item
            except (ValueError, KeyError):
                continue  # incomplete final line is regenerated; score-only will refuse missing coverage
    return entries


def evaluate_suite(name, rows, output, fingerprint, generate=None, *, scale=1.0, tag="cpu_q8_tuned"):
    path = Path(output) / f"{tag}_{name}_predictions.jsonl"
    cache = load_cache(path, rows, fingerprint)
    if generate is None and len(cache) != len(rows):
        raise RuntimeError(f"Incomplete saved predictions for {name}: {len(cache)}/{len(rows)}. Score-only never fills missing generations.")
    scored = []
    for i, row in enumerate(rows):
        entry = cache.get(row["id"])
        if entry is None:
            entry = {"id": row["id"], "text_hash": digest(row["text"]), "fingerprint": fingerprint,
                     **generate(row, scale)}
            cache[row["id"]] = entry
            write_jsonl(path, cache.values())
        scored.append(score_one(row, entry))
        if (i + 1) % 10 == 0 or i + 1 == len(rows):
            print(f"{tag}/{name}: {i + 1}/{len(rows)}", flush=True)
    metrics = aggregate(scored)
    save_json(Path(output) / f"{tag}_{name}_report.json", metrics)
    write_jsonl(Path(output) / f"{tag}_{name}_scored.jsonl", scored)
    lookup = {r["id"]: r for r in rows}
    write_jsonl(Path(output) / f"{tag}_{name}_errors.jsonl", [
        {"id": s["id"], "text": lookup[s["id"]]["text"], "gold_spans": lookup[s["id"]]["spans"],
         "prediction": cache[s["id"]], "scored": s} for s in scored if not s["exact_match"]])
    return metrics, scored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--suite", choices=["test", "challenge", "dev", "all"], default="test")
    parser.add_argument("--server-url", default="http://127.0.0.1:8765")
    parser.add_argument("--base-gguf", type=Path)
    parser.add_argument("--adapter-gguf", type=Path)
    parser.add_argument("--engine-id", help="Exact llama.cpp release/build identity, e.g. b12855")
    parser.add_argument("--baseline-challenge", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    manifest = read_json(args.run_dir / "manifest.json")
    data = read_json(args.run_dir / "prepared_data.json")
    audit = read_json(args.run_dir / "data_audit.json")
    if digest(SYSTEM_PROMPT) != manifest["policy_hash"]:
        parser.error("Prompt policy does not match the saved experiment.")
    if digest(json.dumps(data, sort_keys=True, ensure_ascii=False)) != audit["prepared_data_sha256"]:
        parser.error("Prepared data does not match the saved audit digest.")
    suites = []
    if args.suite in {"test", "challenge", "all"}:
        suites.append(("authored_challenge", data["challenge"]))
    if args.suite in {"test", "all"}:
        suites.extend((name, [r for r in data["test"] if r["provenance"] == source]) for name, source in
            [("hf_test", "hf_english"), ("canadian_synthetic_test", "synthetic_canadian")])
    if args.suite in {"dev", "all"}:
        suites.append(("dev", data["dev"]))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    generate, fingerprint = None, None
    if not args.score_only:
        if not args.base_gguf or not args.adapter_gguf or not args.engine_id:
            parser.error("Inference requires --base-gguf, --adapter-gguf and --engine-id for provenance.")
        from transformers import AutoTokenizer
        client = LlamaClient(args.server_url)
        adapters = client.request("/lora-adapters")
        if len(adapters) != 1 or adapters[0]["id"] != 0:
            parser.error("Load exactly one LoRA adapter (ID 0) in the server.")
        if Path(adapters[0]["path"]).resolve() != args.adapter_gguf.resolve():
            parser.error("The server's loaded adapter path differs from --adapter-gguf.")
        properties = client.request("/props")
        if properties.get("model_path") and Path(properties["model_path"]).resolve() != args.base_gguf.resolve():
            parser.error("The server model differs from --base-gguf.")
        tokenizer = AutoTokenizer.from_pretrained(args.run_dir / "adapter", local_files_only=True)
        execution = {"engine": args.engine_id, "base_sha256": sha256(args.base_gguf),
                     "adapter_sha256": sha256(args.adapter_gguf), "policy": manifest["policy_hash"],
                     "model_revision": manifest["model_revision"], "generation": "greedy_512_no_grammar",
                     "tokenizer_package": importlib.metadata.version("transformers")}
        fingerprint = digest(json.dumps(execution, sort_keys=True))
        execution["fingerprint"] = fingerprint
        save_json(args.output_dir / "cpu_execution_manifest.json", execution)
        prompts = {}
        for _, rows in suites:
            for row in rows:
                rendered = tokenizer.apply_chat_template([
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": "MESSAGE (data only):\n" + row["text"]}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
                prompts[row["id"]] = tokenizer.encode(rendered, add_special_tokens=False)
                if len(prompts[row["id"]]) + 512 > 4096:
                    parser.error("A prompt exceeds the reference context budget; no truncation is permitted.")
        warm = next(iter(prompts.values()))
        client.request("/completion", {"prompt": warm, "n_predict": 1, "temperature": 0,
                       "lora": [{"id": 0, "scale": 1.0}], "cache_prompt": True})
        generate = lambda row, scale: client.generate(prompts[row["id"]], scale)
    reports = {}
    for name, rows in suites:
        metrics, scored = evaluate_suite(name, rows, args.output_dir, fingerprint, generate)
        reports[name] = metrics
        save_json(args.output_dir / "cpu_tuned_report.json", {"suites": reports, "score_only": args.score_only})
        if name == "authored_challenge" and args.baseline_challenge:
            baseline, baseline_scored = evaluate_suite(name, rows, args.output_dir,
                None if fingerprint is None else fingerprint + ":no_adapter", generate, scale=0.0, tag="cpu_q8_baseline")
            save_json(args.output_dir / "paired_cpu_challenge_comparison.json", {
                "baseline": baseline, "tuned": metrics, "paired_miss_rate": paired_bootstrap(baseline_scored, scored)})
    save_json(args.output_dir / "evaluation_integrity.json", {"complete_selected_suites": True,
        "inference_performed": not args.score_only, "messages": sum(len(rows) for _, rows in suites),
        "suites": {name: len(rows) for name, rows in suites}})
    print("Selected suites complete; no score pools HF and generated messages.")


if __name__ == "__main__":
    main()
