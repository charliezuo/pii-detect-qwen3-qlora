# Local CPU evaluation

This is a separate deployment evaluation, not an exact recreation of Colab NF4. Keep your private run directory outside the public source tree or under ignored `runs/`. The repository contains no model weights or frozen source messages.

## Inputs

- A completed run with `manifest.json`, `data_audit.json`, `prepared_data.json`, and the original `adapter/` including its saved tokenizer.
- The official [Qwen3-1.7B Q8_0 GGUF](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/tree/90862c4b9d2787eaed51d12237eafdfe7c5f6077).
- Your converted GGUF LoRA adapter. Keep it private while dataset/derivative distribution rights are unresolved.
- A compatible [llama.cpp](https://github.com/ggml-org/llama.cpp) CPU build. The recorded run used release `b12855`.

The published artifact hashes are in [CPU provenance](../reports/v2/cpu_provenance.json) and [evaluation integrity](../reports/v2/evaluation_integrity.json). Verify downloads with SHA-256; a matching filename is insufficient.

## Convert a saved PEFT adapter

Use the official llama.cpp source at the recorded release. Install its conversion requirements and CPU PyTorch in an isolated conversion environment. Download the matching base model's `config.json` at the recorded HF model revision into a private `base-config` directory. Then use the official converter:

```bash
python llama.cpp/convert_lora_to_gguf.py --base base-config --outtype f32 --outfile models/pii_v2_adapter.gguf PRIVATE_RUN/adapter
```

Here `PRIVATE_RUN` is your own completed run directory, not a repository file. The original evaluation converted 392 LoRA tensors, retaining F32. Full base weights are supplied separately by the Q8_0 GGUF. Consult the [official converter at b12855](https://github.com/ggml-org/llama.cpp/blob/b12855/convert_lora_to_gguf.py) for the version-specific command.

## Start inference on loopback

The following uses Linux/macOS shell syntax; on Windows use `llama-server.exe` and the corresponding executable paths. Do not paste shell line-continuation characters between different shells.

```bash
llama-server -m models/Qwen3-1.7B-Q8_0.gguf \
  --lora models/pii_v2_adapter.gguf -ngl 0 \
  --host 127.0.0.1 --port 8765 -c 4096 -np 1 \
  --threads 2 --threads-batch 2 --threads-http 2 \
  --cache-ram 256 -b 512 -ub 256 \
  --no-context-shift --no-webui --no-warmup
```

The server is deliberately loopback-only. Run one evaluation client at a time; competing clients distort latency. The client requires the loaded adapter path to match the adapter file you specify. Stop the server when finished to release memory.

## Generate and score

In a separate Python 3.12 environment:

```bash
python -m pip install -r requirements-cpu-eval.txt
python scripts/evaluate_cpu.py \
  --run-dir PRIVATE_RUN --output-dir runs/cpu-evaluation \
  --base-gguf models/Qwen3-1.7B-Q8_0.gguf \
  --adapter-gguf models/pii_v2_adapter.gguf \
  --engine-id b12855 --suite test --baseline-challenge
```

`--suite test` evaluates 200 HF, 160 Canadian generated, and 20 challenge messages for the recorded full run. The optional CPU baseline uses adapter scale zero on the same challenge cases. `--suite dev` evaluates the 240 development messages separately. A smoke run has different suite sizes.

The client uses the saved tokenizer to reproduce the chat-template token IDs with thinking disabled. It sends a 512-token greedy request with no JSON grammar, rejects context truncation, fingerprints model/adapter hashes and engine identity, and saves each completed generation atomically. A rerun reuses matching text/runtime cache entries; a changed fingerprint requires new inference. The portable client has its own fingerprint schema, so it does not silently reuse legacy caches produced by another runner.

## Re-score existing predictions without inference

If you already have the corresponding `cpu_q8_tuned_*_predictions.jsonl` files in the output directory:

```bash
python scripts/evaluate_cpu.py \
  --run-dir PRIVATE_RUN --output-dir runs/cpu-evaluation \
  --suite test --score-only
```

This path requires no GPU, tokenizer dependencies or running server. It verifies data/text hashes, refuses missing or duplicate valid prediction IDs, and does not fill absent generations. It preserves original prediction timing. It is a scoring replay, not a new runtime measurement. Do not mix predictions from different backends or adapter versions and call them one deployment result.

Outputs include raw generations, scored rows, errors, per-suite aggregates, a combined report and selected-suite coverage. Raw logs remain private and ignored by Git. The client does not publish artifacts. See [evaluation semantics](evaluation.md) before interpreting any score.
