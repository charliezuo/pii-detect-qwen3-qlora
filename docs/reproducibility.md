# Reproducibility and artifacts

## Reference identity

| Component | Pinned identity |
|---|---|
| HF base | `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| HF dataset | `ai4privacy/pii-masking-300k` at `c8c77895a005822682b66ab547fc0422579bc1d3` |
| Policy SHA-256 | `b64696e2f1d3d2336a6f90b00bfa983f51c5299c4480483b49f1c719a9d5118b` |
| v2 scientific-code SHA-256 | `4edaf3ce5902a6518c2a9b66d3bda8e3ef14ca0c72dcb5288322f09e8eab06fd` |
| llama.cpp | release `b12855` |
| GGUF repository revision | `90862c4b9d2787eaed51d12237eafdfe7c5f6077` |

The scientific-code digest is SHA-256 of the UTF-8 text of `pii_runtime.py` followed by `pii_core.py`, using Python universal-newline reads. Those source files are preserved from v2. Notebook presentation cleanup and extra repository helpers do not retroactively change the recorded model.

[Recorded configuration](../configs/v2_experiment.json) includes Colab package versions. Colab's original CUDA-enabled PyTorch was **2.14.1+cu130**. `requirements-train.txt` pins the Hugging Face stack and leaves CUDA PyTorch to the GPU environment; a different Torch/CUDA installation is a new environment, not an exact replay. GPU kernels, libraries and quantization can change outputs even with seed 42.

## Private run directory

```text
qwen3_pii_v2/
  manifest.json                  configuration, policy/code hashes, upstream commits
  data_audit.json                normalization/split/coverage/round-trip audit
  prepared_data.json             frozen examples and spans: keep private
  adapter/                       tokenizer, adapter config and safetensors: keep private
  checkpoints/                   trainer/optimizer state: keep private
  training_complete.json         completion marker and measured training statistics
  training_history.json          token-loss history
  *_predictions.jsonl            raw generations and fingerprints: keep private
  *_scored.jsonl                 row-level scored results: keep private
  *_report.json                  aggregate metrics
```

A resumable training run needs the original manifest, matching code/configuration, prepared data and checkpoint state. A completed-adapter evaluation needs the manifest, frozen data, adapter config/weights and saved tokenizer. An adapter-only download is insufficient to reproduce the frozen benchmark.

## Checks already performed

- Completion marker: two epochs, 370 optimizer steps; 392 F32 LoRA tensors.
- Frozen prepared-data digest matches the saved audit.
- All 380 local test/challenge prediction IDs and text hashes verified; no duplicates or omitted cases.
- The local scorer exactly reproduces all six saved regex and original-model aggregate reports when re-scoring their original predictions.
- Model download and adapter identities recorded in [CPU provenance](../reports/v2/cpu_provenance.json) and [integrity report](../reports/v2/evaluation_integrity.json).
- One supplementary counterfactual is excluded from benchmark totals.

The cleaned notebook has clear execution counts and no captured outputs. Repository CI validates code, fixtures, notebook structure/configuration and aggregate-report consistency. It does **not** retrain the model, download restricted data or claim a new GPU execution of the cleaned notebook.

## Source publication boundary

The public reports are curated aggregate measurements. Machine-specific paths and raw message content have been removed from provenance and counterfactual summaries. The source repository does not include the trained weights or input datasets. `.gitignore` is a safeguard, not a substitute for reviewing the explicit upload file list.
