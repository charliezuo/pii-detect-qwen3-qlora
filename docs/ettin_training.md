# Ettin-68M PII token classifier

The new experiment fully fine-tunes `jhu-clsp/ettin-encoder-68m` for PERSON, EMAIL, ADDRESS, Canadian SIN and DRIVER_LICENSE. It is a separate encoder model with an 11-label BIO token-classification head. Every backbone parameter is trainable. It does not use the Qwen adapter, QLoRA, a chat prompt or generated JSON.

Upload [02_ettin_full_finetuning.ipynb](../notebooks/02_ettin_full_finetuning.ipynb) directly to Google Colab. The notebook embeds checksum-verified helper files and its reference manifest, so no repository checkout or additional source upload is required. Readable source is in [ettin_core.py](../src/ettin_core.py) and [ettin_runtime.py](../src/ettin_runtime.py). Rebuild with `python scripts/build_ettin_notebook.py`; validate freshness with `--check`.

## GPU and first run

CPU training is possible in principle. A Colab GPU is the practical training choice for this workflow; start with T4 and a fresh runtime. CPU inference is a separate deployment option. This project does not purchase compute or automatically deploy trained weights.

1. Upload the notebook at [Colab](https://colab.research.google.com/) using **File → Upload notebook**.
2. Choose **Runtime → Change runtime type → T4 GPU**, if available.
3. Leave `MODE="smoke"`, `SAVE_TO_DRIVE=True` and the other defaults. Run the cells in order and authorize your own Drive mount.
4. Save the displayed run name. The smoke run performs 20 optimizer updates with development checks at steps 10 and 20. Its accuracy is not a meaningful final model claim.
5. Download the `*_summary.zip` produced at the end and review it before committing to the full run.
6. For the full experiment, use a fresh GPU session, `MODE="full"` and a new run name. Do not reuse the smoke run name with different settings.

The notebook retains Colab's CUDA PyTorch and requires PyTorch >=2.6. Its pinned text dependencies are in [requirements-ettin.txt](../requirements-ettin.txt). Only the Colab installer removes optional audio/vision packages to prevent unrelated import conflicts. It refuses to run this installer on a normal local Python environment. No FlashAttention compilation is required.

The pinned upstream checkpoint currently distributes `pytorch_model.bin`. Transformers retains its safe weights-only loading behavior; no unsafe deserialization override is used. The trained checkpoint is saved as safetensors. Model and dataset commits are pinned in [ettin_reference.json](../configs/ettin_reference.json).

## Default settings and cost measurement

| Setting | Smoke | Full |
|---|---|---|
| HF train / development / test messages | 128 / 40 / 80 | 3,000 / 300 / 400 |
| Generated Canadian train / development / test | 120 / 32 / 48 | 1,200 / 180 / 240 |
| Authored diagnostics | 38 | 38 |
| Optimizer updates | 20 | Up to 3 epochs |
| Development check and checkpoint interval | 10 updates | 50 updates |
| Microbatch / accumulation | 4 / 4 | 4 / 4 |
| Learning rate | 3e-5 | 3e-5 |
| Window / overlap | 512 / 128 tokens | 512 / 128 tokens |

Both modes use AdamW, weight decay 0.01, linear schedule, warm-up ratio 0.1, gradient checkpointing and an effective batch size of 16 windows. All overlapping windows contribute training loss, so repeated overlap tokens receive additional weight. T4 uses FP16 autocast; native BF16 is selected on supported GPUs. SDPA is used and reference compilation is disabled. The actual upstream positional limit is 7,999; this experiment deliberately uses smaller windows.

Window count, GPU model, package versions, actual training time, steps and peak allocated CUDA memory are recorded. Full run duration and Colab credit use have not been measured. Do not assume the smoke wall time scales linearly: downloads, initialization, validation and checkpoint writes have different costs. Free GPU availability and paid compute-unit rates are controlled by Colab. Disconnect the runtime after downloading results.

Persistent output is `MyDrive/pii_ettin_runs/RUN_NAME`. Allow several GB for model and optimizer checkpoints. The manifest, frozen prepared data and code hashes prevent accidental reuse of a run with changed settings. The final model and completion marker are written before held-out evaluation, and each evaluation suite saves its report independently.

## Labels, data and independence

The original [annotation policy](training.md#entity-and-annotation-policy) and its executable `pii_core.py` are preserved. Generic SOCIALNUMBER annotations are not relabeled Canadian SIN. Country-only mentions remain outside ADDRESS. Detection includes contextually stated SIN values with typos; it is not identity or identifier-validity verification.

The pinned AI4Privacy English files are normalized and deduplicated, and assigned to the original deterministic masked-template buckets. This keeps original Qwen training buckets out of the new HF test pool. All 350 HF masked-template hashes from the previously inspected Qwen development/test selections are excluded from new data. Near-template filtering at five-word shingle Jaccard 0.85 further protects the selected holdouts. These lexical safeguards do not guarantee semantic independence.

New generated Canadian templates have separate split families and complete values. Their SINs, names, licence identifiers and addresses are generated fixtures. Licence formats are illustrative, without a claim of provincial validity. Native HF SIN support remains zero. Synthetic results must be reported separately from HF results and cannot establish real Canadian-message accuracy.

Messages above the app's 5,120 UTF-8-byte limit are excluded and counted. Accepted messages are fully processed in overlapping windows; there is no silent 512-token truncation. Training rows with subtokens overlapping multiple gold entities are excluded and counted. Evaluation retains difficult token-boundary cases. Gold BIO round-trip diagnostics report representational limits.

## Evaluation and checkpoint choice

The best saved checkpoint is selected by exact entity F1 on complete development messages, with a fixed decoder. This F1 pools the configured development mixture for selection; held-out results remain separated by source. Test and challenge predictions never select the checkpoint. There is a limited regex baseline; no accuracy claim is made for a randomly initialized token head.

Inference averages FP32 logits for tokens appearing in overlapping windows. BIO decoding repairs an orphan I tag as a new span, trims leading/trailing whitespace, and applies the shared adjacent PERSON/ADDRESS component policy. Predictions are native character spans and never expand to every occurrence of a returned string. This is a different representation from Qwen's value-based extraction and is explicitly recorded.

Each suite reports exact label-and-boundary precision/recall/F1, label support, complete-entity redaction misses, PII-message leak rate, sensitive-character leakage, unnecessary masking and clean-message false alarms. Invalid requests remain failures with no extraction credit. There is no generated-JSON-validity metric. A valid empty prediction does not establish that text is free of PII.

Held-out suites are HF English, generated Canadian, authored behavior, paired embedded-instruction variants, and exact 5 KB messages. The 38 authored examples include repeated strings, accented names, whole addresses, typo SINs, unrelated numeric/document IDs, instructions before/after PII, and entities at beginning/middle/end of long messages. Authored checks are diagnostics with few template families, not an independent real-world benchmark. Inspect individual pairs privately; a pooled score cannot establish instruction robustness.

The new datasets and decoder differ from Qwen v2. Comparing their headline scores would not isolate architecture or training benefit. A future matched comparison must run both systems against exactly the same newly frozen messages and annotation policy, keeping backend/precision and output representation differences explicit. New test outputs become inspected after this run; use development data for subsequent revisions and reserve a new holdout next cycle.

## CPU performance and exports

The optional benchmark moves the same checkpoint to CPU/FP32, sets two threads, and measures one short and two exact 5 KB fixtures. Three timed repetitions follow one warm-up per case. Timings include tokenization, all windows, forward passes and decoding; loading, network, Gradio queue and cold-start time are excluded. A three-repeat p95 is preliminary. Colab CPUs differ from the user's older laptop CPU. Optional full CPU evaluation checks the same frozen suites after the GPU assessment; it can extend the session substantially.

The aggregate summary ZIP uses an explicit file allowlist. It contains manifests, data coverage/oracle diagnostics, training history/completion statistics, suite/per-label metrics, and completed CPU checks. It excludes raw/prepared messages, row-level outputs, model weights, optimizer checkpoints and credentials. Raw diagnostics stay in `private_results/` in the private run directory.

The complete `model/` directory contains safetensors, model configuration, tokenizer files and inference settings. Preserve it for deployment. Optional `DOWNLOAD_MODEL_ZIP=True` downloads that directory separately. No weights or dataset files are added to the public repository. Check [third-party notices](../THIRD_PARTY_NOTICES.md) before distribution or serving.

## Resume, missing files and limitations

To resume, keep the same run name, mode, source and environment. Rerun the notebook in order: frozen data is hash-checked, the latest complete Trainer checkpoint restores training state, and a verified completed model bypasses training. `EVALUATION_ONLY=True` refuses to train if the completion marker/model is missing. A changed environment requires a new run name in this initial workflow.

If evaluation is interrupted after training, the model remains saved; use evaluation-only to regenerate reports. If CPU benchmarking is too slow, skip it and download the GPU/regex summary already written in section 9. Required aggregate files are checked during export, so an incomplete run cannot silently masquerade as complete. Model-loading/training/setup failures stop the notebook; per-message inference failures are counted in reports.

No Colab GPU run or final accuracy/latency result has been produced by preparing this notebook. Local verification uses synthetic checks and the actual public tokenizer/weights; it is an engineering check, not a trained-model benchmark.
