# Training the adapter

## Recorded experiment

v2 is **Qwen3-1.7B fine-tuned with QLoRA for English PII extraction**. It is supervised fine-tuning of a causal language model, with JSON extraction targets. It is not a BERT token-classification model, phishing classifier, or identity/address-verification service.

| Setting | Recorded v2 value |
|---|---|
| Base model | `Qwen/Qwen3-1.7B` |
| Quantized frozen backbone | 4-bit NF4, double quantization |
| Compute on T4 | FP16; BF16 emulation is not treated as native support |
| LoRA | rank 8, alpha 16, dropout 0.05, all linear layers |
| Target modules | q/k/v/o projections and gate/up/down projections |
| Optimizer | AdamW, learning rate 1e-4, weight decay 0.01 |
| Schedule | cosine, warmup ratio 0.05 |
| Microbatch / accumulation | 1 / 8; effective batch size 8 |
| Epochs / optimizer steps | 2 / 370 |
| Training sequence limit | 1,024 tokens; long examples excluded, not truncated |
| Generation allowance | 512 new tokens, greedy decoding, thinking disabled |
| Checkpoint interval | 25 steps; latest two retained |
| Seed | 42 |

Prompt and padding labels use `-100`; loss is applied to target JSON and EOS. Gradient checkpointing reduces activation memory. Exact package versions, model/dataset commits, policy hash and original scientific-code hash are in [the recorded configuration](../configs/v2_experiment.json).

Training completed in 3,034.271 seconds, with train loss 0.07251 and development loss 0.03933. The latter is teacher-forced token loss, **not** precision, recall or reliable redaction quality. The later generation evaluation found substantial detection and robustness failures.

## Entity and annotation policy

- **PERSON:** given/family-name components; combine adjacent components separated only by whitespace, exclude titles.
- **EMAIL:** exact email strings, including example domains.
- **ADDRESS:** street/building/unit, city, state/province and postal-code components. Standalone annotated city/state/postal-code values count; country-only mentions and coordinates are excluded. The implementation merges adjacent address components separated only by whitespace/commas with a gap of at most five characters. PERSON merging has the same gap cap.
- **SIN:** a contextually stated Canadian Social Insurance Number, including a typo/checksum-invalid value. Detection does not establish number validity. US SSNs, UK NI numbers and unrelated nine-digit IDs are out of scope for SIN.
- **DRIVER_LICENSE:** the identifier, excluding unrelated passport/document IDs. Generated licence formats are fixtures, not proof of valid provincial formats.

`src/pii_core.py` is the executable policy. Its normalization maps the source labels to these five labels; `SOCIALNUMBER` remains unmapped.

## Data and splits

| Split | HF English | Generated Canadian | Total |
|---|---:|---:|---:|
| Train | 1,000 | 480 | 1,480 |
| Development | 150 | 90 | 240 |
| Test | 200 | 160 | 360 |
| Separate authored challenge | 0 | 20 authored cases | 20 |

The original HF train/validation files are combined and regrouped into deterministic 80/10/10 template buckets. Every raw annotated entity class is masked when constructing a template fingerprint, including classes outside the target policy. Exact-text duplicates are removed. A five-word shingle Jaccard filter removes near templates across selected holdouts at threshold 0.85. This lexical safeguard does not guarantee semantic independence.

The sampler balances positive coverage and retains clean negatives. Bad offsets/value mismatches and overly long examples are counted and excluded. Generated splits use disjoint template families and complete identifier/name values, but their template diversity is limited. The separate authored challenge is excluded from training and development.

Inspect [the data audit](../reports/v2/data_audit.json) before interpreting scores. Native Canadian SIN coverage in the HF subset is zero. Review the [dataset terms](../THIRD_PARTY_NOTICES.md) before downloading or training.

## Run in Colab

1. Open `notebooks/01_train_and_evaluate.ipynb` in a **fresh Colab GPU runtime**. T4 is sufficient for the recorded configuration.
2. Keep the new smoke run for an environment/pipeline check, or choose `MODE="full"` and a new `RUN_NAME` for a full experiment.
3. Run the checkout and offline checks, then the dependency and storage cells. Only the Colab installer removes optional conflicting vision/audio packages; it does not uninstall packages on a local machine.
4. Initialize the pinned-reference manifest and tokenizer. The reference helper pins the recorded upstream revisions for a new run. Existing manifests are never overwritten; the original runtime validates configuration, policy and code hashes.
5. Prepare/audit the data, establish the regex and unchanged-model baselines, train, optionally generate development predictions, and evaluate the held-out suites.
6. Download the summary. Keep prepared data, raw outputs, checkpoints and adapters in the private run directory.

A smoke run uses 256 HF + 120 generated training messages, 30 optimizer steps, 84 development messages, 96 test messages and 20 challenge cases. Its scores are not a matched comparison with the larger v2 test set.

## Resume or evaluate a completed adapter

To resume the original Drive run, select `MODE="full"`, `RUN_NAME="qwen3_pii_v2"`, and the same Drive output root. Set `EVALUATION_ONLY=True` to require a completed adapter before continuing; set `GENERATE_DEV_PREDICTIONS=False` if only test/challenge generation is needed. Evaluation-only mode does not start training when the completion marker is missing.

The preserved v2 runtime reloads a completed adapter through `training_complete.json`. Otherwise it restores full trainer state from the latest checkpoint. It rejects a changed configuration or scientific-code hash. A changed GPU/package environment invalidates prediction caches, so expensive generation may rerun even when training is reused.

Keep a fresh run name for changes to labels, prompts, data, hyperparameters, or source code. Use development examples for iteration and a new independent holdout for the next experimental cycle; the published tests have already been inspected.
