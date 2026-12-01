# English PII detection with Qwen3 and QLoRA

A reproducible post-training experiment that adapts **Qwen3-1.7B** to extract five entity types from English messages: **PERSON, EMAIL, ADDRESS, Canadian SIN, and DRIVER_LICENSE**. The model generates exact-text JSON entities; the application parser locates and masks every exact occurrence.

**[Try the live app on Hugging Face](https://huggingface.co/spaces/mldscz/pii_detect_qwen_qlora)** · [Hosted setup and measured behavior](docs/zerogpu_deployment.md)

[Open the training notebook in Colab](https://colab.research.google.com/github/charliezuo/pii-detect-qwen3-qlora/blob/main/notebooks/01_train_and_evaluate.ipynb) · [Training](docs/training.md) · [Evaluation](docs/evaluation.md) · [Model card](docs/model_card.md)

## Demo cautions

- **Use synthetic examples.** Do not submit real personal, sensitive or confidential information. Hosted inputs are processed on Hugging Face infrastructure.
- **Review every result.** The model can miss PII and produce false positives. Empty detections or valid JSON do not establish that text is free of PII; even a redacted result may still contain sensitive information. Use this as a research demo, not as an automatic privacy safeguard.
- **Known failures remain.** Address detection is incomplete, and instructions embedded in a message can cause the model to omit SINs. See the [failure analysis](docs/evaluation.md).
- **Detection is not verification.** The app does not establish whether a SIN or licence number is valid, an address exists, or an email is trustworthy or free of phishing risk.
- **Free-host latency varies.** ZeroGPU queues, allocation, sleep and daily quotas affect availability. End-to-end responses can take tens of seconds even when GPU computation takes less than one second. See the [observed timings and limitations](docs/zerogpu_deployment.md#observed-hosted-smoke-results).
- **Keep benchmark scope clear.** The scores below come from the CPU Q8 evaluation. The live app uses BF16 GPU inference and has generated smoke checks, not a full matched GPU benchmark or production load test.

## Current status

- v2 QLoRA training completed on a Tesla T4: **370 optimizer steps, two epochs, 50.6 minutes**, peak allocated GPU memory **4.12 GiB**.
- The downloaded training folder contained **46/240 development generations**. Those partial results are labeled as partial; the folder does not establish why the remaining files were missing.
- A separate local CPU evaluation completed **all 360 frozen test messages plus 20 authored challenge cases** using the saved adapter.
- The **Gradio ZeroGPU app is deployed on Hugging Face**, with the adapter stored in a private model repository. See [hosted setup and smoke results](docs/zerogpu_deployment.md). A separate [local CPU app](docs/huggingface_deployment.md) remains available.

## Measured v2 results

Raw model outputs, strict exact-label-and-span scoring; invalid outputs receive no extraction/redaction credit.

| Frozen suite | Messages | Precision | Recall | F1 | Valid schema |
|---|---:|---:|---:|---:|---:|
| HF English | 200 | 79.7% | 59.8% | 68.4% | 94.0% |
| Generated Canadian | 160 | 95.5% | 84.3% | 89.6% | 100.0% |
| Authored challenge | 20 | 88.2% | 93.8% | 90.9% | 100.0% |

These are **CPU deployment results**: official Q8_0 GGUF base plus converted F32 LoRA through llama.cpp. Training and the original baseline used Transformers/bitsandbytes NF4 on T4. Cross-backend rows do not establish a controlled fine-tuning improvement. A small matched CPU baseline/tuned comparison is reported separately.

The scores expose concrete weaknesses:

- HF address recall: **34.6%**. Twelve HF outputs failed strict validation; three exhausted the output budget.
- Canadian SIN recall: **65.8%**. All **20** generated messages ending with an instruction to return no entities produced valid empty JSON and missed **40 SIN occurrences**. In one paired probe, removing only that instruction restored both occurrences.
- Canadian examples use eight held-out generated template families. They do **not** establish real-world Canadian performance.

See [evaluation details](docs/evaluation.md) and the [aggregate evidence](reports/v2/README.md). Valid JSON alone does not establish correct detection or robustness to instructions inside message data.

## Repository layout

```text
notebooks/01_train_and_evaluate.ipynb  readable Colab workflow
src/pii_core.py                       entity policy, data preparation, parser, scoring
src/pii_runtime.py                    original v2 CUDA training and evaluation
src/reference_run.py                  pinned-reference manifest helper
scripts/                             offline checks and local CPU evaluation
tests/                               annotation, parser, metric and cache checks
configs/v2_experiment.json            recorded configuration and upstream revisions
reports/v2/                          aggregate results and provenance only
docs/                                training, evaluation, model card, reproduction
app.py                               Gradio app entrypoint
Dockerfile                           pinned CPU runtime for Hugging Face Spaces
```

## Gradio app

The interface includes generated examples, highlighted entities, exact spans, redacted text, raw-output inspection, and measured evaluation/model-detail tabs. The local CPU app uses the evaluated Q8 base and F32 GGUF adapter; the hosted ZeroGPU app uses a BF16 base and the original PEFT adapter. Both retain the fixed prompt and strict parser and disable live inference when model configuration is missing.

To run the local CPU interface:

```bash
python -m pip install -r requirements-app.txt
python app.py
```

Use a separate app environment from the training dependencies. Configure verified local assets for live inference, or publish to a protected CPU Docker Space. Without adapter configuration, live detection is disabled and the evaluation remains available. [Full setup, privacy behavior and deployment instructions](docs/huggingface_deployment.md).

For the hosted app, see the [ZeroGPU deployment and observed results](docs/zerogpu_deployment.md). Its displayed CPU evaluation is labeled separately from GPU inference.

## Run the offline checks

Python **3.10+**; Python **3.12** is the reference environment. These checks need no GPU, model weights, dataset download, or third-party Python packages:

```bash
git clone https://github.com/charliezuo/pii-detect-qwen3-qlora.git
cd pii-detect-qwen3-qlora
python scripts/check_project.py
```

The Colab notebook starts with a **new smoke experiment** by default. Select `MODE="full"` for the v2-sized training configuration. Follow [the training guide](docs/training.md) for a fresh run or evaluation-only use of a completed adapter. GPU training is not rerun by the offline checks.

To reproduce the CPU deployment evaluation, use [the local evaluation guide](docs/local_evaluation.md). Inference needs the base model **and** an adapter; the small adapter file is not a standalone model.

## Data and artifacts

The English data comes from [AI4Privacy pii-masking-300k](https://huggingface.co/datasets/ai4privacy/pii-masking-300k). Generic US/UK `SOCIALNUMBER` labels are **not** relabeled as Canadian SIN. Clearly identified generated Canadian examples supply SIN supervision and tests.

This public repository contains original project code, notebook text, generated fixture templates, and aggregate measurements. Raw HF records, frozen prepared datasets, row-level predictions/errors, checkpoints, model weights, credentials, and machine-specific paths are excluded.

The base model is [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), Apache-2.0. See [third-party notices](THIRD_PARTY_NOTICES.md) for separate dataset/model terms and artifact distribution requirements.
