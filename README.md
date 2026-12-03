# English PII detection with Qwen3 QLoRA and Ettin

A reproducible post-training experiment that adapts **Qwen3-1.7B** to extract five entity types from English messages: **PERSON, EMAIL, ADDRESS, Canadian SIN, and DRIVER_LICENSE**. The model generates exact-text JSON entities; the application parser locates and masks every exact occurrence.

The project also fully fine-tunes **Ettin-68M** as a native token classifier. Its deployed application applies the approved SIN policy on CPU, with Qwen retained as a comparison. [Ettin deployment and private model export](docs/ettin_deployment.md).

**[Try the live app on Hugging Face](https://huggingface.co/spaces/mldscz/pii_detect_qwen_qlora)** · [Hosted setup and measured behavior](docs/zerogpu_deployment.md)

[Open the training notebook in Colab](https://colab.research.google.com/github/charliezuo/pii-detect-qwen3-qlora/blob/main/notebooks/01_train_and_evaluate.ipynb) · [Training](docs/training.md) · [Evaluation](docs/evaluation.md) · [Model card](docs/model_card.md)

## Demo cautions

- **Use synthetic examples.** Do not submit real personal, sensitive or confidential information. Hosted inputs are processed on Hugging Face infrastructure.
- **Review every result.** The model can miss PII and produce false positives. Empty detections or valid JSON do not establish that text is free of PII; even a redacted result may still contain sensitive information. Use this as a research demo, not as an automatic privacy safeguard.
- **Known failures remain.** Qwen has weak address recall and embedded-instruction failures. Ettin missed a SIN near the end of an authored 5 KB probe despite complete token coverage. See [Qwen failure analysis](docs/evaluation.md) and [Ettin deployment checks](docs/ettin_deployment.md#hosted-deployment-smoke).
- **Detection is not verification.** The app does not establish whether a SIN or licence number is valid, an address exists, or an email is trustworthy or free of phishing risk.
- **Free-host latency varies.** Ettin serves CPU requests without GPU allocation. Its warm short smoke requests took about 0.4 seconds end to end; cold loading takes longer. Qwen still uses ZeroGPU queues/allocation/quotas. These are diagnostic observations, not production latency guarantees. [Ettin timings](docs/ettin_deployment.md#hosted-deployment-smoke) · [Qwen timings](docs/zerogpu_deployment.md#observed-hosted-smoke-results).
- **Keep benchmark scope clear.** Qwen scores below come from CPU Q8 evaluation; its live comparison uses BF16 GPU inference. Ettin selection scores use cached Colab GPU predictions plus policy. The deployed CPU pipeline has authored smoke checks, not a full matched CPU benchmark or production load test.

## Current status

- v2 QLoRA training completed on a Tesla T4: **370 optimizer steps, two epochs, 50.6 minutes**, peak allocated GPU memory **4.12 GiB**.
- The downloaded training folder contained **46/240 development generations**. Those partial results are labeled as partial; the folder does not establish why the remaining files were missing.
- A separate local CPU evaluation completed **all 360 frozen test messages plus 20 authored challenge cases** using the saved adapter.
- The **Gradio ZeroGPU app is deployed on Hugging Face**, with the adapter stored in a private model repository. See [hosted setup and smoke results](docs/zerogpu_deployment.md). A separate [local CPU app](docs/huggingface_deployment.md) remains available.
- **Ettin CPU + the approved SIN policy is deployed as the default detector.** Qwen remains a ZeroGPU comparison. The trained files are verified and stored privately; the CPU worker is isolated from the GPU process. [Export notebook](notebooks/05_export_ettin_deployment.ipynb) · [deployment guide](docs/ettin_deployment.md).

## Measured Qwen v2 results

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

## Ettin encoder experiment

The **[Ettin v2 Colab notebook](notebooks/03_ettin_v2_finetuning.ipynb)** fully fine-tunes Ettin-68M as a five-entity token classifier. It fixes v1 fixture coverage, adds long-message training, reports SIN metrics by format, and reserves a separate final holdout that stays closed by default. Start with its 30-step smoke run. [V2 training/evaluation guide](docs/ettin_v2_training.md).

The completed Ettin v1 `run_1` reached **93.5% F1 on 400 HF messages**, but generated Canadian SIN recall was **27.5%**. Its generator had no compact training SINs and only four generated training names. [Preserved v1 notebook](notebooks/02_ettin_full_finetuning.ipynb) · [v1 guide](docs/ettin_training.md).

V2 `run_2` completed in **21.3 minutes on T4**, reaching **94.0% HF selection F1**, **91.6% Canadian-short F1** and **96.7% generated-long F1**. Canadian-short SIN recall reached **95.7%**, with **72.6% precision** and **29/90 clean-message false alarms**. The 868-example final holdout remains closed. Sets differ across versions; these are not matched architecture comparisons.

The completed **[Canadian precision notebook](notebooks/04_ettin_canadian_precision.ipynb)** selected the original run_2 weights plus `assemble_negative_context`; calibration did not update weights. On the inspected generated short selection, precision improved to **98.89%**, recall to **99.07%**, and clean-message false alarms fell from **29/90 to 0/90**. Five of 270 PII-containing messages still leaked some PII. These are cached GPU predictions plus policy, not CPU deployment measurements or real-world guarantees. [Precision guide](docs/ettin_canadian_precision.md) · [deployment evidence](reports/ettin/deployment_selection_report.json).

The deployed app makes this policy mandatory for Ettin, preserves native occurrence offsets, and withholds redacted output for unresolved SIN review. Export the complete private weights using [notebook 05](notebooks/05_export_ettin_deployment.ipynb) in a Colab CPU runtime. [Deployment steps and limits](docs/ettin_deployment.md). The 868-message final holdout remains reserved.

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

The interface includes generated examples, highlighted entities, exact spans, redacted text, raw-output inspection, and evaluation/model-detail tabs. The combined app defaults to Ettin on CPU when configured and offers Qwen as a comparison. Qwen uses the evaluated Q8/F32 GGUF setup locally and BF16/PEFT in the hosted ZeroGPU app. Qwen retains its fixed prompt and strict parser; Ettin uses native offsets and its fixed SIN policy. Missing model configuration disables the affected detector.

To run the local CPU interface:

```bash
python -m pip install -r requirements-app.txt
python app.py
```

Use a separate app environment from the training dependencies. Configure verified local assets for live inference, or publish to a protected CPU Docker Space. Without adapter configuration, live detection is disabled and the evaluation remains available. [Full setup, privacy behavior and deployment instructions](docs/huggingface_deployment.md).

For native Ettin, use **`requirements-ettin-app.txt`** and `PII_ETTIN_LOCAL_DIR` instead. [Ettin local setup](docs/ettin_deployment.md#run-locally).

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
