# Ettin-68M with the approved SIN policy

The deployed application runs fully fine-tuned **Ettin-68M run_2, checkpoint 800**, with the development-selected `assemble_negative_context` policy. This calibration changed decoding, not weights. Ettin runs in FP32 in a separate CPU worker and is the default detector on the live Space. Process isolation prevents CPU model loading from disrupting ZeroGPU CUDA initialization in the web process. The existing Qwen3 QLoRA detector remains available for comparison through ZeroGPU.

**Deployment status:** deployed and checked on 2026-12-03 at [the live Space](https://huggingface.co/spaces/mldscz/pii_detect_qwen_qlora). The complete Drive bundle passed every approved hash; private weights are pinned at `6c0f9d25aabe3342291bfada3630bfedda153265`. Tested Space source: `c772588a0321dc6d672a7bd922a47d3a50978e53`. The existing hardware, Qwen adapter revision and token scope were retained. No training was rerun.

## What the app applies

- Decode BIO token labels using the original overlapping-window pipeline. Native character offsets identify individual occurrences; returned strings are not expanded to every matching substring.
- Complete already-predicted SIN fragments when supported by a full candidate and its context. Suppress predictions inside explicitly labelled out-of-scope reference fields. The policy does not globally reject numbers by shape or checksum.
- Retain unresolved malformed SIN predictions for review, and withhold the redacted copy. Valid empty detections also provide no redacted copy and are never an all-clear signal.
- Reject input over 5,120 UTF-8 bytes before model loading. Overlapping 512-token windows with stride 128 cover every accepted token. Average overlapping logits before decoding, as in training evaluation.
- Keep model weights loaded, but create a fresh tokenizer per request. Application code does not save messages or predictions. Gradio and the host process request/operational metadata; use synthetic data in the public demo.

The policy is fixed for Ettin, not an optional UI switch. It remains a research detector, with no address, identity or phishing verification.

## Export the Drive-only model

1. Upload [notebook 05](../notebooks/05_export_ettin_deployment.ipynb) to Colab and select a **CPU runtime**.
2. Run both code cells and authorize Drive mounting. The default source is `/content/drive/MyDrive/pii_ettin_v2_runs/run_2/model`; adjust `SOURCE` if necessary.
3. The notebook verifies all six inference artifacts against the approved run_2 hashes, attaches the approved policy and manifest, and downloads `ettin_run2_policy_deployment.zip`.
4. Keep that ZIP private and outside the public source directory. It is the remaining input needed for publication. If a hash fails, inspect the source folder; do not bypass verification or substitute a different checkpoint.

The export contains only model weights, model/tokenizer configuration, inference settings, decoder policy and a manifest. It excludes `training_args.bin`, optimizer state, training data, individual predictions and credentials. It performs no training, inference, final evaluation or Hugging Face upload.

## Verify and publish

The operator uses a separate deployment login. Never paste a token into a notebook, source file or chat. From a configured deployment environment:

```bash
python scripts/publish_ettin_deployment.py --bundle /private/ettin_run2_policy_deployment.zip --private-staging /private/staging
```

This verifies the ZIP and its per-file SHA-256 hashes; it performs no remote mutation. Add `--publish` only when the complete bundle has passed local loading and smoke checks.

The publisher checks ownership, project markers, a private artifact destination, and the existing Gradio ZeroGPU hardware. It appends artifacts under `ettin/` in the existing private `mldscz/qwen3-pii-v2-adapter` repository. It records the new immutable revision in Space variables `PII_ETTIN_REPO_ID` and `PII_ETTIN_REVISION`, then commits the public app source. The existing scoped read-only `HF_TOKEN` can read that prefix. It does not copy the deployment token, change hardware/visibility, or change the pinned Qwen revision.

Runtime downloads use the immutable revision, verify every file hash, and load safetensors locally without remote Python code. Private cache and local bundle directories are blocked from Gradio file serving. Public Space/GitHub payloads contain code, configuration and aggregate evidence only.

After publication, verify the actual hosted Ettin selection, short/long inputs, review behavior, file access restrictions and latency. Record the deployed commits and actual backend. Local engineering fixtures do not establish run_2 accuracy. Full CPU evaluation requires the approved model and private frozen selection inputs; the final holdout remains reserved.

## Run locally

Install `requirements-ettin-app.txt` in a separate environment. For CPU-only PyTorch wheels, install `torch==2.8.0` from the official CPU wheel index first. Then configure a verified extracted bundle outside the source tree:

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-ettin-app.txt
export PII_ETTIN_LOCAL_DIR=/private/staging/verified-ettin-model
python app.py
```

In PowerShell, set the variable with `$env:PII_ETTIN_LOCAL_DIR = 'D:/private/verified-ettin-model'`. The Qwen comparison is disabled unless its separate backend is configured. The original `requirements-app.txt` remains the Qwen llama.cpp setup.

## Evidence and limitations

Recorded results below use previously inspected selection suites and cached Colab GPU predictions followed by the approved policy. They are not a matched CPU deployment benchmark or an untouched final test.

| Suite | Messages | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| HF English selection | 400 | 92.23% | 95.92% | 94.04% |
| Generated Canadian short selection | 360 | 98.89% | 99.07% | 98.98% |

On the generated short selection, clean-message false alarms fell from 29/90 to 0/90. Five of 270 PII-containing messages still leaked some PII; 27 sensitive characters remained. SIN extraction was perfect on this generated selection, but development SIN precision/recall were approximately 93.5%/96.7%. The generated result does not establish real-world reliability.

HF selection still had leakage in 30/320 positive messages and false alarms in 7/80 clean messages. The 868-message final holdout remains reserved. See [aggregate deployment evidence](../reports/ettin/deployment_selection_report.json), [calibration procedure](ettin_canadian_precision.md), and [training guide](ettin_v2_training.md). Historical cached inference timing must not be described as current CPU or hosted latency.


## Hosted deployment smoke

The final isolated-worker deployment passed 11 authored synthetic CPU smoke cases plus separate review, byte-limit, anonymous-access and private-file checks. Qwen successfully extracted an email both **before and after** Ettin CPU inference. Private model/policy file-serving attempts returned HTTP 403. The four new worker-isolation tests bring the offline suite to **123 passing checks**.

| Observation | Measured result |
|---|---:|
| Warm short requests, median end to end | 0.407 s |
| Warm short requests, observed range | 0.380–0.423 s |
| First isolated-worker request observed after deployment | 4.855 s |
| Later first request in the UTF-8 verification batch | 6.790 s |
| Long-tail probe, 4,971 bytes / 869 tokens / two windows | 0.817 s |

The first uncached deployment request, before worker isolation, took 19.416 s. Cache/loading state and queue/network conditions differ across these observations. They are small sequential diagnostics, not a load test, percentile benchmark or latency guarantee.

**A material miss remains:** the long-tail probe returned no entities and missed its one SIN (11 sensitive characters), despite complete window coverage. The app withheld its redacted copy and did not call the text safe. Across the 11 intended UTF-8 authored cases, exact extraction counts were 14 TP, 0 FP and 1 FN; these inspected examples are not a representative quality estimate. A separate malformed six-digit SIN triggered review and withheld the redacted copy. No policy or weights were tuned using these probes.

The Windows CPU smoke uses Torch 2.11.0+cpu; hosted requirements pin Torch 2.8.0. These checks do not establish full deployment CPU accuracy on the frozen selection data. The **868-example final holdout remains reserved**.

[Hosted aggregate observations](../reports/ettin/deployment_hosted_smoke.json) · [Local trained-model smoke](../reports/ettin/deployment_cpu_smoke.json) · [CPU process integration](../reports/ettin/deployment_process_integration.json). These files contain aggregate diagnostics only; no submitted text or raw predictions.
