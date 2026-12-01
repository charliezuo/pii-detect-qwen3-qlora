---
title: PII Lab - Qwen3 QLoRA
emoji: 🔎
colorFrom: green
colorTo: indigo
sdk: gradio
sdk_version: 6.32.0
python_version: '3.12'
app_file: app.py
pinned: false
short_description: English PII extraction with the Qwen3 PII v2 adapter
---

# PII Lab

English PII extraction for PERSON, EMAIL, ADDRESS, Canadian SIN and DRIVER_LICENSE.
The Gradio app uses a pinned Qwen/Qwen3-1.7B BF16 base and the original private PEFT adapter on ZeroGPU.
No training data or adapter weights are published in this Space repository.

Research demo: use generated examples, inspect exact spans and review every redaction.
Empty detections do not certify that text is free of PII. The model has known address-recall
and embedded-instruction weaknesses. This app does not verify identities, address existence,
identifier validity or phishing risk.

The Evaluation tab contains the earlier **CPU Q8** benchmark, not a BF16 GPU benchmark.
GPU allocation/queues and daily quotas affect response time.

Owner configuration: retain ZeroGPU hardware; set `PII_ADAPTER_REPO_ID` and its immutable
`PII_ADAPTER_REVISION` as Space variables, plus `HF_TOKEN` as a secret with read access
to that private adapter repository only. Do not grant the runtime write access.
Missing configuration disables live inference; no simulated predictions are substituted.

Messages/results are not written to files or model logs. Display/session processing uses memory;
Hugging Face and Gradio handle operational metadata. Example prediction caching and run history are disabled.

[Public source, training and evaluation documentation](https://github.com/charliezuo/pii-detect-qwen3-qlora).
Applicable dataset/model terms are documented there; this app does not grant additional artifact rights.
