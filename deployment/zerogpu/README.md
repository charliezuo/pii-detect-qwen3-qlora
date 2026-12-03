---
title: PII Lab - Ettin and Qwen
emoji: 🔎
colorFrom: green
colorTo: indigo
sdk: gradio
sdk_version: 6.32.0
python_version: '3.12'
app_file: app.py
pinned: false
short_description: English PII with Ettin CPU plus SIN policy and Qwen ZeroGPU
---

# PII Lab

English PII extraction for PERSON, EMAIL, ADDRESS, Canadian SIN and DRIVER_LICENSE.
The default detector uses the verified Ettin-68M run_2 checkpoint on CPU with the approved SIN
span-assembly/context policy. The original Qwen/Qwen3-1.7B BF16 + private PEFT adapter remains
available on ZeroGPU. No training data or model weights are published in this Space repository.

Research demo: use generated examples, inspect exact spans and review every redaction.
Empty detections do not certify that text is free of PII. Unresolved Ettin SIN candidates are
flagged for review and receive no redacted copy. The Qwen comparison retains its known
address-recall and embedded-instruction weaknesses. This app does not verify identities, address existence,
identifier validity or phishing risk.

The Evaluation tab labels separate Ettin GPU-selection-plus-policy evidence and the earlier
Qwen CPU Q8 benchmark. They are not full deployment CPU accuracy or controlled head-to-head results.
The final Ettin holdout remains reserved. GPU queues/quotas apply to Qwen requests; Ettin uses CPU.

Owner configuration: retain ZeroGPU hardware; set `PII_ADAPTER_REPO_ID` and its immutable
`PII_ADAPTER_REVISION` as Space variables, plus `HF_TOKEN` as a secret with read access
to that private adapter repository only. Do not grant the runtime write access.
Also set `PII_ETTIN_REPO_ID` and its immutable `PII_ETTIN_REVISION`; Ettin files live under `ettin/`
in the same private project artifact repo, so the existing read-only runtime token can be retained.
Missing configuration disables the affected detector; no simulated predictions are substituted.

Messages/results are not written to files or model logs. Display/session processing uses memory;
Hugging Face and Gradio handle operational metadata. Example prediction caching and run history are disabled.

[Public source, training and evaluation documentation](https://github.com/charliezuo/pii-detect-qwen3-qlora).
Applicable dataset/model terms are documented there; this app does not grant additional artifact rights.
