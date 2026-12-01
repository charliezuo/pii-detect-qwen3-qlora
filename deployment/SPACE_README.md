---
title: PII Lab - Qwen3 QLoRA
emoji: 🔎
colorFrom: teal
colorTo: blue
sdk: docker
app_port: 7860
python_version: '3.12'
short_description: English PII extraction and measured failure analysis
models:
  - Qwen/Qwen3-1.7B
datasets:
  - ai4privacy/pii-masking-300k
tags:
  - pii
  - qlora
  - gradio
---

# PII Lab

A Gradio research demo for English PERSON, EMAIL, ADDRESS, Canadian SIN, and DRIVER_LICENSE extraction using Qwen3-1.7B with a QLoRA adapter.

The app runs the evaluated Q8_0 base plus F32 LoRA through a private loopback llama.cpp CPU process. It verifies artifact hashes, retains the recorded prompt/strict parser, processes one model request at a time, and clears model context after each request. No user messages or predictions are saved to files or logged by the app.

Use generated examples and review every result. Detection has known misses, including messages with embedded instructions. Empty detections do not establish that text is free of PII. This is not identity, address, licence or phishing verification.

The Evaluation tab reports the completed v2 benchmark. Those results are separate from current hosted latency. Public source and training/evaluation documentation: [GitHub](https://github.com/charliezuo/pii-detect-qwen3-qlora).

This is a protected Space: the running app is public, while its Hub source and adapter file are visible only to the owner/collaborators. Application source is public on GitHub, without weights or credentials. Applicable model/dataset terms remain relevant; consult the repository's third-party notices before distribution or public serving.

Deploy on **CPU Basic**. The publisher verifies protected visibility before adding the adapter; the runtime reads the local `/opt/models/pii_v2_adapter.gguf` file. No Hub credential is needed inside the running app. Without the adapter, the app exposes the completed evaluation but disables live inference.
