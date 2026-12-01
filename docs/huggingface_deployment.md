# Gradio on a CPU Hugging Face Space

The app uses one **protected Docker Space**: Gradio serves the interface on port 7860, and a child llama.cpp CPU server listens only on a private loopback port. The original Q8_0 base, F32 LoRA adapter, fixed non-thinking prompt and strict parser are retained. No training code runs in the app.

## Hosting and account requirements

Hugging Face currently requires a paid plan to create Docker/Gradio compute Spaces. Personal PRO is listed at $9/month; CPU Basic has no additional hourly hardware charge and provides 2 vCPUs / 16 GB RAM. Free hardware may sleep after inactivity. The app performs runtime downloads on a cold start; latency must be measured on the real host.

Protected visibility keeps the Hub source and adapter file private to the owner/collaborators while the running app is accessible through its public `.hf.space` URL. Public application source remains on GitHub. The publisher refuses to send the adapter to a public Space or to switch an existing repository's visibility. Applicable dataset/model terms are documented in [third-party notices](../THIRD_PARTY_NOTICES.md); this packaging choice does not grant additional artifact rights.

Official references: [Spaces visibility/account requirements](https://huggingface.co/docs/hub/spaces-overview), [hardware](https://huggingface.co/docs/hub/spaces-gpus), [Docker](https://huggingface.co/docs/hub/spaces-sdks-docker), [pricing](https://huggingface.co/pricing).

## App behavior

- Text only, up to 5,120 UTF-8 bytes; token/context overflow is rejected without truncation.
- Generated examples, highlighted spans, exact offsets, redacted output and optional raw response/details.
- Empty detection is explicitly not an all-clear result and does not produce an automatically cleared text copy.
- Invalid JSON/schema or exhausted generation budgets produce a review state without a redacted result.
- Evaluation and model-detail tabs show the recorded benchmark separately from current inference.
- One queued inference request at a time, eight queued requests maximum.

The app never writes input/output text to files, caches example predictions, or enables flagging/run history. Native model logs are disabled. No HTTP proxy is used for internal loopback requests. Each request gets a fresh tokenizer and the model slot is erased afterward; failure to erase closes the owned child process. Gradio's transient request processing and host operational metadata remain part of serving an app.

Slot erasure clears reusable KV context, not every allocation in memory. llama.cpp retains latest-request metadata in its process until overwritten or stopped; Gradio also holds displayed results in session memory. The native server is loopback-only and its slot endpoint is never exposed by the app. This is not a guarantee of immediate memory zeroization. The runtime requires a slot-action directory to enable memory erasure; the app never invokes save/restore and the integration check verifies that directory remains empty.

The prompt serializer was checked against **all 620 saved development/test/challenge prompt token-ID sequences**. The app uses the original tokenizer revision through `tokenizers==0.22.2`; it does not import Transformers/PyTorch. App dependencies are isolated from `requirements-train.txt` and the scientific modules remain unchanged.

## Run the interface locally

Use a separate Python 3.12 virtual environment:

```bash
python -m pip install -r requirements-app.txt
python app.py
```

Without model configuration, the app opens with live inference disabled and the evaluation available. It never substitutes simulated predictions.

For real local CPU inference, set these environment variables using paths to your existing verified files:

```text
LLAMA_SERVER_EXECUTABLE=/path/to/llama-server
PII_ADAPTER_LOCAL_PATH=/path/to/pii_v2_adapter.gguf
PII_BASE_LOCAL_PATH=/path/to/Qwen3-1.7B-Q8_0.gguf
PII_TOKENIZER_LOCAL_PATH=/path/to/tokenizer.json
PII_CACHE_DIR=/path/to/private/app-cache
```

On Windows use the `.exe` binary and Windows paths. The app starts/stops its own process, validates hashes, and loads weights lazily. Base/tokenizer local paths are optional: pinned public files are downloaded when absent. Do not put adapter weights inside the public GitHub checkout.

## Local launcher

For a local launch with existing assets and no model downloads, use:

```bash
python scripts/run_local.py --llama-server /path/to/llama-server --base /path/to/Qwen3-1.7B-Q8_0.gguf --adapter /path/to/pii_v2_adapter.gguf --tokenizer /path/to/tokenizer.json --cache /path/to/private/app-cache
```

This launcher binds only to `127.0.0.1`; it does not enable a public Gradio share link. Stop the foreground process with Ctrl+C. The local app requires no Hugging Face subscription or API token when all assets are provided.

## Checks

```bash
python scripts/check_project.py
python scripts/smoke_gradio.py
python scripts/smoke_real_model.py --output runs/app-validation.json
```

The first command is offline and dependency-free. The second runs the real Gradio HTTP/queue layer with a test-only fixture engine. The third requires real local model assets and records actual generated-fixture results, including known model failures, without raw messages or predictions. It does not replace the frozen v2 benchmark.

GitHub Actions also builds the Docker image, checks the native binary, and checks the source-only app with live inference disabled. That image check does not assert successful real-weight inference in Linux; the final hosted smoke test is required.

## Publish to Hugging Face

1. Enable PRO on the intended personal account if it is not already active. This purchase is performed by the account owner.
2. Authenticate the Hugging Face CLI in your own terminal with `hf auth login`. Use the account's normal scoped write access; do not paste a token into chat, source code or GitHub.
3. Inspect the exact payload before publishing:

```bash
python scripts/publish_space.py --owner YOUR_HF_USERNAME --adapter /path/to/pii_v2_adapter.gguf
```

4. Add `--publish` to create/update the protected CPU Basic Docker Space. The adapter is uploaded directly from its private location and is never copied into GitHub. The publisher uses normal local authentication; no credential is copied into the running image or Space secrets.
5. Wait for the Space build, open the public embed URL reported by its runtime, then test generated positive, negative and embedded-instruction messages. Inspect schema status, offsets, redaction and actual latency. The known embedded-instruction miss must remain visible rather than being presented as a fixed behavior.

The image build pins the llama.cpp source archive by SHA-256 and builds portable CPU variants. The public source-only build contains no adapter; the protected Space commit adds it under `deployment/model/`, and Docker copies it into `/opt/models/`. That directory is blocked from Gradio file serving.

The uploader preserves unrelated repositories, requires the authenticated user to match the requested owner, checks protected visibility immediately before upload, and refuses non-basic requested hardware. It never purchases PRO or upgrades hardware.
