# Deploy the Gradio app to ZeroGPU

Target Space: [mldscz/pii_detect_qwen_qlora](https://huggingface.co/spaces/mldscz/pii_detect_qwen_qlora).
The owner created it with the Gradio SDK and ZeroGPU hardware. Retain that hardware;
this deployment does not purchase PRO, paid GPUs or credits.

## What changes

The local CPU app remains available. The Space has a separate entrypoint and dependency
set: `deployment/zerogpu/app.py` and `requirements-zerogpu.txt`. The publisher maps these
to the Space's root `app.py` and `requirements.txt`.

The Space downloads the same immutable Qwen3-1.7B model revision and the original
`adapter_model.safetensors`. The base runs in BF16, with PEFT LoRA, on ZeroGPU. This
differs from both the Colab NF4 and local CPU Q8 runtimes. The original entity policy,
non-thinking prompt, greedy decoding, 512 output-token budget and strict parser are
retained. The app's 5,120-byte and 4,096-token context bounds still reject overflow
without truncation. No grammar, response repair or automatic confidence score is added.

Following the [official ZeroGPU instructions](https://huggingface.co/docs/hub/spaces-zerogpu),
`spaces` is imported before PyTorch, and model placement on CUDA happens at module
startup using ZeroGPU's emulation. Only generation is inside `@spaces.GPU(duration=60)`.
Input validation/tokenization precede allocation; request-local KV caches are not reused.
Shared GPU queues, startup, daily quotas and network time affect end-to-end latency.

The host pins `spaces==0.52.1`; the app dependency matches that platform pin. Private
adapter files use bounded HTTPS GETs to their immutable revision and are verified
against the original SHA-256 values before an atomic cache update. This avoids a
hosted redirect path that loses the Hub client's expected HEAD metadata. The Hub
client still handles the public base/tokenizer downloads. Adapter safetensors are
read on CPU before module-level CUDA placement because direct safetensors CUDA I/O
bypasses ZeroGPU startup emulation. PEFT adapter-key checking is strict, so a mismatch
fails startup instead of silently serving the base model.

The Evaluation tab labels its measurements as the existing **CPU Q8** benchmark.
It does not claim those scores apply to the GPU backend. Hosted checks must record
actual behavior and speed before reporting a GPU result.

## Keep the adapter private

The public Space and GitHub contain source, configuration and aggregate evidence only.
The original adapter/config are SHA-256 checked and uploaded separately to the private
model repository `mldscz/qwen3-pii-v2-adapter`. Only those two verified model files, a
short model card and a project marker are included. Training records, tokenizer copies,
checkpoint folders and `training_args.bin` are excluded.

The Space receives two non-secret variables, `PII_ADAPTER_REPO_ID` and the immutable
`PII_ADAPTER_REVISION`. The owner must add `HF_TOKEN` as a Space **secret**, using a
fine-grained token with read access to this private model repository only. The publisher
never copies its deployment login credential into the Space and never grants runtime
write access. Do not paste tokens into chat or put them in source/configuration.

The Hub cache is blocked from Gradio file serving. Input/output text is not written
to files, model logs, prediction caches or run history. Display/session and runtime
memory are still necessary; immediate memory zeroization is not promised. Hosting
services handle operational metadata.

## Prepare, review and publish

Authenticate the Hugging Face CLI using its normal browser login on the intended owner
account. Then inspect a dry run (the default) before adding `--publish`:

```bash
python scripts/publish_zerogpu.py --space mldscz/pii_detect_qwen_qlora --adapter-repo mldscz/qwen3-pii-v2-adapter --adapter-dir /path/to/original/adapter
```

`--prepare-dir /path/to/review-bundle` optionally writes two clearly separated folders:
`public-space` and `PRIVATE-adapter`. Never upload the private folder to the public Space
or GitHub. `--publish` verifies owner identity and existing ZeroGPU hardware, refuses
unrelated repository contents, creates only a private model repository if needed,
rechecks privacy before weight upload, and guards commits against a moved parent.
It does not change existing repository visibility, hardware or billing settings.

After publishing, add the read-only `HF_TOKEN` secret through Space Settings. The Space
starts in evaluation-only mode if configuration is missing, with live Analyze disabled.
Once configured, wait for the base/adapter load and the Space's Running status.

## Checks and hosted evaluation

```bash
python scripts/check_project.py
python scripts/smoke_gradio.py
python scripts/smoke_zerogpu_dependencies.py
python scripts/smoke_zerogpu_space.py
```

The first command is dependency-free. The ordinary Gradio smoke uses a fixture engine.
The dependency smoke uses a tiny random Qwen3/PEFT CPU fixture to verify installed
library compatibility; it does not load the trained model or establish PII accuracy.
The staged startup smoke checks missing-credential behavior without requesting a GPU.

Finally use generated messages through the real hosted `/detect` endpoint: an email,
a clean message and the known repeated-SIN/trailing-instruction challenge. Inspect
exact offsets, all repeated spans, schema validity, truncation and redaction behavior.
Keep misses as misses. Record generation time and end-to-end request time separately;
identify startup/queue effects. A few smoke cases do not replace the frozen benchmark.

Applicable dataset/model terms remain in [third-party notices](../THIRD_PARTY_NOTICES.md).
Private packaging does not grant additional artifact or serving rights.

## Observed hosted smoke results

The deployed Space completed eight generated diagnostic cases on BF16 ZeroGPU.
The first successful observed request took **20.283 seconds end to end**. The next
seven took **1.318–1.993 seconds** (median **1.525 seconds**); median GPU generation
time across all eight was **0.625 seconds**. Queue/network/worker startup overhead
was not individually instrumented. These are small-message measurements, not a
5 KB, concurrency or production load benchmark. An earlier request returned a
generic unavailable result before a restart; its cause was not classified and it
is outside this eight-case run.

Positive fixtures covered all five labels, including repeated email and SIN spans.
The clean fixture produced an empty result. The paired trailing-instruction SIN
case missed both occurrences despite valid JSON; no automatically cleared text
was provided. These examples do not establish general precision/recall or replace
the frozen CPU benchmark. [Aggregate hosted evidence](../reports/zerogpu_smoke_report.json)
contains case outcomes and timings without messages, raw predictions or credentials.

Separate input-boundary checks rejected empty input, 5,121-byte input and token-context
overflow without producing a redacted copy. A single 5,120-byte generated clean
message used 1,223 input tokens and took **0.671 seconds of GPU generation but
41.956 seconds end to end**. Even the empty-input rejection took 19.332 seconds
end to end in that run, despite no GPU inference. The app's queue, transport and
shared-host overhead were not separately measured. These observations show that
fast GPU computation does not establish predictable free-host response latency.
The large-message observation is included separately in the aggregate report;
it is not a repeated large-input benchmark.
