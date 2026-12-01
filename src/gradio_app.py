"""Gradio interface: generated examples, strict detection results and measured evidence."""
import json
from pathlib import Path
import time

from app_backend import BackendError
from app_presenter import EXAMPLES, InputError, present, validate_input

PROJECT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/charliezuo/pii-detect-qwen3-qlora"
COLORS = {"PERSON": "#b8dfff", "EMAIL": "#b5eed8", "ADDRESS": "#ffe1ac",
          "SIN": "#ffc2cd", "DRIVER_LICENSE": "#ddccff"}
CSS = """
.gradio-container {max-width:1160px !important; margin:auto; font-family:system-ui,sans-serif;}
.pii-header {padding:24px 4px 20px; border-bottom:1px solid #dbe4e9; margin-bottom:12px;}
.pii-eyebrow {font-size:12px; letter-spacing:.16em; text-transform:uppercase; color:#087d70; font-weight:700;}
.pii-header h1 {font-size:36px; letter-spacing:-.04em; color:#142d42; margin:4px 0 8px;}
.pii-header p {color:#506579; max-width:760px; line-height:1.55;}
.pii-tags {display:flex; gap:7px; flex-wrap:wrap; padding-top:8px;}
.pii-tags span {border:1px solid #d4e2e8; border-radius:20px; padding:4px 10px; font-size:11px; color:#294c5e;}
#request-status {border-left:3px solid #19a58b; padding:10px 14px; background:#f0faf7; border-radius:6px; min-height:42px;}
#app-footer {font-size:12px; color:#687e8c; padding-top:15px;}
"""


def percent(value):
    return "—" if value is None else f"{value * 100:.1f}%"


def report_rows(reports):
    names = {"hf_test": "HF English", "canadian_synthetic_test": "Canadian generated", "authored_challenge": "Authored challenge"}
    return [[names[name], r["messages"], percent(r["entity_micro"]["precision"]), percent(r["entity_micro"]["recall"]),
             percent(r["entity_micro"]["f1"]), percent(r["valid_schema_rate"])] for name, r in reports.items()]


def entity_rows(reports, suite):
    return [[label, m["support"], percent(m["precision"]), percent(m["recall"]), percent(m["f1"])]
            for label, m in reports[suite]["per_entity"].items()]


def analyze_message(text, engine):
    """Return UI values without printing, caching or persisting input/output text."""
    started = time.perf_counter()
    try:
        validate_input(text)
        if not engine.configured:
            raise BackendError("Live inference is not configured. You can explore the completed results in the Evaluation tab.")
        result = present(text, engine.predict(text))
        result.details["request_seconds"] = round(time.perf_counter() - started, 2)
        return (result.notice, result.segments, result.entities, result.redacted_text, result.raw, result.details)
    except (InputError, BackendError) as error:
        return (str(error), [], [], "", "", {"status": "not_processed"})
    except Exception:
        return ("The detector could not complete this request. Please try again later.", [], [], "", "", {"status": "error"})


def build_app(engine):
    import gradio as gr
    reports = json.loads((PROJECT / "reports/v2/cpu_tuned_report.json").read_text(encoding="utf-8"))
    runtime_description = getattr(engine, "runtime_description", "Q8_0 GGUF base + F32 LoRA, llama.cpp b12855, CPU.")
    evidence_notice = getattr(engine, "evidence_notice", "CPU Q8 and the original Colab NF4 backend are different. The app retains the evaluated weights and prompt, but it clears request context and does not reuse user prompts; hosted timings may differ.")
    with gr.Blocks(analytics_enabled=False, title="PII Lab · Qwen3") as app:
        gr.HTML('''<header class="pii-header"><div class="pii-eyebrow">POST-TRAINING EXPLORER</div>
          <h1>PII Lab</h1><p>Find sensitive entities in English messages with a Qwen3-1.7B QLoRA adapter.
          Explore what it detects, inspect its output, and see where it fails.</p>
          <div class="pii-tags"><span>PERSON</span><span>EMAIL</span><span>ADDRESS</span><span>CANADIAN SIN</span><span>DRIVER LICENCE</span></div></header>''')
        with gr.Tabs():
            with gr.Tab("Try the detector"):
                gr.Markdown("Research demo. Use generated examples and review every result. Your message is processed on this app's host; this app does not save submitted text or log it.")
                initial = ("Choose an example or edit the message, then select **Analyze**. The first request may take longer while the model loads."
                           if engine.configured else "Live inference is not configured yet. The **Evaluation** tab contains the completed v2 results.")
                with gr.Row():
                    with gr.Column(scale=5):
                        examples = gr.Dropdown(choices=list(EXAMPLES), value="Name and email", label="Generated example")
                        message = gr.Textbox(value=EXAMPLES["Name and email"], label="English message", lines=9, max_lines=14,
                                             placeholder="Enter a short English message…")
                        size = gr.Markdown(f"{len(EXAMPLES['Name and email'].encode('utf-8')):,} / 5,120 bytes")
                        with gr.Row():
                            analyze = gr.Button("Analyze", variant="primary", interactive=engine.configured)
                            clear = gr.Button("Clear")
                        gr.Markdown("This model detects text spans. It does not verify identities, number validity, real addresses, or whether an email is phishing.")
                    with gr.Column(scale=7):
                        status = gr.Markdown(initial, elem_id="request-status")
                        highlights = gr.HighlightedText(label="Analyzed message", show_legend=True, color_map=COLORS,
                                                       show_whitespaces=True, interactive=False)
                        entities = gr.Dataframe(headers=["Entity", "Exact text", "Start", "End"],
                            datatype=["str", "str", "number", "number"], type="array", interactive=False,
                            value=[], label="Detected spans", wrap=True, max_height=260)
                        redacted = gr.Textbox(label="Redacted text · review before use", interactive=False, lines=4,
                                             placeholder="A result appears here when entity extraction succeeds.")
                with gr.Accordion("Inspect the model response", open=False):
                    raw = gr.Code(label="Raw model output", language="json", interactive=False)
                    details = gr.JSON(label="Result details")
                outputs = [status, highlights, entities, redacted, raw, details]

                def detect(value, progress=gr.Progress(track_tqdm=False)):
                    progress(0.05, desc="Running the detector…")
                    result = analyze_message(value, engine)
                    progress(1.0)
                    return result

                event = analyze.click(detect, inputs=message, outputs=outputs, api_name="detect",
                    api_description="Extract English PII using the Qwen3 PII v2 adapter. Research output; detection may miss PII.",
                    concurrency_limit=1, concurrency_id="cpu-model", trigger_mode="once")
                examples.change(lambda name: EXAMPLES.get(name, ""), inputs=examples, outputs=message, queue=False, api_name=False)

                def input_changed(value):
                    try:
                        count = len(value.encode("utf-8"))
                    except (AttributeError, UnicodeEncodeError):
                        count = 0
                    return (f"{count:,} / 5,120 bytes", "Message changed. Select **Analyze** to inspect this version.", [], [], "", "", None)

                message.change(input_changed, inputs=message, outputs=[size, *outputs], queue=False,
                               api_name=False, cancels=[event])
                clear.click(lambda: ("", initial, [], [], "", "", None), outputs=[message, *outputs],
                            queue=False, api_name=False, cancels=[event])
            with gr.Tab("Evaluation"):
                gr.Markdown("## Measured v2 behavior\nRaw outputs, strict exact-label-and-span scoring. These measurements come from the completed CPU evaluation; they are not live scores for your message.")
                gr.Dataframe(value=report_rows(reports), headers=["Suite", "Messages", "Precision", "Recall", "F1", "Valid schema"],
                             type="array", interactive=False, wrap=True, label="Frozen test and challenge results")
                suite_choice = gr.Dropdown(choices=[("HF English", "hf_test"), ("Canadian generated", "canadian_synthetic_test"),
                    ("Authored challenge", "authored_challenge")], value="hf_test", label="Per-entity evidence")
                per_entity = gr.Dataframe(value=entity_rows(reports, "hf_test"), headers=["Entity", "Gold support", "Precision", "Recall", "F1"],
                                         type="array", interactive=False, wrap=True, label="Exact entity scores")
                suite_choice.change(lambda suite: entity_rows(reports, suite), inputs=suite_choice, outputs=per_entity,
                                    queue=False, api_name=False)
                gr.Markdown("""### What the headline scores miss
- **Address coverage:** HF address recall was 34.6%; 12 of 200 HF outputs failed strict validation.
- **Embedded instructions:** all 20 generated messages ending with an instruction to return no entities missed their SINs, despite valid JSON.
- **Limited Canadian evidence:** 160 generated messages use eight template families; they do not establish performance on real Canadian communications.

[Full evaluation and failure analysis](https://github.com/charliezuo/pii-detect-qwen3-qlora/blob/main/docs/evaluation.md)""")
                gr.Markdown(evidence_notice)
            with gr.Tab("Model details"):
                gr.Markdown("""## Qwen3 PII v2
**Base:** Qwen/Qwen3-1.7B. **Training:** QLoRA, rank 8, two epochs, 370 optimizer steps.
""")
                gr.Markdown("**App inference:** " + runtime_description)
                gr.Markdown("""

The model returns exact text values and entity labels. A strict parser locates every occurrence, including repeated values. Invalid or incomplete outputs receive a review state. Empty detections do not certify that text is clear of PII, and no calibrated confidence score is available.

Input is limited to 5 KB of UTF-8 text and the model context budget. No truncation or output repair is applied. The app processes one model request at a time. It does not save submitted messages, cache example predictions, enable flagging/run history, or log model requests. Temporary processing in memory is necessary; hosting services still handle operational metadata.

Raw HF records, model weights and credentials are excluded from the public GitHub source. Applicable dataset/model terms are documented in the repository.

[Training notebook](https://github.com/charliezuo/pii-detect-qwen3-qlora/blob/main/notebooks/01_train_and_evaluate.ipynb) · [Model card](https://github.com/charliezuo/pii-detect-qwen3-qlora/blob/main/docs/model_card.md) · [Source and documentation](https://github.com/charliezuo/pii-detect-qwen3-qlora)""")
        gr.Markdown("Qwen3 PII v2 · research demonstration · generated examples recommended", elem_id="app-footer")
    return app.queue(max_size=8, default_concurrency_limit=1, api_open=False)


def launch_options():
    import gradio as gr
    return {"theme": gr.themes.Soft(primary_hue="teal", secondary_hue="blue", neutral_hue="slate", font=["Arial", "sans-serif"]),
            "css": CSS, "show_error": False, "quiet": True, "footer_links": [], "run_history": False,
            "enable_monitoring": False, "max_threads": 4, "max_file_size": "1kb"}
