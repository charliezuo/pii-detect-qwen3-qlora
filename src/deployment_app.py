"""Gradio deployment UI with native Ettin spans and the original Qwen comparison."""
import json
from pathlib import Path
import time

from app_backend import BackendError
from app_presenter import EXAMPLES,InputError,present,validate_input
from gradio_app import COLORS,CSS,launch_options,percent

PROJECT=Path(__file__).resolve().parents[1]
MODEL_LABELS={'ettin':'Ettin-68M + SIN policy · CPU','qwen':'Qwen3-1.7B QLoRA'}
SUITE_NAMES={'hf_english':'HF English selection','synthetic_canadian_v2':'Canadian generated short selection',
    'synthetic_long_v2':'Canadian generated long selection','inspected_v1_regression':'Inspected regression checks',
    'hf_test':'HF English','canadian_synthetic_test':'Canadian generated','authored_challenge':'Authored challenge'}


def evidence():
    ettin=json.loads((PROJECT/'reports/ettin/deployment_selection_report.json').read_text(encoding='utf-8'))
    qwen=json.loads((PROJECT/'reports/v2/cpu_tuned_report.json').read_text(encoding='utf-8'))
    return {'ettin':ettin['reports'],'qwen':qwen}


def evidence_rows(reports):
    return [[MODEL_LABELS[model],SUITE_NAMES[name],r['messages'],percent(r['entity_micro']['precision']),
             percent(r['entity_micro']['recall']),percent(r['entity_micro']['f1'])]
            for model,suites in reports.items() for name,r in suites.items()]


def analyze(text,model,engines):
    started=time.perf_counter()
    try:
        validate_input(text)
        engine=engines.get(model)
        if engine is None or not engine.configured:
            raise BackendError('This detector is not configured yet. Choose another detector or inspect the recorded evaluation.')
        result=present(text,engine.predict(text))
        result.details['request_seconds']=round(time.perf_counter()-started,3)
        return result.notice,result.segments,result.entities,result.redacted_text,result.raw,result.details
    except (InputError,BackendError) as error:
        return str(error),[],[],"","",{'status':'not_processed'}
    except Exception:
        return 'The detector could not complete this request. No redacted result is provided.',[],[],"","",{'status':'error'}


def private_paths(engines):
    return sorted({str(path) for engine in engines.values() for path in getattr(engine,'private_paths',[])})


def build_app(engines):
    import gradio as gr
    reports=evidence()
    choices=[(MODEL_LABELS[k],k) for k in engines]
    default='ettin' if engines['ettin'].configured else next((k for k,e in engines.items() if e.configured),'ettin')
    with gr.Blocks(analytics_enabled=False,title='PII Lab · Ettin + Qwen') as app:
        gr.HTML('''<header class="pii-header"><div class="pii-eyebrow">PII DETECTION EXPLORER</div>
        <h1>PII Lab</h1><p>Find sensitive spans in English messages with Ettin-68M and its SIN policy,
        or compare the Qwen3 QLoRA detector.</p><div class="pii-tags"><span>PERSON</span><span>EMAIL</span>
        <span>ADDRESS</span><span>CANADIAN SIN</span><span>DRIVER LICENCE</span></div></header>''')
        with gr.Tabs():
            with gr.Tab('Try the detector'):
                gr.Markdown('Research demo. Use synthetic examples. Review every result: detections and redactions can miss PII. This app does not save submitted messages or log their text.')
                model=gr.Dropdown(choices=choices,value=default,label='Detector')
                examples=gr.Dropdown(choices=list(EXAMPLES),value='Canadian payroll',label='Generated example')
                with gr.Row():
                    with gr.Column(scale=5):
                        message=gr.Textbox(value=EXAMPLES['Canadian payroll'],label='English message',lines=9,max_lines=14)
                        size=gr.Markdown(f"{len(EXAMPLES['Canadian payroll'].encode('utf-8')):,} / 5,120 bytes")
                        with gr.Row():
                            button=gr.Button('Analyze',variant='primary',interactive=engines[default].configured)
                            clear=gr.Button('Clear')
                        gr.Markdown('Ettin runs on CPU. Qwen uses its configured backend. First requests can take longer while loading. Detection does not verify identities, addresses, number validity or phishing risk.')
                    with gr.Column(scale=7):
                        status=gr.Markdown('Choose a detector and select **Analyze**.',elem_id='request-status')
                        highlight=gr.HighlightedText(label='Detected spans',show_legend=True,color_map=COLORS,
                            show_whitespaces=True,interactive=False)
                        entities=gr.Dataframe(headers=['Entity','Exact text','Start','End'],datatype=['str','str','number','number'],
                            type='array',interactive=False,value=[],label='Exact occurrence offsets',wrap=True,max_height=260)
                        redacted=gr.Textbox(label='Redacted copy · review before use',interactive=False,lines=4,
                            placeholder='No copy is provided for empty, invalid or unresolved-review results.')
                with gr.Accordion('Inspect extraction and pipeline details',open=False):
                    raw=gr.Code(label='Raw extraction before policy (native offsets or generated JSON)',language='json',interactive=False)
                    details=gr.JSON(label='Pipeline details')
                outputs=[status,highlight,entities,redacted,raw,details]
                def detect(value,detector=default,progress=gr.Progress(track_tqdm=False)):
                    progress(.05,desc='Running detector…')
                    result=analyze(value,detector,engines)
                    progress(1)
                    return result
                event=button.click(detect,inputs=[message,model],outputs=outputs,api_name='detect',
                    api_description='English five-entity PII detection. Review required; empty output is not an all-clear.',
                    concurrency_limit=1,concurrency_id='pii-models',trigger_mode='once')
                examples.change(lambda name:EXAMPLES.get(name,''),inputs=examples,outputs=message,queue=False,api_name=False)
                def changed(value):
                    try:
                        count=len(value.encode('utf-8'))
                    except (AttributeError,UnicodeEncodeError):
                        count=0
                    return f'{count:,} / 5,120 bytes','Message changed. Select **Analyze**.',[],[],"","",None
                message.change(changed,inputs=message,outputs=[size,*outputs],queue=False,api_name=False,cancels=[event])
                model.change(lambda key:(gr.update(interactive=engines[key].configured),
                    'Detector changed. Select **Analyze**.' if engines[key].configured else 'This detector is not configured.',
                    [],[],"","",None),inputs=model,outputs=[button,*outputs],queue=False,api_name=False,cancels=[event])
                clear.click(lambda:("",'Enter a message and select **Analyze**.',[],[],"","",None),
                    outputs=[message,*outputs],queue=False,api_name=False,cancels=[event])
            with gr.Tab('Evaluation'):
                gr.Markdown('## Recorded evidence\nEttin rows are cached Colab GPU predictions with the approved SIN policy on previously inspected selection suites. Qwen rows are the earlier CPU Q8 evaluation. Different corpora and backends prevent a controlled head-to-head comparison. These are not live scores for your message.')
                gr.Dataframe(value=evidence_rows(reports),headers=['Pipeline','Suite','Messages','Precision','Recall','F1'],
                    type='array',interactive=False,wrap=True,label='Separate recorded evaluations')
                gr.Markdown('The Ettin final holdout remains reserved. Perfect generated SIN/long-message scores do not establish real-world reliability. The HF Ettin suite still retained some PII in 30/320 positive messages and raised alarms on 7/80 clean messages.')
                evaluation_model=gr.Dropdown(choices=choices,value='ettin',label='Per-entity evidence')
                def per_entity(key):
                    return [[SUITE_NAMES[s],label,v['support'],percent(v['precision']),percent(v['recall']),percent(v['f1'])]
                        for s,r in reports[key].items() for label,v in r['per_entity'].items()]
                table=gr.Dataframe(value=per_entity('ettin'),headers=['Suite','Entity','Support','Precision','Recall','F1'],
                    type='array',interactive=False,wrap=True,label='Per-entity results')
                evaluation_model.change(per_entity,inputs=evaluation_model,outputs=table,queue=False,api_name=False)
            with gr.Tab('Model and policy'):
                gr.Markdown('\n\n'.join('**'+MODEL_LABELS[key]+'**: '+getattr(engine,'runtime_description','Backend not configured.')
                    for key,engine in engines.items()))
                gr.Markdown('''## Ettin deployment pipeline
**Model:** fully fine-tuned Ettin-68M run_2, selected checkpoint 800. **Backend:** FP32 CPU inference.
**SIN policy:** complete already-detected fragments supported by a full SIN candidate/context; suppress detections inside explicitly labelled out-of-scope references. No global shape filter or checksum rejection.

The policy is always applied for Ettin. Unresolved malformed SIN predictions are highlighted and marked for review; the app withholds a redacted copy. Valid empty output also provides no redacted copy and is not an all-clear result. Native character offsets preserve each occurrence separately.

Inputs are limited to 5,120 UTF-8 bytes. Overlapping 512-token windows cover every accepted token. A fresh tokenizer is used for each Ettin request; request text/predictions are not cached or written to disk. Model weights stay loaded. Gradio/hosting services process operational metadata.

## Qwen comparison
The existing Qwen3-1.7B QLoRA backend retains its fixed prompt and strict value parser. It masks every exact occurrence of a returned string. Its evaluation, output representation and failure modes differ from Ettin's.

Both are research detectors. The app does not verify real addresses, phishing risk, identities, or identifier authenticity. Model and dataset terms continue to apply.

[Source and documentation](https://github.com/charliezuo/pii-detect-qwen3-qlora)''')
        gr.Markdown('PII Lab · research demonstration · synthetic examples recommended',elem_id='app-footer')
    return app.queue(max_size=8,default_concurrency_limit=1,api_open=False)
