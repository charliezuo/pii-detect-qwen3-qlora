"""Standalone development-calibration and optional continuation notebook for run_2."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import textwrap
import zlib

ROOT=Path(__file__).resolve().parents[1]


def build():
    cells=[]
    def add(kind,content,tags=()):
        source=textwrap.dedent(content).strip()+'\n'
        c={'cell_type':kind,'id':hashlib.sha256((str(len(cells))+source).encode()).hexdigest()[:12],
           'metadata':{'tags':list(tags)},'source':source.splitlines(keepends=True)}
        if kind=='code':
            c.update(outputs=[],execution_count=None)
        cells.append(c)
    md=lambda t:add('markdown',t)
    code=lambda t,tags=():add('code',t,tags)
    md('''
        # Ettin Canadian-short precision — run 2 calibration and optional continuation

        Improve SIN precision while tracking missed PII and unnecessary redaction. This notebook
        loads the **existing selected run_2 model (checkpoint 800)** from your private Drive folder.
        It does not restart training from the public backbone or overwrite run_2.

        **Start with MODE="calibrate" in a Colab CPU runtime.** It reuses verified cached row-level
        development predictions and requires no model inference or GPU training. It diagnoses false
        SIN shapes and tests conservative span assembly/explicit-reference rules on development only.

        Optional MODE="smoke" or "full" uses a T4 to continue full fine-tuning at a lower learning
        rate with new hard negatives, Canadian SIN positives and original training replay.
        A candidate is retained only when development precision improves under recall/leakage guards.
        Otherwise the original run_2 model and its selected development policy remain the result.

        The **868-example final holdout stays closed in every mode**. This notebook has no final
        inference stage. There are no measured precision improvements yet; running the notebook
        supplies that evidence. The public Qwen app is unaffected.
    ''')
    md('''
        ## 1. Configure a new precision experiment

        Calibrate mode requires the original private `run_2` folder, including `model/`,
        `prepared_data.json`, reports and `private_results/`. These were written by notebook 03.
        Do not upload raw predictions or messages publicly. Use a new RUN_NAME for each mode.

        Smoke performs 10 continuation updates; full performs 200. These are additional updates
        from run_2, not a new three-epoch backbone run. Both retain a baseline fallback.
    ''')
    code('''
        # @title Precision experiment configuration
        MODE = "calibrate"  # @param ["calibrate", "smoke", "full"]
        SOURCE_RUN_NAME = "run_2"  # @param {type:"string"}
        RUN_NAME = ""  # @param {type:"string"}
        DOWNLOAD_MODEL_ZIP = False  # @param {type:"boolean"}
        import time
        if MODE not in {"calibrate","smoke","full"}:
            raise ValueError("Choose calibrate, smoke or full")
        if not RUN_NAME:
            RUN_NAME="ettin_canada_precision_"+MODE+"_"+time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())
        for name in (SOURCE_RUN_NAME,RUN_NAME):
            if not name.replace("_", "").replace("-", "").isalnum():
                raise ValueError("Use letters, digits, underscores and hyphens in run names")
        CONFIG=dict(mode=MODE,run_name=RUN_NAME,source_run_name=SOURCE_RUN_NAME,seed=101903,
            max_length=512,stride=128,max_input_bytes=5120,inference_batch_size=4,
            learning_rate=5e-6,max_steps=10 if MODE=="smoke" else 200,
            eval_steps=5 if MODE=="smoke" else 25,targeted_count=96 if MODE=="smoke" else 864,
            hard_repeat_limit=32 if MODE=="smoke" else 128,
            replay_hf=64 if MODE=="smoke" else 768,replay_short=96 if MODE=="smoke" else 576,
            replay_long=54 if MODE=="smoke" else 108)
        print(CONFIG)
    ''',('configuration',))
    md('''
        ## 2. Install the pinned dependencies

        Use a fresh Colab **CPU** runtime for calibrate mode, or **T4 GPU** for continuation.
        Keep Colab's PyTorch >=2.6. Only this disposable Colab environment has optional
        audio/vision packages removed. No model/API credential is required; the model is in Drive.
    ''')
    packages=[line for line in (ROOT/'requirements-ettin.txt').read_text().splitlines() if line and not line.startswith('#')]
    code(textwrap.dedent('''
        import importlib.util
        import os
        import re
        import subprocess
        import sys
        if importlib.util.find_spec("google.colab") is None:
            raise RuntimeError("Run this installer only in a fresh Colab session")
        if "transformers" in sys.modules:
            raise RuntimeError("Restart the session before installing pinned packages")
        import torch
        if tuple(map(int,re.match(r"(\\d+)\\.(\\d+)",torch.__version__).groups())) < (2,6):
            raise RuntimeError("Use a current Colab image with PyTorch >=2.6")
        if MODE!="calibrate" and not torch.cuda.is_available():
            raise RuntimeError("Choose a T4 GPU for continuation training")
        os.environ.update(USE_TF="0",USE_FLAX="0",TOKENIZERS_PARALLELISM="false",WANDB_DISABLED="true")
        subprocess.check_call([sys.executable,"-m","pip","uninstall","-y","torchvision","torchaudio","librosa"])
    ''')+'\nsubprocess.check_call([sys.executable,"-m","pip","install","--disable-pip-version-check",*'+repr(packages)+'])')
    md('''
        ## 3. Restore embedded sources and mount Drive

        Embedded sources are checksum-verified and include the preserved v2 helpers plus the
        precision policy/runtime. No source messages, model weights or credentials are embedded.
    ''')
    paths=['src/pii_core.py','src/ettin_core.py','src/ettin_runtime.py','src/ettin_v2_fixtures.py',
           'src/ettin_v2_runtime.py','src/ettin_precision.py','src/ettin_precision_runtime.py',
           'configs/ettin_precision_reference.json']
    files={Path(p).name:(ROOT/p).read_text(encoding='utf-8') for p in paths}
    payload=base64.b85encode(zlib.compress(json.dumps(files).encode(),9)).decode()
    hashes={n:hashlib.sha256(t.encode()).hexdigest() for n,t in files.items()}
    code(textwrap.dedent('''
        import base64
        import hashlib
        import json
        from pathlib import Path
        import zlib
        SOURCE_ROOT=Path("/content/ettin_precision_source")
        SOURCE_ROOT.mkdir(exist_ok=True)
    ''')+f'\nEMBEDDED_SOURCE={payload!r}\nSOURCE_HASHES={hashes!r}\n'+textwrap.dedent('''
        sources=json.loads(zlib.decompress(base64.b85decode(EMBEDDED_SOURCE)))
        if set(sources)!=set(SOURCE_HASHES):
            raise RuntimeError("Embedded source inventory mismatch")
        for name,content in sources.items():
            if hashlib.sha256(content.encode()).hexdigest()!=SOURCE_HASHES[name]:
                raise RuntimeError("Source checksum mismatch")
            (SOURCE_ROOT/name).write_bytes(content.encode())
        if str(SOURCE_ROOT) not in sys.path:
            sys.path.insert(0,str(SOURCE_ROOT))
        REFERENCE=json.loads((SOURCE_ROOT/"ettin_precision_reference.json").read_text())
        from google.colab import drive
        drive.mount("/content/drive")
        SOURCE_RUN=Path("/content/drive/MyDrive/pii_ettin_v2_runs")/SOURCE_RUN_NAME
        RUN_ROOT=Path("/content/drive/MyDrive/pii_ettin_precision_runs")/RUN_NAME
    '''))
    cells[-1]['metadata']['jupyter']={'source_hidden':True}
    md('''
        ## 4. Verify run_2 artifacts and keep the final holdout closed

        The complete source model-file hashes, frozen-data hash and five v2 source hashes must
        match the uploaded run_2 summary. Source inference windows stay 512/128 with a 5,120-byte
        limit. A changed model or dataset is rejected instead of silently mixing experiments.

        New summaries contain only aggregate diagnostics. Individual error strings remain in your
        original/private run directories. Final membership is verified without any final predictions.
    ''')
    code('''
        from ettin_precision_runtime import (setup,load_model,baseline,training_data,continue_training,
            infer,choose_candidate,evaluate_selection,export_summary,json_read)
        DATA=setup(SOURCE_RUN,RUN_ROOT,CONFIG,REFERENCE,SOURCE_ROOT)
        TOKENIZER=None
        MODEL=None
        SOURCE_EVAL_MODEL=None
        if MODE!="calibrate":
            from transformers import AutoTokenizer
            TOKENIZER=AutoTokenizer.from_pretrained(SOURCE_RUN/"model",local_files_only=True,use_fast=True)
            MODEL=load_model(SOURCE_RUN,"cuda")
        print("Verified run_2 checkpoint/data. Final evaluation remains reserved.")
    ''')
    md('''
        ## 5. Diagnose SIN errors and calibrate on development only

        Calibrate mode verifies cached prediction IDs/order and scorer parity with the original
        selected-model report. It does not load model weights into torch or run inference. If
        private caches are missing, recover them from the original run folder; use a GPU continuation
        mode to recompute the development baseline with the selected model.

        Four fixed policies are tested: raw, conservative SIN fragment completion, explicit
        non-SIN reference suppression, and their combination. Completion enlarges existing SIN
        fragments only when a full nine-digit candidate and nearby SIN label support it. It does
        not add detections from regex alone. Suppression is limited to spans wholly inside an
        explicitly labelled order/reference/passport/US-SSN/UK-NI value, with competing SIN context
        protected. No global shape filter or checksum rejection is applied. Unresolved malformed
        SIN predictions remain visible and require review.

        A policy must preserve every development message's exact true positives and covered gold
        characters. Per-source checks also protect recall, message/character leakage and clean
        false alarms. Canadian-short precision chooses among eligible policies. A raw fallback
        is always available. Review flags never remove messages from scoring denominators.
    ''')
    code('''
        SOURCE_CALIBRATION,SOURCE_DEV_PREDICTIONS=baseline(SOURCE_RUN,RUN_ROOT,DATA,CONFIG,TOKENIZER,MODEL)
        print("Source development policy:",SOURCE_CALIBRATION["selected_policy"])
        print(json.dumps(json_read(RUN_ROOT/"development_sin_error_audit.json"),indent=2))
        for name,trial in SOURCE_CALIBRATION["trials"].items():
            short=trial["report"]["by_source"]["synthetic_canadian_v2"]
            print(name,{"guard":trial["guard"]["passed"],"precision":short["entity_micro"]["precision"],
                "recall":short["entity_micro"]["recall"],"SIN_precision":short["per_entity"]["SIN"]["precision"],
                "clean_false_alarm":short["clean_message_false_alarm_rate"]})
    ''')
    md('''
        ## 6. Optional targeted continuation — skipped in calibrate mode

        Smoke/full continue from run_2 at learning rate **5e-6**. New fixtures contrast Canadian
        SINs with similarly formatted orders, invoices, US SSNs, UK NI numbers, passports,
        bare headings and driving licences. All three SIN formats and checksum-typo positives
        remain represented. Replay retains HF, Canadian-short and long-message training examples.

        Hard-example mining runs only on these new training fixtures; difficult examples receive
        one extra training occurrence with a distinct replay ID. No development, selection,
        regression or final message is added to training. New target values are screened against
        protected values. Full mode uses 864 new fixtures plus replay; smoke uses 96.

        Every saved checkpoint is assessed on development. Eligibility requires no per-source
        label-TP loss, no increase in character/entity/message leaks or clean false alarms, and
        no extra HF/long false positives versus the calibrated source model. The primary checkpoint
        score is eligible Canadian-short precision. These observed-data guards cannot guarantee
        unseen performance. A trained candidate that fails or does not improve is not selected.
    ''')
    code('''
        CANDIDATE_DEV_PREDICTIONS=None
        if MODE!="calibrate":
            TRAIN_ROWS=training_data(DATA,CONFIG,MODEL,TOKENIZER,RUN_ROOT)
            MODEL=continue_training(SOURCE_RUN,RUN_ROOT,DATA,TRAIN_ROWS,MODEL,TOKENIZER,CONFIG,SOURCE_CALIBRATION)
            CANDIDATE_DEV_PREDICTIONS=infer(MODEL,TOKENIZER,DATA["dev"],CONFIG)
        SELECTED=choose_candidate(RUN_ROOT,DATA,SOURCE_CALIBRATION,CONFIG,CANDIDATE_DEV_PREDICTIONS)
        print("Selected model:",SELECTED["model_role"],"| policy:",SELECTED["policy"])
        print(json.dumps(SELECTED["development_report"]["by_source"]["synthetic_canadian_v2"],indent=2))
    ''')
    md('''
        ## 7. Evaluate the locked choice on the selection suites

        Freeze the development choice before this cell. Selection results are assessment only;
        they do not choose a policy or checkpoint. Report matched source-model, same-model raw,
        and selected-policy behavior on the exact same messages. Fresh continuation comparisons
        use the original and selected model on the same current backend. Calibrate mode reuses
        original cached GPU predictions; cached timing is not new application latency.

        HF, Canadian short, long and inspected regression suites stay separate. Compare exact
        precision/recall, whole-entity masking, leaked characters/messages, unnecessary redaction,
        clean false alarms and review rate. An unresolved partial SIN is not an all-clear result.
        Do not change choices using these outputs and present them as untouched final evidence.
    ''')
    code('''
        if MODE!="calibrate":
            SOURCE_EVAL_MODEL=load_model(SOURCE_RUN,"cuda")
            if SELECTED["model_role"]=="source_run2":
                MODEL=SOURCE_EVAL_MODEL
        SELECTION_REPORT=evaluate_selection(SOURCE_RUN,RUN_ROOT,DATA,CONFIG,SELECTED,TOKENIZER,MODEL,SOURCE_EVAL_MODEL)
        print("Final holdout:",json_read(RUN_ROOT/"final_status.json")["status"])
    ''')
    md('''
        ## 8. Download the precision summary and optional selected model bundle

        Share the aggregate ZIP for review. It excludes source messages, individual errors,
        prepared training data, predictions and model weights. Private diagnostics remain in Drive.

        The selected result may be run_2 with a policy rather than continued weights. The policy
        must accompany the model and be applied by the app; this notebook does not update the app.
        A review flag must be honoured downstream. DOWNLOAD_MODEL_ZIP optionally bundles the
        selected model's inference files and decoder policy, with no optimizer checkpoints or data.

        Keep final evaluation closed until model and decoder choices are fixed. This notebook has
        no final-evaluation cell. For a later final assessment, evaluate the complete chosen pipeline,
        including its policy. Save outputs and disconnect any paid GPU runtime when finished.
    ''')
    code('''
        from google.colab import files
        SUMMARY_PATH=RUN_ROOT.parent/(RUN_NAME+"_summary.zip")
        export_summary(RUN_ROOT,SUMMARY_PATH)
        files.download(str(SUMMARY_PATH))
        if DOWNLOAD_MODEL_ZIP:
            import zipfile
            selected_dir=SOURCE_RUN/"model" if SELECTED["model_role"]=="source_run2" else RUN_ROOT/"candidate_model"
            bundle=RUN_ROOT.parent/(RUN_NAME+"_selected_model.zip")
            allowed={"model.safetensors","config.json","tokenizer.json","tokenizer_config.json",
                     "special_tokens_map.json","inference_config.json"}
            with zipfile.ZipFile(bundle,"w",zipfile.ZIP_DEFLATED) as archive:
                for path in selected_dir.iterdir():
                    if path.is_file() and path.name in allowed:
                        archive.write(path,arcname=path.name)
                archive.write(RUN_ROOT/"decoder_policy.json",arcname="decoder_policy.json")
            files.download(str(bundle))
        print("Precision summary:",SUMMARY_PATH)
    ''')
    return {'cells':cells,'metadata':{'colab':{'name':'04_ettin_canadian_precision.ipynb','provenance':[]},
            'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
            'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    path=ROOT/'notebooks/04_ettin_canadian_precision.ipynb'
    content=json.dumps(build(),ensure_ascii=False,indent=1)+'\n'
    if args.check:
        if not path.exists() or path.read_text(encoding='utf-8')!=content:
            raise SystemExit('Precision notebook is stale; rebuild it')
        print('Precision notebook matches its sources.')
    else:
        path.write_text(content,encoding='utf-8')
        print(path.name,len(content.encode()),'bytes')
