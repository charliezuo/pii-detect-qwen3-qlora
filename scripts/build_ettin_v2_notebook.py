"""Build the v2 standalone Colab notebook; leave the v1 builder/notebook unchanged."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import textwrap
import zlib

from build_ettin_notebook import build as build_v1

ROOT=Path(__file__).resolve().parents[1]


def build():
    cells=[]
    def add(kind,content,tags=()):
        source=textwrap.dedent(content).strip()+'\n'
        cell={'cell_type':kind,'id':hashlib.sha256((str(len(cells))+source).encode()).hexdigest()[:12],
              'metadata':{'tags':list(tags)},'source':source.splitlines(keepends=True)}
        if kind=='code':
            cell.update(outputs=[],execution_count=None)
        cells.append(cell)
    md=lambda text:add('markdown',text)
    code=lambda text,tags=():add('code',text,tags)
    md('''
        # Ettin-68M PII detection — version 2

        Fully fine-tune `jhu-clsp/ettin-encoder-68m` for PERSON, EMAIL, ADDRESS,
        Canadian SIN and DRIVER_LICENSE. This notebook includes all source code.
        Upload this single file to a **fresh Colab T4 GPU runtime**.

        V1's completed `run_1` reached 93.5% HF F1, but generated Canadian SIN recall
        was only 27.5%. Its generator produced no compact training SINs and only four
        generated training names. V2 fixes those coverage bugs, adds 4–5 KB training
        examples, reports per-format SIN performance, and reserves a separate final holdout.
        There are **no v2 model-quality results yet**.

        The original Qwen and Ettin v1 code/notebooks remain preserved. The live app is unchanged.
        Model: https://huggingface.co/jhu-clsp/ettin-encoder-68m
        · Dataset: https://huggingface.co/datasets/ai4privacy/pii-masking-300k
        · Dataset/model distribution terms in the project THIRD_PARTY_NOTICES.md still apply.
    ''')
    md('''
        ## 1. Configure a new run

        Start with `MODE="smoke"` to check the revised data/long-window pipeline.
        Thirty updates do not establish model quality. Then choose `MODE="full"` and
        a **new run name**. Full training starts from the original Ettin backbone with
        a new classification head; it does not continue training `run_1`.

        Keep `RUN_FINAL_EVALUATION=False` during smoke runs and model development.
        Changing that flag later does not require retraining. Final membership is identical
        across modes, protected from all training/checkpoint selection, and hash-recorded.
    ''')
    code('''
        # @title Experiment configuration
        MODE = "smoke"  # @param ["smoke", "full"]
        RUN_NAME = ""  # @param {type:"string"}
        SAVE_TO_DRIVE = True  # @param {type:"boolean"}
        EVALUATION_ONLY = False  # @param {type:"boolean"}
        RUN_CPU_BENCHMARK = True  # @param {type:"boolean"}
        RUN_CPU_FULL_EVALUATION = False  # @param {type:"boolean"}
        RUN_FINAL_EVALUATION = False  # @param {type:"boolean"}
        DOWNLOAD_MODEL_ZIP = False  # @param {type:"boolean"}

        import time
        if MODE not in {"smoke", "full"}:
            raise ValueError("Choose smoke or full")
        if EVALUATION_ONLY and not RUN_NAME:
            raise ValueError("Specify an existing completed v2 RUN_NAME")
        if RUN_FINAL_EVALUATION and MODE != "full":
            raise ValueError("Keep the final holdout closed during smoke runs")
        if not RUN_NAME:
            RUN_NAME = "ettin68_pii_v2_"+MODE+"_"+time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())
        if not RUN_NAME.replace("_", "").replace("-", "").isalnum():
            raise ValueError("Use letters, digits, underscores and hyphens in RUN_NAME")
        CONFIG = dict(model_id="jhu-clsp/ettin-encoder-68m",dataset_id="ai4privacy/pii-masking-300k",
            run_name=RUN_NAME,mode=MODE,seed=88021,final_seed=90421,max_length=512,stride=128,
            max_input_bytes=5120,train_batch_size=4,gradient_accumulation_steps=4,inference_batch_size=4,
            learning_rate=3e-5,epochs=3,max_steps=30 if MODE=="smoke" else -1,
            eval_steps=10 if MODE=="smoke" else 50,
            hf_train=128 if MODE=="smoke" else 3000,
            hf_dev=40 if MODE=="smoke" else 300,hf_test=80 if MODE=="smoke" else 400,hf_final=400,
            synthetic_train=180 if MODE=="smoke" else 1800,
            synthetic_dev=72 if MODE=="smoke" else 360,synthetic_test=72 if MODE=="smoke" else 360,
            synthetic_final=360,long_train=54 if MODE=="smoke" else 216,long_dev=54,long_test=54,long_final=108)
        print(CONFIG)
    ''',('configuration',))
    md('''
        ## 2. Install pinned text dependencies

        Choose **Runtime → Change runtime type → T4 GPU**. This installer runs only in Colab,
        retains its CUDA PyTorch (>=2.6), and removes optional audio/vision packages to avoid
        import conflicts. No FlashAttention compilation, bitsandbytes, LoRA or API token is needed.
        Runtime/GPU availability and compute-unit charges are controlled by Colab.
    ''')
    installer=next(c for c in build_v1()['cells'] if c['cell_type']=='code' and
                   'pip", "uninstall"' in ''.join(c['source']))
    code(''.join(installer['source']))
    md('''
        ## 3. Restore the embedded, checksum-verified sources

        The payload contains five Python modules and the reference manifest. V1 helpers are
        included unchanged so historical selections can be reconstructed and checked against
        the two archived smoke/full data hashes. No dataset messages, model weights or credentials
        are embedded. The separate files in `src/` remain the readable reference implementation.
    ''')
    paths=['src/pii_core.py','src/ettin_core.py','src/ettin_runtime.py',
           'src/ettin_v2_fixtures.py','src/ettin_v2_runtime.py','configs/ettin_v2_reference.json']
    files={Path(path).name:(ROOT/path).read_text(encoding='utf-8') for path in paths}
    payload=base64.b85encode(zlib.compress(json.dumps(files).encode(),9)).decode()
    hashes={name:hashlib.sha256(value.encode()).hexdigest() for name,value in files.items()}
    code(textwrap.dedent('''
        import base64
        import hashlib
        import json
        from pathlib import Path
        import zlib
        SOURCE_ROOT = Path("/content/ettin_pii_v2_source")
        SOURCE_ROOT.mkdir(exist_ok=True)
    ''')+f'\nEMBEDDED_SOURCE = {payload!r}\nSOURCE_HASHES = {hashes!r}\n'+textwrap.dedent('''
        sources = json.loads(zlib.decompress(base64.b85decode(EMBEDDED_SOURCE)))
        if set(sources) != set(SOURCE_HASHES):
            raise RuntimeError("Embedded source inventory mismatch")
        for name,content in sources.items():
            if hashlib.sha256(content.encode()).hexdigest() != SOURCE_HASHES[name]:
                raise RuntimeError("Embedded source checksum mismatch")
            (SOURCE_ROOT/name).write_bytes(content.encode())
        if str(SOURCE_ROOT) not in sys.path:
            sys.path.insert(0,str(SOURCE_ROOT))
        REFERENCE=json.loads((SOURCE_ROOT/"ettin_v2_reference.json").read_text())
        print("Restored",len(sources),"verified files")
    '''))
    cells[-1]['metadata']['jupyter']={'source_hidden':True}
    md('''
        ## 4. Save to private Drive storage

        Approve your own Drive mount. Checkpoints, model weights, prepared data and raw predictions
        stay under `MyDrive/pii_ettin_v2_runs/RUN_NAME`. Keep several GB free. An existing manifest
        rejects changes to code, configuration, revisions or environment. No uploads to GitHub/HF occur.
        SAVE_TO_DRIVE=False uses temporary session storage and cannot survive disconnection.
    ''')
    code('''
        from ettin_v2_runtime import (setup,prepare,train,evaluate_suites,evaluate_final,
                                      evaluate_rows,cpu_benchmark,export_summary)
        if SAVE_TO_DRIVE:
            from google.colab import drive
            drive.mount("/content/drive")
            OUTPUT_ROOT=Path("/content/drive/MyDrive/pii_ettin_v2_runs")
        else:
            OUTPUT_ROOT=Path("/content/pii_ettin_v2_runs")
        RUN_ROOT=setup(CONFIG,REFERENCE,SOURCE_ROOT,OUTPUT_ROOT,EVALUATION_ONLY)
        print("Save this RUN_NAME:",RUN_NAME)
    ''')
    md('''
        ## 5. Data preparation and mandatory coverage checks

        The pinned HF English corpus and original five-entity annotation policy remain in use.
        Generic SOCIALNUMBER is not mapped to Canadian SIN. Country-only mentions remain excluded.
        SIN detection includes explicitly stated numbers with checksum errors.

        V2 replays the exact v1 smoke/full selections and verifies their archived prepared-data hashes.
        Previously inspected HF development/test groups are excluded. A fixed final set is selected
        first from the original held-out bucket, screened for near templates against historical
        training/development/test data. New selection/development/training data are screened against
        the reserved final set. These lexical safeguards do not guarantee semantic independence.

        Every positive fixture family must contain compact, spaced and hyphenated SINs. Numeric
        order-reference negatives also vary over those formats. Independent seeded streams vary
        names, email domains/mailboxes, address layouts, licence strings and checksum errors.
        Data preparation stops if format, name, domain or long-window coverage is inadequate.

        Long fixtures are 4,096, 4,608 or 5,120 UTF-8 bytes with entities at start/middle/end.
        They cross five PII types, three SIN formats and numeric negatives. They must exercise
        multiple real tokenizer windows. All accepted input tokens are processed.
        The final holdout is prepared and hash-recorded without model/regex/oracle scoring.
    ''')
    code('''
        from transformers import AutoTokenizer
        TOKENIZER=AutoTokenizer.from_pretrained(CONFIG["model_id"],revision=REFERENCE["model_revision"],use_fast=True)
        if not TOKENIZER.is_fast or TOKENIZER.padding_side != "right":
            raise RuntimeError("A fast tokenizer with right padding is required")
        DATA=prepare(CONFIG,REFERENCE,TOKENIZER,RUN_ROOT)
        AUDIT=json.loads((RUN_ROOT/"data_audit.json").read_text())
        print(json.dumps({"coverage":AUDIT["split_coverage"],
            "sin_formats":{s:a["sin_formats"] for s,a in AUDIT["fixtures"].items()},
            "unique_generated_names":{s:a["distinct_person_names"] for s,a in AUDIT["fixtures"].items()},
            "multi_window_messages":{s:a["multi_window_messages"] for s,a in AUDIT["alignment"].items()},
            "historical_replays":AUDIT["historical_replays"]},indent=2))
    ''')
    md('''
        ## 6. Full fine-tuning and development diagnostics

        All 68M backbone/head parameters are trainable. Keep learning rate 3e-5, AdamW, effective
        batch 16, 512-token windows/128-token overlap, gradient checkpointing and FP16 on T4
        (native BF16 on supported GPUs). Overlapping training tokens retain v1's repeated-loss weighting.

        **Checkpoint selection now uses development macro F1:** each of the five supported types
        receives equal weight. Logs show per-type precision/recall/F1 plus SIN metrics for compact,
        spaced and hyphenated predictions. Partial/malformed SIN predictions appear as `other`,
        including their false positives. This is not token accuracy or micro F1.

        Full training has 5,016 messages: 3,000 HF + 1,800 varied short fixtures + 216 long fixtures.
        Long messages create additional training windows. Timing can exceed v1's 14.4 minutes.
        The final model is saved before held-out evaluation. The selected-model development report
        is saved separately from the last periodic development report.
    ''')
    code('''
        MODEL=train(TOKENIZER,DATA,CONFIG,REFERENCE,RUN_ROOT,EVALUATION_ONLY)
        # Also repairs a missing selected-dev report after an evaluation interruption.
        if not (RUN_ROOT/"selected_dev_report.json").exists():
            evaluate_rows(MODEL,TOKENIZER,DATA["dev"],CONFIG,RUN_ROOT,"selected_dev")
        COMPLETE=json.loads((RUN_ROOT/"training_complete.json").read_text())
        print(json.dumps({k:v for k,v in COMPLETE.items() if k!="model_files"},indent=2))
    ''')
    md('''
        ## 7. Selection evaluation and previously inspected regression checks

        Reports separate HF, generated short and generated long examples. They include exact
        entity precision/recall/F1 and support, redaction misses, character/message leaks,
        unnecessary masking, clean-message false alarms and SIN metrics by format.
        Failed inference requests stay in the denominators.

        V1 authored examples are explicitly labelled **inspected regression diagnostics**.
        Paired instructions must be compared with their plain versions: failure on both does
        not establish an instruction-induced failure. None of these suites opens the final holdout.
        Use development examples for model changes; selection tests are not a final untouched benchmark.
    ''')
    code('''
        REGEX_REPORT=evaluate_suites(None,TOKENIZER,DATA,CONFIG,RUN_ROOT,"regex")
        GPU_REPORT=evaluate_suites(MODEL,TOKENIZER,DATA,CONFIG,RUN_ROOT,"gpu")
        SUMMARY_PATH=RUN_ROOT.parent/(RUN_NAME+"_summary.zip")
        export_summary(RUN_ROOT,SUMMARY_PATH)
    ''')
    md('''
        ## 8. Optional CPU checks

        The inherited CPU benchmark uses short and 5 KB v1 regression fixtures, warm FP32 and
        two threads. It records behavior alongside latency, so an empty/missed detection is never
        presented as accuracy success. Colab CPU timing excludes model loading, network and queues;
        three repetitions give only a rough p95. It is not your laptop's benchmark.
        Full CPU evaluation checks the v2 selection suites and can extend runtime substantially.
    ''')
    code('''
        if RUN_CPU_BENCHMARK or RUN_CPU_FULL_EVALUATION:
            MODEL.to("cpu").float().eval()
            torch.set_num_threads(2)
            torch.cuda.empty_cache()
        if RUN_CPU_BENCHMARK:
            print(json.dumps(cpu_benchmark(MODEL,TOKENIZER,DATA,CONFIG,RUN_ROOT,repeats=3),indent=2))
        if RUN_CPU_FULL_EVALUATION:
            CPU_REPORT=evaluate_suites(MODEL,TOKENIZER,DATA,CONFIG,RUN_ROOT,"cpu")
    ''')
    md('''
        ## 9. Reserved final holdout — leave closed until decisions are fixed

        Keep RUN_FINAL_EVALUATION=False for smoke runs and all training/data/decoder iteration.
        After choosing the final model/settings from development and selection evidence, you may
        set it True for a full run. The gate records model/data/manifest hashes before prediction,
        refuses a different model in the same opened run, and reuses a completed matching final report.
        An interrupted evaluation may resume for the same model. Once opened, treat the set as inspected.

        Final examples are the same across smoke/full modes: 400 HF, 360 new short fixtures and
        108 long fixtures. No final predictions are generated by default, including the regex baseline.
        This software guard prevents accidental use; it cannot enforce a researcher’s future decisions.
    ''')
    code('''
        if RUN_FINAL_EVALUATION:
            MODEL.to("cuda").float().eval()
        FINAL_REPORT=evaluate_final(MODEL,TOKENIZER,DATA,CONFIG,RUN_ROOT,enabled=RUN_FINAL_EVALUATION)
        print("Final status:",json.loads((RUN_ROOT/"final_status.json").read_text())["status"])
    ''')
    md('''
        ## 10. Download aggregate results

        Share the summary ZIP after the v2 smoke run. It includes data-coverage checks, historical
        replay verification, holdout membership hashes, selected/last development reports, training
        history and completed selection/CPU/final reports. It excludes source messages, row-level
        predictions, credentials and weights. The complete trained `model/` directory stays private
        in Drive; optional model ZIP export includes no optimizer checkpoints or dataset files.

        To resume, retain this notebook/source/configuration/environment and the exact run name.
        EVALUATION_ONLY=True requires a completed v2 model and never starts training.
        Disconnect the Colab runtime after saving results; an attached paid GPU runtime can continue
        consuming units during CPU work or idle time.
    ''')
    code('''
        from google.colab import files
        export_summary(RUN_ROOT,SUMMARY_PATH)
        files.download(str(SUMMARY_PATH))
        if DOWNLOAD_MODEL_ZIP:
            import shutil
            model_zip=shutil.make_archive(str(RUN_ROOT.parent/(RUN_NAME+"_model")),"zip",RUN_ROOT/"model")
            files.download(model_zip)
        print("Private model:",RUN_ROOT/"model")
        print("Summary:",SUMMARY_PATH)
    ''')
    return {'cells':cells,'metadata':{'colab':{'name':'03_ettin_v2_finetuning.ipynb','provenance':[]},
            'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
            'language_info':{'name':'python'},'accelerator':'GPU'},'nbformat':4,'nbformat_minor':5}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    path=ROOT/'notebooks/03_ettin_v2_finetuning.ipynb'
    content=json.dumps(build(),ensure_ascii=False,indent=1)+'\n'
    if args.check:
        if not path.exists() or path.read_text(encoding='utf-8')!=content:
            raise SystemExit('V2 notebook is stale; rebuild it')
        print('Ettin v2 notebook matches its sources.')
    else:
        path.write_text(content,encoding='utf-8')
        print(path.name,len(content.encode()),'bytes')
