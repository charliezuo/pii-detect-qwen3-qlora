"""Build a self-contained Colab notebook with checksum-verified embedded sources."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import textwrap
import zlib

ROOT = Path(__file__).resolve().parents[1]


def build():
    cells = []

    def add(kind, source, tags=()):
        source = textwrap.dedent(source).strip()+'\n'
        cell = {'cell_type': kind, 'id': hashlib.sha256((str(len(cells))+source).encode()).hexdigest()[:12],
                'metadata': {'tags': list(tags)}, 'source': source.splitlines(keepends=True)}
        if kind == 'code':
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    md = lambda text: add('markdown', text)
    code = lambda text, tags=(): add('code', text, tags)
    md('''
        # English PII detection with Ettin-68M — full fine-tuning

        Train `jhu-clsp/ettin-encoder-68m` as a token classifier for **PERSON, EMAIL,
        ADDRESS, Canadian SIN, DRIVER_LICENSE**. All backbone parameters are updated;
        this creates a separate model, not a Qwen adapter. There is no generated JSON.

        **Start with a fresh Colab T4 GPU runtime and MODE="smoke".** CPU training is possible
        in principle but is not the intended workflow. This notebook includes all helper code;
        uploading this one file is sufficient. It does not need unpublished GitHub files.

        There are no training results yet. A smoke run checks the pipeline, not useful accuracy.
        The existing Qwen app is unaffected. This notebook never publishes to GitHub or Hugging Face.

        Model: https://huggingface.co/jhu-clsp/ettin-encoder-68m
        · Architecture: https://huggingface.co/docs/transformers/model_doc/modernbert
        · Dataset: https://huggingface.co/datasets/ai4privacy/pii-masking-300k

        The dataset's pinned terms restrict use/distribution; the existing repository's
        THIRD_PARTY_NOTICES.md applies. Data, predictions, trained weights and checkpoints
        stay in your private Drive run directory. Share the aggregate summary for review.
    ''')
    md('''
        ## 1. Configuration

        Smoke: 128 HF + 120 generated training messages, 20 optimizer steps.
        Full: 3,000 HF + 1,200 generated training messages, up to 3 epochs.
        Chunking can increase the number of training sequences. Both modes use 512-token
        windows with 128-token overlap and process the entire message up to 5,120 UTF-8 bytes.

        Finish the smoke run, review its summary, then use a **new run name** with MODE="full".
        To resume an interrupted run, enter its exact existing RUN_NAME and unchanged configuration.
        To evaluate an existing completed run, also set EVALUATION_ONLY=True.
    ''')
    code('''
        # @title Experiment configuration
        MODE = "smoke"  # @param ["smoke", "full"]
        RUN_NAME = ""  # @param {type:"string"}
        SAVE_TO_DRIVE = True  # @param {type:"boolean"}
        EVALUATION_ONLY = False  # @param {type:"boolean"}
        RUN_CPU_BENCHMARK = True  # @param {type:"boolean"}
        RUN_CPU_FULL_EVALUATION = False  # @param {type:"boolean"}
        DOWNLOAD_MODEL_ZIP = False  # @param {type:"boolean"}

        import time
        if MODE not in {"smoke", "full"}:
            raise ValueError("Choose smoke or full")
        if EVALUATION_ONLY and not RUN_NAME:
            raise ValueError("Enter the completed run's exact name")
        if not RUN_NAME:
            RUN_NAME = "ettin68_pii_v1_" + MODE + "_" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        if not RUN_NAME.replace("_", "").replace("-", "").isalnum():
            raise ValueError("Use only letters, digits, underscores and hyphens in RUN_NAME")
        CONFIG = dict(model_id="jhu-clsp/ettin-encoder-68m", dataset_id="ai4privacy/pii-masking-300k",
            run_name=RUN_NAME, mode=MODE, seed=77001, max_length=512, stride=128, max_input_bytes=5120,
            train_batch_size=4, gradient_accumulation_steps=4, inference_batch_size=4,
            learning_rate=3e-5, epochs=3, max_steps=20 if MODE=="smoke" else -1,
            eval_steps=10 if MODE=="smoke" else 50,
            hf_train=128 if MODE=="smoke" else 3000,
            hf_dev=40 if MODE=="smoke" else 300, hf_test=80 if MODE=="smoke" else 400,
            synthetic_train=120 if MODE=="smoke" else 1200,
            synthetic_dev=32 if MODE=="smoke" else 180, synthetic_test=48 if MODE=="smoke" else 240)
        print(CONFIG)
    ''', ('configuration',))
    md('''
        ## 2. Install the pinned text-training packages

        Use **Runtime → Change runtime type → T4 GPU**. A T4 is a starting configuration;
        actual time and memory are measured below. No paid runtime or automatic purchase is required.
        Keep Colab's CUDA-enabled PyTorch. This cell removes optional audio/vision integrations
        from this disposable Colab runtime to avoid unrelated import/version conflicts.
        Do not execute this installer on your laptop.
    ''')
    requirements = [line for line in (ROOT/'requirements-ettin.txt').read_text().splitlines() if line and not line.startswith('#')]
    code(textwrap.dedent('''
        import importlib.util
        import os
        import re
        import subprocess
        import sys
        if importlib.util.find_spec("google.colab") is None:
            raise RuntimeError("Run this installation cell only in a fresh Google Colab runtime")
        if "transformers" in sys.modules:
            raise RuntimeError("Restart the Colab session before installing these pinned packages")
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Select a GPU runtime before continuing")
        if tuple(map(int, re.match(r"(\\d+)\\.(\\d+)", torch.__version__).groups())) < (2, 6):
            raise RuntimeError("Use a current Colab image with PyTorch >= 2.6")
        os.environ.update(USE_TF="0", USE_FLAX="0", TOKENIZERS_PARALLELISM="false", WANDB_DISABLED="true")
        subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "-y", "torchvision", "torchaudio", "librosa"])
    ''')+'\nsubprocess.check_call([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *'+repr(requirements)+'])\nprint("GPU:", torch.cuda.get_device_name(0), "| PyTorch:", torch.__version__)')
    md('''
        ## 3. Restore the embedded source files

        This compressed payload contains only the project's Python helpers and a reference manifest.
        Checksums verify the restored bytes. The helpers are separately readable under `src/` in the
        delivered project. No dataset messages, model weights, passwords or access tokens are embedded.
    ''')
    files = {name: (ROOT/path).read_text(encoding='utf-8') for name, path in (
        ('pii_core.py', 'src/pii_core.py'), ('ettin_core.py', 'src/ettin_core.py'),
        ('ettin_runtime.py', 'src/ettin_runtime.py'), ('ettin_reference.json', 'configs/ettin_reference.json'))}
    payload = base64.b85encode(zlib.compress(json.dumps(files).encode('utf-8'), 9)).decode('ascii')
    hashes = {name: hashlib.sha256(content.encode()).hexdigest() for name, content in files.items()}
    code(textwrap.dedent('''
        import base64
        import hashlib
        import json
        from pathlib import Path
        import zlib
        SOURCE_ROOT = Path("/content/ettin_pii_source")
        SOURCE_ROOT.mkdir(exist_ok=True)
    ''')+f'\nEMBEDDED_SOURCE = {payload!r}\nSOURCE_HASHES = {hashes!r}\n'+textwrap.dedent('''
        sources = json.loads(zlib.decompress(base64.b85decode(EMBEDDED_SOURCE)))
        for name, content in sources.items():
            if name not in SOURCE_HASHES or hashlib.sha256(content.encode()).hexdigest() != SOURCE_HASHES[name]:
                raise RuntimeError("Embedded source checksum mismatch")
            (SOURCE_ROOT/name).write_bytes(content.encode("utf-8"))
        if str(SOURCE_ROOT) not in sys.path:
            sys.path.insert(0, str(SOURCE_ROOT))
        REFERENCE = json.loads((SOURCE_ROOT/"ettin_reference.json").read_text())
        print("Restored", len(sources), "verified files")
    '''))
    cells[-1]['metadata']['jupyter'] = {'source_hidden': True}
    md('''
        ## 4. Persistent storage and reproducibility

        Authorize your own Drive mount when Colab asks. This is needed to keep checkpoints and
        reports after disconnecting. The notebook writes to `MyDrive/pii_ettin_runs/RUN_NAME`.
        With SAVE_TO_DRIVE=False all files are temporary and must be downloaded before the session ends.
        Existing runs reject configuration, source or environment changes. No token is required for
        the public model; sign in through Colab/HF only if the dataset service requires it.
    ''')
    code('''
        from ettin_runtime import (setup, prepare, train, evaluate_suites, cpu_benchmark,
                                   export_summary, write_json)
        if SAVE_TO_DRIVE:
            from google.colab import drive
            drive.mount("/content/drive")
            OUTPUT_ROOT = Path("/content/drive/MyDrive/pii_ettin_runs")
        else:
            OUTPUT_ROOT = Path("/content/pii_ettin_runs")
        RUN_ROOT = setup(CONFIG, REFERENCE, SOURCE_ROOT, OUTPUT_ROOT, EVALUATION_ONLY)
        print("Remember this RUN_NAME for resuming:", RUN_NAME)
    ''')
    md('''
        ## 5. Tokenizer preflight

        The actual pinned Ettin configuration has a 7,999-position limit; this experiment uses
        shorter overlapping windows. Long context capacity does not require padding every input
        to its maximum. All 5 KB messages are processed; offsets are Python character positions.
        The pinned upstream weights are `pytorch_model.bin`, loaded with PyTorch's safe weights-only
        default; the trained model will be exported as safetensors.
    ''')
    code('''
        from transformers import AutoTokenizer
        from ettin_core import BIO_LABELS, encode_windows
        TOKENIZER = AutoTokenizer.from_pretrained(CONFIG["model_id"], revision=REFERENCE["model_revision"],
                                                  use_fast=True)
        if not TOKENIZER.is_fast or TOKENIZER.padding_side != "right":
            raise RuntimeError("This workflow requires a fast tokenizer with right padding")
        print("Labels:", BIO_LABELS)
        print("Model revision:", REFERENCE["model_revision"])
        print("Previously inspected HF template groups excluded:", len(REFERENCE["previously_inspected_hf_groups"]))
    ''')
    md('''
        ## 6. Prepare and audit data

        The original five-label annotation policy is retained: names and adjacent address components
        are merged, countries alone are excluded, and generic SOCIALNUMBER is never assumed to be a
        Canadian SIN. Generated SIN examples supply that category, including stated numbers with typos.

        HF train/development/test buckets remain grouped by masked template. The 350 HF template
        groups previously inspected during Qwen development/test are excluded. A lexical near-template
        filter additionally protects the new holdouts. These checks do not prove semantic independence.

        Fresh Canadian templates have separate families and complete values per split. They are
        illustrative, not verified government identifiers. Authored checks cover repeated entities,
        Unicode, instructions inside messages, numeric negatives and exact 5 KB messages.

        Token-boundary oracle reports diagnose entities the BIO representation cannot reproduce
        exactly. Ambiguous cross-entity tokens are excluded from training only; evaluation retains
        its difficult examples. Every accepted token in overlapping windows contributes training loss.
    ''')
    code('''
        DATA = prepare(CONFIG, REFERENCE, TOKENIZER, RUN_ROOT)
        AUDIT = json.loads((RUN_ROOT/"data_audit.json").read_text())
        print(json.dumps({"coverage": AUDIT["split_coverage"],
                          "token_boundary_oracle_f1": {s: a["oracle_span_report"]["entity_micro"]["f1"]
                              for s, a in AUDIT["alignment"].items()}}, indent=2))
    ''')
    md('''
        ## 7. Low-cost regex baseline

        This deliberately limited baseline detects email and some context-labeled SIN/licence values;
        it does not recognize names or postal addresses. Report each source separately.
    ''')
    code('''
        REGEX_REPORT = evaluate_suites(None, TOKENIZER, DATA, CONFIG, RUN_ROOT, "regex")
    ''')
    md('''
        ## 8. Full fine-tuning

        All model parameters and the new 11-class head are trainable. AdamW learning rate 3e-5,
        microbatch 4, accumulation 4 (effective batch 16), gradient checkpointing, FP16 on T4
        or native BF16 on a supported newer GPU. FlashAttention installation is not required;
        this workflow uses PyTorch SDPA and disables compilation.

        Development **exact entity F1 on complete messages** selects the best saved checkpoint.
        Checkpoint/evaluation every 10 smoke steps or 50 full steps; retain two trainer checkpoints.
        An interruption can resume the latest complete checkpoint with optimizer/scheduler/RNG state.
        The final model and completion marker are saved **before** held-out evaluation.
    ''')
    code('''
        MODEL = train(TOKENIZER, DATA, CONFIG, REFERENCE, RUN_ROOT, EVALUATION_ONLY)
        COMPLETE = json.loads((RUN_ROOT/"training_complete.json").read_text())
        print(json.dumps({k: v for k, v in COMPLETE.items() if k != "model_files"}, indent=2))
    ''')
    md('''
        ## 9. GPU evaluation — behavior that matters

        Exact entity precision/recall/F1, per-label support, whole-entity masking misses,
        PII-message leaks, sensitive-character leaks, unnecessary masking and clean-message false alarms.
        Failures remain in the denominators. Offset validation is software reliability, not evidence
        of detection accuracy. Empty predictions can still leak every entity.

        Average overlap logits, decode BIO labels, trim outer whitespace, and apply the shared
        adjacent name/address policy. Predictions use native offsets: repeated identical strings
        are separate occurrences. No generation, JSON repair or all-occurrence substring expansion.

        HF, Canadian generated, authored behavior, paired instructions and long-message diagnostics
        are separate reports. No pooled headline obscures the differences. These test outputs are
        for final assessment; use development examples for revisions and a new holdout next cycle.
    ''')
    code('''
        GPU_REPORT = evaluate_suites(MODEL, TOKENIZER, DATA, CONFIG, RUN_ROOT, "gpu")
        SUMMARY_PATH = RUN_ROOT.parent/(RUN_NAME+"_summary.zip")
        export_summary(RUN_ROOT, SUMMARY_PATH)
    ''')
    md('''
        ## 10. CPU latency and optional CPU accuracy

        Moves the same trained model to CPU, FP32, two threads. Three timed repetitions after one
        warm-up for short, 5 KB positive and 5 KB clean fixtures. Timings include tokenization, all
        chunks and decoding; exclude model loading, network and app queues. Three repetitions give
        only a rough p95; this is not a production latency study or your laptop's benchmark.
        Optional full CPU evaluation verifies this backend's accuracy on the same frozen suites.
    ''')
    code('''
        if RUN_CPU_BENCHMARK or RUN_CPU_FULL_EVALUATION:
            MODEL.to("cpu").float().eval()
            torch.set_num_threads(2)
            torch.cuda.empty_cache()
        if RUN_CPU_BENCHMARK:
            CPU_LATENCY = cpu_benchmark(MODEL, TOKENIZER, DATA, CONFIG, RUN_ROOT, repeats=3)
            print(json.dumps(CPU_LATENCY, indent=2))
        if RUN_CPU_FULL_EVALUATION:
            CPU_REPORT = evaluate_suites(MODEL, TOKENIZER, DATA, CONFIG, RUN_ROOT, "cpu")
    ''')
    md('''
        ## 11. Download the aggregate summary

        The summary ZIP excludes messages, row-level predictions, checkpoint weights and credentials.
        It includes package/GPU versions, code and data hashes, training time/memory, coverage,
        tokenizer diagnostics, per-entity metrics and any completed CPU checks.

        Keep the entire private Drive folder. Deployment needs the **complete model directory**
        (safetensors, config, tokenizer and inference settings), not a Qwen LoRA adapter.
        DOWNLOAD_MODEL_ZIP optionally downloads those model files, excluding optimizer checkpoints/data.
        Upload the summary here after the smoke run so we can assess whether a full run is warranted.
    ''')
    code('''
        from google.colab import files
        export_summary(RUN_ROOT, SUMMARY_PATH)
        files.download(str(SUMMARY_PATH))
        if DOWNLOAD_MODEL_ZIP:
            import shutil
            model_zip = shutil.make_archive(str(RUN_ROOT.parent/(RUN_NAME+"_model")), "zip", RUN_ROOT/"model")
            files.download(model_zip)
        print("Private model:", RUN_ROOT/"model")
        print("Summary:", SUMMARY_PATH)
    ''')
    return {'cells': cells, 'metadata': {'colab': {'name': '02_ettin_full_finetuning.ipynb', 'provenance': []},
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python'}, 'accelerator': 'GPU'}, 'nbformat': 4, 'nbformat_minor': 5}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    path = ROOT/'notebooks/02_ettin_full_finetuning.ipynb'
    content = json.dumps(build(), ensure_ascii=False, indent=1)+'\n'
    if args.check:
        if not path.exists() or path.read_text(encoding='utf-8') != content:
            raise SystemExit('Ettin notebook is stale; rebuild it.')
        print('Ettin notebook matches its sources.')
    else:
        path.write_text(content, encoding='utf-8')
        print(path.name, len(content.encode('utf-8')), 'bytes')
