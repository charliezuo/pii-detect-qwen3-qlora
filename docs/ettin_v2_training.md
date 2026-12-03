# Ettin-68M v2: data coverage and reserved final evaluation

Use [03_ettin_v2_finetuning.ipynb](../notebooks/03_ettin_v2_finetuning.ipynb) for the next experiment. It is self-contained: upload only that file to a fresh Colab T4 GPU runtime. V1 sources, notebook, historical summaries and the existing Qwen app are preserved.

## Start the next run

1. Upload the notebook at [Google Colab](https://colab.research.google.com/) with **File → Upload notebook**.
2. Select **Runtime → Change runtime type → T4 GPU**, if available.
3. Keep `MODE="smoke"`, `SAVE_TO_DRIVE=True`, and **`RUN_FINAL_EVALUATION=False`**. Run cells in order and approve your own Drive mount.
4. Save the displayed run name. Download and review the resulting `*_summary.zip`. The 30-step smoke run checks the revised pipeline; low smoke accuracy is not a final model-quality claim.
5. Start the full experiment with `MODE="full"` and a new run name. Keep the final holdout closed while making decisions from development/selection evidence.

Output is private under `MyDrive/pii_ettin_v2_runs/RUN_NAME`. The notebook never pushes to GitHub/Hugging Face or replaces the deployed app. The original model/data commits, safe loading behavior and pinned dependencies from [the v1 guide](ettin_training.md) remain in use. Dataset/model terms in [third-party notices](../THIRD_PARTY_NOTICES.md) still apply.

## What was corrected

### Independent value variation and format coverage

V1 chose both template and formatting from the same row index. Its full generated training data contained **200 spaced SIN occurrences, 300 hyphenated, no compact values, and four distinct person names**. This was a concrete data-coverage bug; it does not prove that every observed SIN error had that cause.

V2 uses separate deterministic streams for names, numeric values, checksum errors, email domains/mailboxes, address layouts and licence strings. Every positive template family explicitly cycles through all three SIN formats. This is a balanced template × format design, not a chance guarantee from random sampling. Preparation fails if required format/name/domain/checksum coverage is missing.

The verified full generated training mixture contains **372 compact, 372 spaced and 372 hyphenated SIN occurrences**, **668 distinct complete person names**, five example-domain variants and four address layouts. Names, complete identifiers, street pools and template families have separate split namespaces; generated full names are disjoint across splits. Domains and general address conventions intentionally overlap so domain membership does not identify the split.

Unrelated nine-digit purchase/product references also appear in compact, spaced and hyphenated forms. US SSNs, UK NI numbers, passports, bare SIN/licence headings and clean operational messages supply hard negatives. Canadian SIN positives include explicitly stated checksum-invalid values. Detection never establishes number authenticity or provincial licence validity.

### Development diagnostics and checkpoint selection

Development reports contain per-entity precision/recall/F1 and support, plus separate SIN precision/recall/F1 for compact, spaced and hyphenated values. Partial/malformed predicted SIN strings count under `other`; false SIN predictions on SIN-free messages are counted. Reports retain exact-span failures and complete-entity/character redaction misses.

The best saved checkpoint is selected by **macro F1 across the five entity types**, with every type supported in development. This gives SIN equal weight to each of the other types. Per-source development reports keep HF, generated short and generated long performance visible. Macro F1 is not pooled token accuracy or an estimate of production prevalence.

`latest_dev_report.json` is the last periodic report. **`selected_dev_report.json` is recomputed using the actual selected model**, so it need not equal the last periodic score. Training history includes defined per-type and per-format development metrics; undefined denominators remain `null` in reports and are omitted from numeric logs. No final examples select checkpoints.

### Long-message training

Full training now includes **216 generated long messages**, each 4,096, 4,608 or 5,120 UTF-8 bytes. Long development/selection sets contain 54 messages each; the reserved final set contains 108. The fixtures cross all five labels and numeric negatives, beginning/middle/end entity locations, and all SIN formats. Background paragraph families differ by split.

Preparation verifies with the actual pinned fast tokenizer that every long fixture uses multiple windows. Window size is 512 tokens with 128-token overlap. Every accepted token is processed; no long entity is silently dropped by 512-token truncation. V1's overlap-logit averaging, BIO repair, whitespace trimming, adjacent component policy and repeated-overlap training-loss weighting remain unchanged. Decoder changes are not mixed into this data correction.

### Reserved final holdout

V2 replays both archived v1 smoke/full selections using their unchanged source and pinned HF corpus. Their entire prepared-data hashes must match before proceeding. This recovers exact previously inspected membership without uploading private prepared messages. The original Qwen inspected-group blocklist remains applied.

The reserved final HF set comes from the original deterministic test bucket, keeping old Qwen/Ettin training buckets out of final membership. Prior inspected HF development/test groups are excluded. A five-word-shingle Jaccard filter at 0.85 screens final candidates against reconstructed historical train/development/test rows. Selection, development and training candidates are subsequently screened against the reserved final set. Exact ID/text/template-group intersections are checked across all new partitions. These are lexical safeguards, not a guarantee of semantic independence or absence from pretraining.

Final selection happens first with a separate fixed seed and fixed counts. Its exact data hash is **the same in smoke and full modes**. It contains **400 HF messages, 360 new generated short messages and 108 long messages**. `holdout_manifest.json` records masked-template membership hashes and the final-data hash. No final model, regex or oracle scores are computed by default. Gold offsets/token coverage are checked so errors do not stay hidden until the final run.

Keep `RUN_FINAL_EVALUATION=False` throughout smoke runs and iteration. After fixing the model, data and decoder choices, set it True for the chosen full run. The gate records model/data/manifest hashes before predictions, refuses a different model in an already opened run, reuses a completed matching report, and permits an interrupted evaluation to resume for that same identity. Once opened, the final set becomes inspected and must not be used for another tuning cycle. The guard prevents accidental use within a run; it cannot police future research decisions across new runs.

## Sizes and unchanged training settings

| Partition | Smoke HF / short / long | Full HF / short / long |
|---|---|---|
| Train | 128 / 180 / 54 | 3,000 / 1,800 / 216 |
| Development | 40 / 72 / 54 | 300 / 360 / 54 |
| Selection | 80 / 72 / 54 | 400 / 360 / 54 |
| Reserved final | 400 / 360 / 108 | 400 / 360 / 108 |

V1's 38 authored behavioral cases are retained separately as **previously inspected regression checks**, including instruction pairs. They are not presented as new independent tests. A plain-message failure cannot establish that an added instruction caused a failure.

The actual verified full data preparation produces **5,016 training messages / 5,235 windows**. All backbone/head parameters are trainable. Learning rate remains 3e-5, AdamW with weight decay 0.01, linear schedule, warm-up ratio 0.1, microbatch 4, accumulation 4, three epochs, gradient checkpointing and SDPA. T4 uses FP16 autocast; supported newer GPUs use native BF16. Smoke runs use 30 updates with development/checkpoints every 10 updates; full runs check every 50. Only two trainer checkpoints are retained. Full duration is unmeasured and may exceed v1's 14.4-minute T4 run because the data/window mixture and development size changed.

Training starts from the pinned **original Ettin backbone**, not the `run_1` fine-tuned weights. Existing completed v2 runs can be reloaded; interrupted training resumes the latest complete optimizer/scheduler/RNG checkpoint with unchanged source/configuration/environment. A new run name is required for changes. `EVALUATION_ONLY=True` never starts training when the completion marker is missing.

## Results, CPU checks and export

Selection reports separate HF, generated short, generated long and inspected v1 regression cases. Keep these separate in any presentation. Native HF Canadian SIN support is still zero; generated SIN metrics do not establish real Canadian-message accuracy.

All suites retain exact label-and-boundary precision/recall, complete-entity masking misses, positive-message and character leaks, unnecessary masking, clean-message false alarms and failed-request counts. Valid empty output is not an all-clear result. Inference receives source text without gold spans.

The optional inherited CPU benchmark still uses warm FP32, two threads, and v1 short/5 KB regression fixtures. It reports behavior with latency, so fast misses are visible. Three repetitions are preliminary; Colab CPU performance excludes loading, network/Gradio queues and differs from the user's laptop. Optional full CPU evaluation covers the new selection suites. An attached paid Colab GPU can consume units during CPU work and idle time; save outputs and disconnect when finished.

Summary export uses an explicit aggregate-only allowlist: manifests, membership hashes, audits, selected/last development reports, training history, suite/per-entity metrics and completed CPU/final reports. Prepared messages, row-level outputs, weights and credentials stay private. Preserve the complete `model/` directory for eventual app integration; it is a full token-classifier checkpoint, not a Qwen adapter.

## Verification and remaining limits

Local verification uses both actual pinned English JSONL files and the actual public Ettin tokenizer/weights. Both historical hashes replay exactly. The same final-data hash is obtained across smoke/full configurations; all 216 full training long messages use multiple windows. Tokenizer-oracle exact F1 is approximately 99.98% for training, 99.86% for development and 100% for selection. These are representational diagnostics, not learned-model results; remaining HF boundary cases are retained and reported. Final oracle/model scores remain unopened.

Offline regression tests cover independent template/format coverage, value diversity, long messages, split separation, partial/negative SIN metrics, macro selection, final-gate behavior, clean notebooks and export boundaries. CPU integration exercises the actual Trainer, selected-model development reporting, per-format diagnostics, safetensors reload and long-message inference. These original preflight checks did not measure learned-model accuracy.

The later completed `run_2` reached HF selection F1 94.0%, Canadian-short F1 91.6%, and generated-long F1 96.7%. Canadian-short SIN precision/recall were 72.6%/95.7%; the final holdout remains reserved. See the [next precision experiment](ettin_canadian_precision.md) for the remaining false-positive work. No hosting latency or production reliability is established.

Rebuild with `python scripts/build_ettin_v2_notebook.py`; validate with `python scripts/check_project.py`. V1 notebooks and their builders are intentionally left unchanged.
