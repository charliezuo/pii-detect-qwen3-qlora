# Canadian-short and SIN precision after run_2

Use [04_ettin_canadian_precision.ipynb](../notebooks/04_ettin_canadian_precision.ipynb). This standalone notebook starts from the existing **run_2 selected model (checkpoint 800)** and preserves its model/data directories. It provides development-only decoder calibration and optional targeted continuation training. It does not overwrite the public app or open the reserved final holdout.

## Why this step

The completed v2 run reached HF selection F1 **94.0%**, generated Canadian-short F1 **91.6%**, and generated long-message F1 **96.7%**. Canadian-short SIN recall was **95.7%**, but precision was **72.6%**. Its 76 false SIN spans all fell outside the three recognized SIN formats; 66 occurred in messages with no gold SIN. Clean Canadian-short false alarms occurred in **29/90 messages**. Those aggregate results motivate investigating context and boundaries; they do not establish what the individual false strings contain.

These are selection results, not final or real Canadian-message accuracy. The prior datasets changed between versions, so v1/v2 headlines are not matched architecture comparisons. The final 868 examples remain reserved with their original hash.

## Recommended first pass: no GPU training

1. Upload notebook 04 to a **fresh Colab CPU runtime**.
2. Leave `MODE="calibrate"` and `SOURCE_RUN_NAME="run_2"`. Use a new precision run name, or let the notebook generate one.
3. Run the cells and mount your private Drive. The source folder is `MyDrive/pii_ettin_v2_runs/run_2`; results go to `MyDrive/pii_ettin_precision_runs/RUN_NAME`.
4. Review the development policy table and matched selection reports. Download the aggregate `*_summary.zip`.

Calibrate mode performs no model forward pass or training. It requires the original model files, `prepared_data.json`, reports, and `private_results/` caches from notebook 03. It verifies model/data/source hashes, cached IDs/order and score parity with the original selected-model report. It hashes model bytes without loading them into torch. Missing private caches must be restored from the original run folder, or recomputed using a GPU continuation mode. The notebook never asks you to publish or upload raw message/prediction files.

It uses the same pinned text packages as v2 and retains Colab's PyTorch >=2.6. Installation modifies only a fresh disposable Colab environment. CPU mode does not require an attached GPU; using a paid GPU runtime while idle or doing CPU work can still consume compute units.

## Development-only policies

The code evaluates four fixed candidates: raw output, SIN assembly, explicit-negative context handling, and their combination. It chooses among them using **Canadian-short development precision**, then SIN precision, clean-message false alarms and overall entity F1. Selection examples do not choose the policy.

**Assembly** completes an existing detected SIN fragment when it lies inside a complete compact, spaced or hyphenated nine-digit candidate with nearby explicit SIN context. It enlarges existing detections and joins them by deduplication; it never creates a SIN detection from regex alone. A candidate overlapping a different predicted PII label is not expanded across that label.

**Explicit-negative handling** suppresses a SIN prediction only when it lies wholly inside a value explicitly labelled as an order, invoice, purchase/parcel/tracking/inventory/product/serial/receipt reference, passport, US SSN or UK NI. Competing explicit SIN context protects the value. These are out of scope for the five-label SIN policy; they are not automatically non-sensitive under a broader privacy policy.

There is **no global malformed-span filter** and **no checksum rejection**. Unresolved malformed SIN predictions remain in the output and are marked for review. Explicitly stated checksum-invalid SIN values remain targets. Review flags never remove examples from extraction/redaction scoring. A valid empty prediction is not an all-clear result.

The aggregate error audit groups false SINs by format, digit count, presence of letters, overlap with gold PII and masked template group. It exports no strings. Individual predictions remain private for inspection if the aggregate diagnosis is insufficient.

## Recall, leakage and over-redaction guards

A decoder policy must preserve each development message's exact true positives and covered gold characters, and cannot increase unnecessary redaction in that message. Per-source guards additionally prevent increases in entity/character/message leakage, clean-message false alarms or inference failures. HF and long-message false-positive counts cannot increase. The raw policy is always available.

These checks apply to observed development data; they cannot guarantee unseen behavior. Selection reports may reveal regressions and must be reported honestly. The notebook does not automatically change a locked choice after inspecting selection performance, and it does not silently discard partial predictions to obtain a better precision headline.

## Optional targeted continuation

To continue training, use a new run name, choose a **T4 GPU**, and select `MODE="smoke"` or `MODE="full"`. These modes recompute the source development baseline on the current backend, so continuation is compared against the same inference precision/environment.

| Setting | Smoke | Full |
|---|---:|---:|
| Additional optimizer updates | 10 | 200 |
| Development/checkpoint interval | 5 | 25 |
| Learning rate | 5e-6 | 5e-6 |
| New targeted fixtures | 96 | 864 |
| HF replay messages | 64 | 768 |
| Canadian-short replay messages | 96 | 576 |
| Long replay messages | 54 | 108 |
| Maximum extra hard-example repeats | 32 | 128 |

All backbone/head parameters remain trainable. AdamW, effective batch 16, gradient checkpointing, FP16 on T4/native BF16 on supported hardware, and the original 512/128 window settings are retained. It is continuation of a full token-classifier checkpoint, not QLoRA or a new head initialization.

The new fixtures contrast Canadian SINs with similarly formatted non-SIN numeric references, US SSNs, UK NI numbers, passports, blank headings and driving licences. SIN positives include all three formats, repeated occurrences, mixed document/reference fields, checksum typos and instruction text. Format is crossed with every template; independent value streams vary numbers.

Mining uses only new training fixtures. False-positive, false-negative or failed training fixtures can receive one extra occurrence with a distinct replay ID. Original replay is sampled only from the v2 training partition. Exact protected message IDs/text and new target values are screened against development/selection/final/regression partitions. No inspected evaluation example is copied into training. The continuation data is frozen and hashed before training, and reruns reuse that data rather than remine a potentially changed selection.

At each checkpoint, the notebook calibrates the candidate decoder on development. Candidate eligibility is checked against the calibrated source model using per-source label true positives, leakage, unnecessary masking, false alarms, inference failures and HF/long false positives. Eligible Canadian-short precision is the checkpoint score. The best saved candidate is reassessed, and its full development ranking must improve on the source result to be selected. Otherwise the selected artifact remains **run_2 plus its development-selected policy**. This fallback is a legitimate outcome and must not be described as a learned precision improvement.

The initial learning rate and step budget are proposed experiment settings; no benefit or duration is guaranteed. If development guards reject every candidate, inspect the diagnostic reports rather than increasing epochs automatically.

## Matched selection reporting

For each source, reports include original run_2 raw behavior, original run_2 with its development-selected policy, selected model raw behavior, and selected model with its policy. Calibrate mode uses the original verified caches. Continuation mode evaluates source and chosen model on the same current backend and frozen selection messages.

HF, Canadian-short, generated long and previously inspected v1 regression examples remain separate. Metrics include per-type/format precision and recall, gold support, complete-entity masking misses, leaked characters/messages, unnecessary redaction, clean false alarms, software-validity and policy-review rates. No review/invalid example is excluded from metric denominators.

Cached prediction timing is historical model-only timing. The notebook does not establish postprocessor/app end-to-end latency, hosted queue behavior or full CPU accuracy. CPU inference for the chosen complete pipeline should be evaluated separately before app deployment.

## Final holdout and artifacts

There is **no final inference stage in notebook 04**. The original reserved final-data hash is verified and its status remains reserved. Once model/decoder choices are fixed, a later final assessment must evaluate the complete selected pipeline, including the policy. Using notebook 03's raw-decoder final cell would assess a different pipeline.

The aggregate summary ZIP is built from a file allowlist: manifests, final status, baseline engine/report, development error audit, policy trials/guards, selection reports, selected model role and completed continuation statistics. Source text, individual error strings, prepared training data, predictions, credentials and weights are excluded.

`selected_candidate.json` states whether the chosen weights are the source or continuation. `decoder_policy.json` identifies the policy implementation and review contract. The optional selected-model ZIP includes inference files and that policy, with no optimizer/data files. The application must actually apply the policy and honour unresolved-candidate review flags; this notebook does not deploy or change the app. Source model weights remain under run_2; continued weights are written only to the new run's `candidate_model/` directory.

## Verification and limits

Regression tests exercise fragment completion, scoped negative references, competing SIN context, checksum-invalid positives, retained malformed spans, leakage guards, cache integrity, training-data isolation/freezing, clean notebooks and aggregate-only export. Local CPU integration exercises the actual continuation Trainer, development calibration, guarded checkpoint selection and candidate export using a small public-weight test checkpoint.

The completed CPU calibration summary selected **source run_2 + `assemble_negative_context`**, with no weight update. On cached selection predictions, generated-short precision/recall became **98.89%/99.07%** and clean false alarms fell from **29/90 to 0/90**. Five of 270 positive short messages still leaked PII. These are inspected selection results; they do not establish CPU inference accuracy, hosted latency or generalization. The final holdout remains reserved.

The actual run_2 weights and row-level caches are still Drive-only. Full CPU inference and hosted verification require the complete private model. The prepared app applies the approved policy and review contract; see [deployment/export instructions](ettin_deployment.md).

Rebuild with `python scripts/build_ettin_precision_notebook.py`; run `python scripts/check_project.py` for the offline checks. Earlier notebooks and scientific source files remain unchanged.
