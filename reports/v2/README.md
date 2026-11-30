# Curated v2 evidence

These files contain aggregate measurements and sanitized provenance from the completed experiment. They are not a retraining or new inference run performed during repository cleanup.

| File | Meaning |
|---|---|
| `training_complete.json`, `training_history.json` | Colab T4 training completion and token-loss history |
| `data_audit.json` | normalization, split, class-coverage and gold round-trip facts; no raw rows |
| `regex_report.json`, `baseline_report.json` | original Colab comparator reports |
| `cpu_tuned_report.json` | raw tuned CPU deployment metrics for all 380 cases |
| `comparison.csv`, `per_entity.csv` | labeled runtime comparisons and exact per-class counts |
| `cpu_provenance.json`, `evaluation_integrity.json` | pinned artifacts, hashes and verified coverage |
| `scorer_parity_check.json` | exact re-scoring agreement with original comparator reports |
| `partial_colab_dev_report.json` | incomplete 46/240 ordered development prefix; not a full dev estimate |
| `paired_cpu_challenge_comparison.json` | small matched-backend 20-case comparison and bootstrap |
| `failure_modes.json`, `behavior_slices.json` | descriptive failure counts and exploratory subgroups |
| `instruction_probe_summary.json` | one supplementary paired counterfactual, text removed |
| `boundary_normalization_diagnostic.json` | offline application-normalization diagnostic, not raw accuracy |
| `learning_targets.json` | measured checks and evidence support; not deployment certification |

There is no pooled HF/synthetic headline score. Cross-backend NF4-baseline/Q8-tuned rows are not a controlled fine-tuning comparison. Raw messages, identifiers from source examples, predictions, error logs, private paths and weights are excluded.
