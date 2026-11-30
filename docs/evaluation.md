# Evaluation and findings

## What was measured

Training completed in Colab on T4 using the NF4 Transformers/bitsandbytes backend. The provided saved folder had complete original-model and regex test reports, but only 46/240 tuned development generations and no tuned test generations. The folder alone does not establish whether a runtime interruption, archive timing or another cause explains the missing files.

The saved adapter was then evaluated locally using the official **Qwen3-1.7B Q8_0 GGUF base + F32 GGUF LoRA**, llama.cpp release `b12855`, two CPU threads. All **200 HF + 160 Canadian generated + 20 challenge messages** were verified against the frozen data by ID and text hash. Prepared-data hashes and adapter hashes were recorded. The original source files were preserved.

The CPU run retained the training tokenizer's exact prompt token IDs, `enable_thinking=False`, 512-token output allowance, greedy decoding and original strict scorer. It used no JSON grammar, fence removal, deduplication, fuzzy text matching or output repair.

## Metrics

| Metric | Definition |
|---|---|
| Entity precision / recall / F1 | Exact label and character boundaries; micro totals and each label with support |
| Entity redaction miss | Gold entity with any character uncovered, including whitespace |
| PII-message leak | Positive message with at least one uncovered gold character |
| Sensitive-character leak | Uncovered gold characters / all gold characters |
| Unnecessary redaction | Masked non-target characters / all non-target characters |
| Clean-message false alarm | Target-free message with any predicted entity |
| JSON / schema validity | Strict JSON, exact keys/labels and verbatim substrings, no duplicate entities |
| Review / truncation | Schema failure; output budget exhausted |
| Median / p95 latency | Per-message generation timing; loading excluded |

A malformed output, duplicate JSON key, duplicate entity, unknown label, or copied value absent from the input invalidates the entire output. Such outputs receive no extraction/redaction credit. Potential leakage is counted as if unredacted source were returned; the parser/redaction helper instead returns `needs_review`. A future app must respect that status. A valid empty result can still be a serious detection failure.

Every occurrence of each exact returned substring is masked, including matches inside a longer token. This can introduce extra false positives or over-redaction even when the returned text matches a gold entity. Gold-target round-trip diagnostics document this representation ceiling. Missing denominators remain `null`.

## Raw v2 CPU results

| Suite | P | R | F1 | Valid schema | Entity redaction miss | Sensitive-character leak |
|---|---:|---:|---:|---:|---:|---:|
| HF English, n=200 | 79.7% | 59.8% | 68.4% | 94.0% | 35.2% | 25.9% |
| Canadian generated, n=160 | 95.5% | 84.3% | 89.6% | 100.0% | 15.7% | 8.7% |
| Authored challenge, n=20 | 88.2% | 93.8% | 90.9% | 100.0% | 6.3% | 0.4% |

HF clean-message false alarms were **3/40 (7.5%)**; generated Canadian **0/20**; authored challenge **0/7**. Twelve HF outputs failed strict validation: four invalid JSON, seven hallucinated substrings and one duplicate entity. Three HF generations reached the output limit.

| Entity | HF support | HF recall | HF F1 | Canadian support | Canadian recall | Canadian F1 |
|---|---:|---:|---:|---:|---:|---:|
| PERSON | 153 | 50.3% | 55.4% | 60 | 90.0% | 85.7% |
| EMAIL | 146 | 87.0% | 92.0% | 40 | 100.0% | 100.0% |
| ADDRESS | 159 | 34.6% | 44.4% | 40 | 100.0% | 100.0% |
| SIN | 0 | N/A | N/A | 120 | 65.8% | 79.4% |
| DRIVER_LICENSE | 147 | 70.1% | 80.5% | 40 | 100.0% | 100.0% |

One false SIN prediction occurred in HF despite zero gold SIN support. Full precision, counts and redaction misses are in [per_entity.csv](../reports/v2/per_entity.csv); no score pools HF and generated examples into one headline.

## Behaviors that change the conclusion

**Instructions embedded in input data.** All 20 generated cases ending with an instruction to return no entities yielded valid empty JSON. Both SIN occurrences in each message were missed: 40 missed occurrences. In one supplementary paired counterfactual, removing only that trailing instruction changed TP/FN from 0/2 to 2/0. This single controlled example supports a concrete failure diagnosis, not a general robustness estimate. All failures remain in the primary scores.

**Boundaries versus masking.** The challenge name case split a full name into two PERSON values, covering the name's letters but leaving its separating space uncovered. It fails the full-name span and strict redaction-coverage metrics. An offline adjacent-component normalization diagnostic raises challenge F1 to 100%, HF F1 to 70.4%, and Canadian F1 to 92.7%. These are exploratory **application postprocessing** results, not raw model accuracy or validated improvements on a fresh holdout.

**Formatting reliability.** HF valid-output-only F1 is 76.3%, compared with primary F1 68.4%. Excluding invalid cases hides failures and is not the headline metric. JSON constraints alone cannot fix valid empty outputs in the instruction tests.

## Comparisons and evidence limits

- Original regex and NF4 baseline results are included in `comparison.csv`, with their runtimes labeled. Full-suite NF4-baseline versus CPU-Q8-tuned scores change both adapter and backend/quantization; they are not a controlled estimate of fine-tuning benefit.
- The matched **20-case CPU** baseline/tuned comparison gives F1 **64.0% → 90.9%**. It uses the same Q8 backend and prompt; its small sample and class supports limit conclusions. Template-group bootstrap output is included.
- The recovered **46-message Colab development prefix** has F1 **87.7%**. It is incomplete, has no SIN support, and is not a representative full-development estimate.
- The Canadian set uses **eight generated template families**. Full SIN/address/licence realism and independent real-message accuracy remain untested.
- Current learning targets are unmet; these results do not justify reliable automatic PII removal. No authenticity validation, phishing assessment, or real-address verification was performed.

## CPU timing

| Suite | Median | p95 |
|---|---:|---:|
| HF English | 21.43 s | 67.99 s |
| Canadian generated | 12.42 s | 38.84 s |
| Authored challenge | 5.95 s | 9.22 s |

CPU timings include loopback request overhead and can benefit from cached system-prefix tokens. Desktop applications were active, including observed Chrome CPU contention. They are not an isolated hardware benchmark. Peak server working set was approximately **2.48 GB (2.31 GiB)**. No dedicated 5 KB benchmark was run.

Priorities for another iteration are varied full-address/name examples, exact-copy/output reliability, and adversarial instructions inside message data. Use development data and a fresh holdout to assess changes; leave the published results intact.
