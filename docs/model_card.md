# Model card: Qwen3-1.7B PII QLoRA v2

## Identity and scope

**Description:** a rank-8 QLoRA adapter for `Qwen/Qwen3-1.7B`, supervised to extract PERSON, EMAIL, ADDRESS, Canadian SIN and DRIVER_LICENSE from English messages as JSON. The base is a causal language model, not a dedicated token-classification architecture. Training data: selected AI4Privacy English records plus generated Canadian fixtures.

The adapter is not a standalone model. Training used an NF4 frozen backbone with FP16 compute on T4; the CPU deployment evaluated here uses the official Q8_0 base with an F32-converted adapter. Conversion does not create a new training experiment or guarantee bit-identical outputs across backends.

## Output contract

```json
{"entities":[{"label":"EMAIL","text":"review@example.org"}]}
```

Text must be an exact input substring; distinct `(label, text)` pairs appear once. The application masks all exact occurrences. Empty valid JSON is `{"entities":[]}`. Strict parser failures require review and must not fall back to returning an apparently sanitized source message.

Offsets in prepared data and scoring are Python Unicode character offsets, with exclusive ends. They are not UTF-8 byte offsets or tokenizer positions.

## Intended use

Personal research, error analysis, learning about parameter-efficient fine-tuning, and demonstrations on generated examples subject to applicable terms. The measured experiment is a reference for evaluating behavior, not a privacy certification.

## Limitations

- HF exact-span F1 68.4%, address recall 34.6%, and strict-output validity 94.0% leave significant failures.
- Canadian SIN recall 65.8%; all 20 trailing-instruction generated cases missed their SINs.
- Generated Canadian examples cover limited templates and do not establish performance on real Canadian communications or provincial licence formats.
- Source English data has US/UK social-number context; those labels are not equivalent to Canadian SIN.
- Names, standalone address components, multilingual names within English messages, repeated substrings and unusual formatting can cause misses, boundary errors or extra masking.
- SIN detection does not confirm an assigned/valid SIN; licence detection does not confirm a genuine licence; an address span does not confirm a real address. Email detection does not establish sender authenticity or absence of phishing.

## Distribution and licensing

No adapter, base-model weights, raw HF records, prepared data or row-level prediction/error logs are distributed in this repository. Consult [third-party notices](../THIRD_PARTY_NOTICES.md) for applicable artifact rights before distribution or public serving.

Aggregate performance, training configuration and provenance are under `reports/v2/` and `configs/`. Future experiments or serving optimizations must be labeled separately and evaluated on a suitable holdout.
