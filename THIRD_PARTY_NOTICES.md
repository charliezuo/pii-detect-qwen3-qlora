# Third-party notices and distribution boundary

## Qwen

Base model: [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), published under [Apache-2.0](https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/LICENSE). The official CPU base used for evaluation is [Qwen/Qwen3-1.7B-GGUF](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF). No Qwen weights are bundled here. Their applicable terms continue to apply to any separate download.

## Ettin

The separate encoder experiment uses [jhu-clsp/ettin-encoder-68m](https://huggingface.co/jhu-clsp/ettin-encoder-68m), whose model card declares the MIT license. Its immutable revision is recorded in `configs/ettin_reference.json`. No Ettin weights are bundled. Dataset terms below continue to apply to training and any later distribution or serving of derived weights.

## AI4Privacy

Dataset: [ai4privacy/pii-masking-300k](https://huggingface.co/datasets/ai4privacy/pii-masking-300k). Training used the pinned revision in `configs/v2_experiment.json`; consult [its license](https://huggingface.co/datasets/ai4privacy/pii-masking-300k/blob/c8c77895a005822682b66ab547fc0422579bc1d3/LICENSE.md) and [current terms](https://huggingface.co/datasets/ai4privacy/pii-masking-300k/blob/main/LICENSE.md).

The stated terms limit use to academic/non-commercial purposes and require explicit permission for redistribution and derivative works. They are not a blanket open-data license. No claim is made that publication or public serving of an adapter trained on the dataset is automatically authorized. Obtain clarification/permission from AI4Privacy for the intended distribution or serving use.

This repository publishes original implementation and aggregate experimental facts. It excludes raw HF data, frozen prepared examples, row-level model outputs/errors, model weights, checkpoints and private credentials. It does not sublicense dataset or trained-model rights.

## Software

The project uses Hugging Face Transformers, PEFT, Accelerate, Datasets, bitsandbytes, PyTorch and llama.cpp. Those dependencies have their own licenses and are installed/downloaded separately. No third-party runtime binaries are bundled.

Generated Canadian fixture templates and authored behavioral cases in the original project code are explicitly identified as generated examples, not verified Canadian administrative records.
