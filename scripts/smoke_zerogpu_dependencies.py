"""Check actual PyTorch/Transformers/PEFT compatibility with a tiny random CPU model.

This downloads no model weights and does not establish ZeroGPU or PII accuracy.
"""
import spaces  # must precede torch
import torch
import tempfile
from transformers import Qwen3Config, Qwen3ForCausalLM
from peft import LoraConfig, PeftModel, get_peft_model

config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
    num_attention_heads=2, num_key_value_heads=2, head_dim=16, max_position_embeddings=128,
    bos_token_id=1, eos_token_id=2, pad_token_id=0)
model = get_peft_model(Qwen3ForCausalLM(config),
    LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
with tempfile.TemporaryDirectory(prefix="pii-adapter-check-") as directory:
    model.save_pretrained(directory, safe_serialization=True)
    model = PeftModel.from_pretrained(Qwen3ForCausalLM(config), directory,
        torch_device="cpu", is_trainable=False, strict_adapter_check="error")
model.eval()
ids = torch.tensor([[1, 4, 5]])
with torch.inference_mode():
    output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
        max_new_tokens=2, do_sample=False, use_cache=True, pad_token_id=0,
        return_dict_in_generate=False)
assert output.shape[0] == 1 and 3 < output.shape[1] <= 5
assert model.active_adapters == ["default"]
print("PASS: pinned libraries import and Qwen3 + PEFT LoRA greedy generation works on a tiny random CPU fixture. GPU serving and PII accuracy are not tested here.")
