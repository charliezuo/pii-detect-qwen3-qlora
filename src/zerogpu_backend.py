"""ZeroGPU helpers; no CUDA initialization occurs merely by importing this file."""
from __future__ import annotations
import json
import os
from pathlib import Path
import re
import time

from app_backend import BackendError, PROJECT, checked_file, render_training_prompt
from app_presenter import InputError, validate_input
from pii_core import SYSTEM_PROMPT, digest

RUNTIME_DESCRIPTION = "Transformers / PyTorch, BF16 Qwen3 base + original PEFT LoRA, Hugging Face ZeroGPU."
EVIDENCE_NOTICE = ("The table reports the completed CPU Q8 evaluation. This Space uses BF16 GPU inference, "
    "so its precision/recall may differ. The adapter and prompt are retained; a full matched GPU benchmark is not yet available.")


def load_config():
    config = json.loads((PROJECT / "configs/zerogpu_model.json").read_text(encoding="utf-8"))
    if digest(SYSTEM_PROMPT) != config["policy_hash"]:
        raise BackendError("The app policy does not match the trained adapter.")
    return config


def deployment_settings(environ=None):
    env = os.environ if environ is None else environ
    repo, revision = env.get("PII_ADAPTER_REPO_ID", ""), env.get("PII_ADAPTER_REVISION", "")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise BackendError("The private adapter repository and immutable revision are not configured.")
    if not env.get("HF_TOKEN"):
        raise BackendError("Private adapter access is not configured. The owner must set the HF_TOKEN Space secret.")
    return repo, revision, env["HF_TOKEN"]


def fetch_artifacts(config, environ=None):
    from huggingface_hub import hf_hub_download
    repo, revision, token = deployment_settings(environ)
    adapter_dir = fetch_private_adapter(repo, revision, token, config, environ)
    tokenizer_path = hf_hub_download(config["model_id"], "tokenizer.json", revision=config["model_revision"], token=False)
    tokenizer_path = checked_file(tokenizer_path, config["tokenizer_sha256"])
    return adapter_dir, tokenizer_path


def fetch_private_adapter(repo, revision, token, config, environ=None):
    """Download two immutable, hash-pinned files without relying on HEAD metadata.

    The hosted redirect for these private files can lose X-Repo-Commit. The
    immutable URL plus known content digest supplies the required identity check.
    HTTPX strips Authorization on cross-origin redirects; TLS remains verified.
    """
    import httpx
    from huggingface_hub import hf_hub_url
    env = os.environ if environ is None else environ
    cache = Path(env.get("HF_HOME", str(Path.home() / ".cache/huggingface")))
    directory = cache / "pii-verified-adapter" / revision
    directory.mkdir(parents=True, exist_ok=True)
    sizes = {"adapter_model.safetensors": 34_916_720, "adapter_config.json": 926}
    with httpx.Client(follow_redirects=True, timeout=60) as client:
        for name, expected in config["adapter_files"].items():
            target = directory / name
            if target.is_file():
                try:
                    checked_file(target, expected)
                    continue
                except BackendError:
                    pass
            temporary = directory / (name + ".partial")
            try:
                url = hf_hub_url(repo, name, revision=revision)
                with client.stream("GET", url, headers={"Authorization": "Bearer " + token}) as response:
                    response.raise_for_status()
                    total = 0
                    with temporary.open("wb") as destination:
                        for chunk in response.iter_bytes(1024 * 1024):
                            total += len(chunk)
                            if total > sizes[name]:
                                raise BackendError("Adapter download exceeded the verified file size.")
                            destination.write(chunk)
                checked_file(temporary, expected)
                temporary.replace(target)
            except Exception:
                temporary.unlink(missing_ok=True)
                raise BackendError("Private adapter download or integrity verification failed. Check the Space secret and host connectivity.") from None
    return directory


def load_model(config, adapter_dir):
    """Called at module startup after importing spaces, following ZeroGPU's CUDA emulation contract."""
    import torch
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    base = AutoModelForCausalLM.from_pretrained(config["model_id"], revision=config["model_revision"],
        dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa",
        use_safetensors=True, trust_remote_code=False, token=False)
    # The safetensors reader must use CPU at startup: unlike torch.to(), its
    # direct CUDA load bypasses ZeroGPU's startup emulation. Placement still
    # happens at module startup, before GPU-decorated requests.
    model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False,
        autocast_adapter_dtype=False, torch_device="cpu", strict_adapter_check="error")
    model.to("cuda")
    model.eval()
    model.requires_grad_(False)
    return model


def generate_tokens(model, tokenizer_path, token_ids, config):
    """Invoke only inside a spaces.GPU function. No persistent per-request model cache."""
    import torch
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    ids = mask = output = None
    try:
        torch.cuda.synchronize()
        start = time.perf_counter()
        ids = torch.tensor([token_ids], dtype=torch.long, device="cuda")
        mask = torch.ones_like(ids)
        with torch.inference_mode():
            output = model.generate(input_ids=ids, attention_mask=mask,
                max_new_tokens=config["max_new_tokens"], do_sample=False, use_cache=True,
                pad_token_id=tokenizer.token_to_id("<|endoftext|>"),
                return_dict_in_generate=False)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        generated = output[0, len(token_ids):].tolist()
        eos = model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        return {"raw": tokenizer.decode(generated, skip_special_tokens=True), "latency_s": elapsed,
            "input_tokens": len(token_ids), "output_tokens": len(generated), "format": config["runtime_format"],
            "generation_truncated": len(generated) >= config["max_new_tokens"] and (not generated or generated[-1] not in eos_ids)}
    finally:
        del output, ids, mask, tokenizer
        # generate() uses a request-local KV cache. No past_key_values is retained or passed to the next request.
        torch.cuda.empty_cache()


class ZeroGpuEngine:
    configured = True
    runtime_description = RUNTIME_DESCRIPTION
    evidence_notice = EVIDENCE_NOTICE
    def __init__(self, callback, tokenizer_path, config):
        self.callback, self.tokenizer_path, self.config = callback, tokenizer_path, config

    def predict(self, text):
        validate_input(text)
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        tokens = tokenizer.encode(render_training_prompt(text), add_special_tokens=False).ids
        del tokenizer
        if len(tokens) + self.config["max_new_tokens"] > self.config["context_tokens"]:
            raise InputError("The message exceeds the supported token length. Shorten it; input is never silently truncated.")
        try:
            result = self.callback(tokens)
        except Exception as error:
            # Operational diagnostics contain class/stack locations only, never
            # exception messages (which could contain submitted text).
            import traceback
            underlying = getattr(error, "exception", error)
            detail = getattr(error, "detail", {})
            remote_stack = detail.get("traceback", "") if isinstance(detail, dict) else ""
            frames = re.findall(r'File "([^"\n]+)", line (\d+), in ([^\n]+)', remote_stack)
            if not frames:
                frames = [(Path(f.filename).name, f.lineno, f.name) for f in traceback.extract_tb(error.__traceback__)[-8:]]
            category = type(error).__name__
            print("ZeroGPU failure diagnostic: " + json.dumps({"category": category,
                "underlying": type(underlying).__name__, "frames": frames}), flush=True)
            if category == "ZeroGPUQuotaExceeded":
                message = "Your Hugging Face GPU quota is exhausted or below this request's reservation. Check your quota and retry after it resets."
            elif category == "ZeroGPUQueueTimeout":
                message = "The shared GPU queue timed out. Please try again later."
            else:
                message = "The ZeroGPU request could not complete. Please try again later; the owner can inspect the non-secret error category in container logs."
            raise BackendError(message) from None
        result.update(model_revision=self.config["model_revision"], backend="Hugging Face ZeroGPU")
        return result


class UnavailableZeroGpuEngine:
    configured = False
    runtime_description = RUNTIME_DESCRIPTION
    evidence_notice = EVIDENCE_NOTICE
