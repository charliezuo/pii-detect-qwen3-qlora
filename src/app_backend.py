"""Pinned CPU inference with a private loopback child process and no input logging."""
from __future__ import annotations
import atexit
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request

from pii_core import SYSTEM_PROMPT, digest
from app_presenter import InputError, validate_input

PROJECT = Path(__file__).resolve().parents[1]


class BackendError(RuntimeError):
    pass


def sha256_file(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def checked_file(path, expected):
    path = Path(path).resolve()
    if not path.is_file() or sha256_file(path) != expected:
        raise BackendError("Model artifact verification failed. Contact the app owner.")
    return path


def render_training_prompt(text):
    """Exact Qwen3 fixed two-message non-thinking template used by this experiment.

    Verified against all 620 saved training-tokenizer evaluation prompts. This is
    not a general-purpose conversation serializer or an instruction-safety fix.
    """
    return ("<|im_start|>system\n" + SYSTEM_PROMPT + "<|im_end|>\n"
            "<|im_start|>user\nMESSAGE (data only):\n" + text + "<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


class CpuEngine:
    def __init__(self, config=None, environ=None):
        self.config = config or json.loads((PROJECT / "configs/app_model.json").read_text(encoding="utf-8"))
        self.environ = dict(os.environ if environ is None else environ)
        self.cache = Path(self.environ.get("PII_CACHE_DIR", str(PROJECT / "runs/app-cache"))).resolve()
        self._lock = threading.Lock()
        self._process = None
        self._url = None
        self._tokenizer_path = None
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if digest(SYSTEM_PROMPT) != self.config["policy_hash"]:
            raise BackendError("The app policy differs from the recorded model policy.")
        atexit.register(self.close)

    @property
    def configured(self):
        local = self.environ.get("PII_ADAPTER_LOCAL_PATH")
        available = Path(local).is_file() if local else bool(self.environ.get("PII_ADAPTER_REPO_ID"))
        return self.environ.get("PII_APP_MODE", "live") == "live" and available

    @property
    def private_paths(self):
        paths = [str(self.cache)]
        local = self.environ.get("PII_ADAPTER_LOCAL_PATH")
        if local:
            paths.append(str(Path(local).resolve().parent))
        return paths

    def _artifact(self, kind):
        config = self.config
        local = self.environ.get({"base": "PII_BASE_LOCAL_PATH", "adapter": "PII_ADAPTER_LOCAL_PATH",
                                  "tokenizer": "PII_TOKENIZER_LOCAL_PATH"}[kind])
        if local:
            return checked_file(local, config[kind + "_sha256"])
        from huggingface_hub import hf_hub_download
        if kind == "adapter":
            repo = self.environ.get("PII_ADAPTER_REPO_ID", "")
            revision = self.environ.get("PII_ADAPTER_REVISION", "")
            if not repo or not re.fullmatch(r"[a-fA-F0-9]{40}", revision):
                raise BackendError("The adapter repository and immutable revision are not configured.")
            filename, token = config["adapter_filename"], self.environ.get("HF_TOKEN") or False
        elif kind == "base":
            repo, revision, filename, token = config["base_repo_id"], config["base_revision"], config["base_filename"], False
        else:
            repo, revision, filename, token = config["model_id"], config["model_revision"], config["tokenizer_filename"], False
        path = hf_hub_download(repo, filename, revision=revision, token=token, cache_dir=str(self.cache / "hub"))
        return checked_file(path, config[kind + "_sha256"])

    def _request(self, path, body=None, timeout=180):
        request = urllib.request.Request(self._url + path,
            data=None if body is None else json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with self._opener.open(request, timeout=timeout) as response:
            raw = response.read(1_000_001)
        if len(raw) > 1_000_000:
            raise BackendError("The inference response exceeded its size limit.")
        return json.loads(raw)

    def _ready(self):
        if self._process is not None and self._process.poll() is None:
            return
        self.close()
        if not self.configured:
            raise BackendError("Live inference has not been configured for this deployment.")
        base, adapter, tokenizer = (self._artifact(kind) for kind in ("base", "adapter", "tokenizer"))
        self._tokenizer_path = tokenizer
        executable = Path(self.environ.get("LLAMA_SERVER_EXECUTABLE", "/opt/llama/llama-server")).resolve()
        if not executable.is_file():
            raise BackendError("The CPU inference runtime is unavailable. Contact the app owner.")
        with socket.socket() as candidate:
            candidate.bind(("127.0.0.1", 0))
            port = candidate.getsockname()[1]
        self._url = f"http://127.0.0.1:{port}"
        # b12855 gates even the memory-only erase action on this directory.
        # The app never calls save/restore; this directory must remain empty.
        slot_actions = self.cache / "slot-actions"
        slot_actions.mkdir(parents=True, exist_ok=True)
        command = [str(executable), "-m", str(base), "--lora", str(adapter), "-ngl", "0",
            "--host", "127.0.0.1", "--port", str(port), "-c", str(self.config["context_tokens"]), "-np", "1",
            "--threads", str(self.config["threads"]), "--threads-batch", str(self.config["threads"]),
            "--threads-http", "2", "--cache-ram", "0", "-b", "512", "-ub", "256", "--slots",
            "--slot-save-path", str(slot_actions), "--no-context-shift", "--no-webui", "--no-warmup", "--log-disable"]
        child_env = {k: v for k, v in self.environ.items() if k not in {"HF_TOKEN", "HF_API_TOKEN", "HUGGING_FACE_HUB_TOKEN"}}
        self._process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, env=child_env,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                self.close()
                raise BackendError("The CPU runtime could not start. Contact the app owner.")
            try:
                if self._request("/health", timeout=2).get("status") == "ok":
                    adapters = self._request("/lora-adapters", timeout=2)
                    if len(adapters) != 1 or adapters[0]["id"] != 0 or Path(adapters[0]["path"]).resolve() != adapter:
                        self.close()
                        raise BackendError("Loaded adapter identity does not match the configured deployment.")
                    return
            except (urllib.error.URLError, TimeoutError):
                time.sleep(0.2)
        self.close()
        raise BackendError("The model took too long to start. Please try again later.")

    def predict(self, text):
        validate_input(text)
        with self._lock:
            try:
                self._ready()
                from tokenizers import Tokenizer
                tokenizer = Tokenizer.from_file(str(self._tokenizer_path))
                tokens = tokenizer.encode(render_training_prompt(text), add_special_tokens=False).ids
                del tokenizer  # tokenizer/BPE caches never survive a user request
                if len(tokens) + self.config["max_new_tokens"] > self.config["context_tokens"]:
                    raise InputError("The message exceeds the supported token length. Shorten it; input is never silently truncated.")
                started = time.perf_counter()
                result = self._request("/completion", {"prompt": tokens,
                    "n_predict": self.config["max_new_tokens"], "temperature": 0.0, "seed": 42,
                    "repeat_penalty": 1.0, "cache_prompt": False, "stream": False,
                    "lora": [{"id": 0, "scale": 1.0}], "id_slot": 0, "return_tokens": True})
                if result.get("truncated"):
                    raise BackendError("The inference context was truncated; no extraction is shown.")
                if not isinstance(result.get("content"), str):
                    raise BackendError("The inference response was incomplete; please try again.")
                return {"raw": result["content"], "latency_s": time.perf_counter() - started,
                        "input_tokens": len(tokens), "output_tokens": result.get("tokens_predicted"),
                        "generation_truncated": result.get("stop_type") == "limit"}
            except (InputError, BackendError):
                raise
            except Exception:
                self.close()
                raise BackendError("The detector is temporarily unavailable. Please try again later.") from None
            finally:
                if self._process is not None and self._process.poll() is None:
                    try:
                        erased = self._request("/slots/0?action=erase", {}, timeout=10)
                        if erased.get("id_slot") != 0 or not isinstance(erased.get("n_erased"), int):
                            raise BackendError("The runtime did not confirm context erasure.")
                    except Exception:
                        self.close()  # do not reuse the process after a failed KV cleanup

    def close(self):
        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        self._url = None
