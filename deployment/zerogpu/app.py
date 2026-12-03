"""Space entrypoint. Import spaces before any torch/Transformers/PEFT imports."""
import os
from pathlib import Path
import sys

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import spaces

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from app_backend import BackendError
from deployment_app import build_app, launch_options, private_paths
from ettin_process import CpuWorkerEngine
from zerogpu_backend import (ZeroGpuEngine, UnavailableZeroGpuEngine, deployment_settings,
    fetch_artifacts, generate_tokens, load_config, load_model)

CONFIG = load_config()
try:
    deployment_settings()
except BackendError:
    ENGINE = UnavailableZeroGpuEngine()
else:
    ADAPTER_DIR, TOKENIZER_PATH = fetch_artifacts(CONFIG)
    MODEL = load_model(CONFIG, ADAPTER_DIR)

    @spaces.GPU(duration=CONFIG["gpu_duration_seconds"])
    def run_on_gpu(token_ids):
        return generate_tokens(MODEL, TOKENIZER_PATH, token_ids, CONFIG)

    ENGINE = ZeroGpuEngine(run_on_gpu, TOKENIZER_PATH, CONFIG)

if __name__ == "__main__":
    ENGINES = {"ettin": CpuWorkerEngine(), "qwen": ENGINE}
    app = build_app(ENGINES)
    # The private Hub cache, including adapter files and auth metadata, must never be file-served.
    private_cache = Path(os.getenv("HF_HOME", str(Path.home() / ".cache/huggingface"))).resolve()
    app.launch(server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("PORT", "7860")), blocked_paths=sorted(set([str(private_cache), *private_paths(ENGINES)])), **launch_options())
