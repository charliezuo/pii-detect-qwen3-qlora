"""CPU Gradio entrypoint for local use and Hugging Face Docker Spaces."""
import os
from pathlib import Path
import signal
import sys

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from app_backend import CpuEngine
from deployment_app import build_app, launch_options, private_paths
from ettin_process import CpuWorkerEngine


def main():
    engine = CpuEngine()
    ettin = CpuWorkerEngine()
    engines = {"ettin": ettin, "qwen": engine}
    def shutdown(*_):
        engine.close()
        ettin.close()
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, shutdown)
    app = build_app(engines)
    try:
        app.launch(server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
                   server_port=int(os.getenv("PORT", "7860")),
                   blocked_paths=private_paths(engines), **launch_options())
    finally:
        engine.close()
        ettin.close()


if __name__ == "__main__":
    main()
