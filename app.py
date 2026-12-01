"""CPU Gradio entrypoint for local use and Hugging Face Docker Spaces."""
import os
from pathlib import Path
import signal
import sys

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from app_backend import CpuEngine
from gradio_app import build_app, launch_options


def main():
    engine = CpuEngine()
    def shutdown(*_):
        engine.close()
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, shutdown)
    app = build_app(engine)
    try:
        app.launch(server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
                   server_port=int(os.getenv("PORT", "7860")),
                   blocked_paths=engine.private_paths, **launch_options())
    finally:
        engine.close()


if __name__ == "__main__":
    main()
