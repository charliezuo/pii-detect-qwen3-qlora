"""Start the local Gradio app using already-downloaded CPU model artifacts."""
import argparse
import os
from pathlib import Path
import runpy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-server", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    for name in ("llama_server", "base", "adapter", "tokenizer"):
        if not getattr(args, name).is_file():
            parser.error(f"The {name.replace('_', ' ')} file does not exist.")
    if not 1024 <= args.port <= 65535:
        parser.error("Port must be between 1024 and 65535.")
    os.environ.update({"LLAMA_SERVER_EXECUTABLE": str(args.llama_server.resolve()),
        "PII_BASE_LOCAL_PATH": str(args.base.resolve()), "PII_ADAPTER_LOCAL_PATH": str(args.adapter.resolve()),
        "PII_TOKENIZER_LOCAL_PATH": str(args.tokenizer.resolve()), "PII_CACHE_DIR": str(args.cache.resolve()),
        "GRADIO_SERVER_NAME": "127.0.0.1", "PII_APP_MODE": "live", "PORT": str(args.port)})
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "app.py"), run_name="__main__")


if __name__ == "__main__":
    main()
