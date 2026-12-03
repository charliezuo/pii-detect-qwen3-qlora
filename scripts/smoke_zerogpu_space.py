"""Start the staged Space with no credentials: evaluation loads, inference stays disabled."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

from publish_zerogpu import source_payload, write_payload


def main():
    with tempfile.TemporaryDirectory(prefix="pii-space-") as directory:
        root = Path(directory)
        write_payload(source_payload(), root)
        with socket.socket() as candidate:
            candidate.bind(("127.0.0.1", 0))
            port = candidate.getsockname()[1]
        env = dict(os.environ, HF_TOKEN="", PII_ADAPTER_REPO_ID="", PII_ADAPTER_REVISION="",
            PII_ETTIN_REPO_ID="", PII_ETTIN_REVISION="", PII_ETTIN_LOCAL_DIR="",
            HF_HOME=str(root / "private-cache"), GRADIO_SERVER_NAME="127.0.0.1", PORT=str(port))
        with (root / "startup.log").open("w+") as log:
            process = subprocess.Popen([sys.executable, "-B", str(root / "app.py")], env=env, stdout=log, stderr=log)
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                for _ in range(90):
                    if process.poll() is not None:
                        log.seek(0)
                        raise RuntimeError(log.read())
                    try:
                        with opener.open(f"http://127.0.0.1:{port}/config", timeout=2) as response:
                            config = json.load(response)
                        break
                    except OSError:
                        time.sleep(.5)
                else:
                    raise RuntimeError("Space startup timed out.")
                assert config["title"] == "PII Lab · Ettin + Qwen"
                assert any(c["type"] == "button" and c["props"].get("value") == "Analyze" and not c["props"]["interactive"] for c in config["components"])
                serialized = json.dumps(config)
                assert "CPU Q8 evaluation" in serialized and "final holdout remains reserved" in serialized
                print("PASS: staged ZeroGPU Space starts without credentials, labels CPU evidence separately and disables live inference. No GPU or trained model was loaded.")
            finally:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == "__main__":
    main()
