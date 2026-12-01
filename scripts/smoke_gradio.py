"""Exercise the actual Gradio HTTP API with a test-only deterministic engine."""
import json
import os
from pathlib import Path
import socket
import sys

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gradio_app import build_app, launch_options


class FixtureEngine:
    configured = True
    def predict(self, text):
        if text == "invalid":
            return {"raw": "not JSON"}
        if text == "empty":
            return {"raw": '{"entities":[]}'}
        return {"raw": '{"entities":[{"label":"EMAIL","text":"a@example.org"}]}', "latency_s": .01}


def main():
    from gradio_client import Client
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    app = build_app(FixtureEngine())
    try:
        app.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True, **launch_options())
        client = Client(f"http://127.0.0.1:{port}", verbose=False)
        result = client.predict("Email a@example.org; repeat a@example.org.", api_name="/detect")
        assert "Detected 2" in result[0], result
        assert "a@example.org" not in result[3]
        assert result[5]["status"] == "entities_detected"
        bad = client.predict("invalid", api_name="/detect")
        assert "Needs review" in bad[0] and bad[3] == ""
        empty = client.predict("empty", api_name="/detect")
        assert empty[5]["status"] == "no_entities_detected" and empty[3] == ""
        too_long = client.predict("x" * 5121, api_name="/detect")
        assert too_long[5]["status"] == "not_processed" and too_long[3] == ""
        print("PASS: live Gradio HTTP/queue contract, repeated spans, invalid/empty output handling and input bounds. Inference used only a test fixture.")
    finally:
        app.close()


if __name__ == "__main__":
    main()
