import types
import hashlib
import unittest
from unittest.mock import Mock, patch

from app_backend import BackendError
from app_presenter import InputError, present
from zerogpu_backend import ZeroGpuEngine, deployment_settings, fetch_private_adapter, load_config
from test_pii_core import test_directory


class ZeroGpuBackendTests(unittest.TestCase):
    def test_private_download_verifies_both_files_and_reuses_only_valid_cache(self):
        payloads = {"adapter_model.safetensors": b"test weights", "adapter_config.json": b"{}"}
        config = {"adapter_files": {n: hashlib.sha256(b).hexdigest() for n, b in payloads.items()}}
        hub = types.SimpleNamespace(hf_hub_url=lambda repo, name, revision: "https://huggingface.co/" + name)
        client = Mock()
        def stream(method, url, headers):
            self.assertEqual(method, "GET")
            self.assertEqual(headers["Authorization"], "Bearer test-only")
            response = Mock()
            response.iter_bytes.return_value = [payloads[url.rsplit("/", 1)[-1]]]
            return response_context(response)
        client.stream.side_effect = stream
        httpx = types.SimpleNamespace(Client=Mock(return_value=response_context(client)))
        with test_directory() as directory, patch.dict("sys.modules", {"httpx": httpx, "huggingface_hub": hub}):
            env = {"HF_HOME": str(directory)}
            result = fetch_private_adapter("example/private", "a" * 40, "test-only", config, env)
            self.assertEqual((result / "adapter_model.safetensors").read_bytes(), payloads["adapter_model.safetensors"])
            self.assertFalse(list(result.glob("*.partial")))
            fetch_private_adapter("example/private", "a" * 40, "test-only", config, env)
            self.assertEqual(client.stream.call_count, 2)

    def test_bad_private_download_is_not_committed_or_exposed_in_errors(self):
        config = {"adapter_files": {"adapter_model.safetensors": "0" * 64}}
        response = Mock()
        response.iter_bytes.return_value = [b"incorrect contents"]
        client = Mock()
        client.stream.return_value = response_context(response)
        httpx = types.SimpleNamespace(Client=Mock(return_value=response_context(client)))
        hub = types.SimpleNamespace(hf_hub_url=Mock(return_value="https://huggingface.co/fixture"))
        with test_directory() as directory, patch.dict("sys.modules", {"httpx": httpx, "huggingface_hub": hub}):
            with self.assertRaises(BackendError) as caught:
                fetch_private_adapter("example/private", "a" * 40, "test-only", config, {"HF_HOME": str(directory)})
            self.assertNotIn("test-only", str(caught.exception))
            self.assertFalse(list(directory.rglob("*.partial")))
            self.assertFalse(list(directory.rglob("*.safetensors")))

    def engine(self, token_count=10):
        tokenizer = Mock()
        tokenizer.encode.return_value.ids = list(range(token_count))
        fake = types.SimpleNamespace(Tokenizer=types.SimpleNamespace(from_file=Mock(return_value=tokenizer)))
        callback = Mock(return_value={"raw": '{"entities":[]}', "format": "BF16 base + original PEFT LoRA"})
        engine = ZeroGpuEngine(callback, "unused", load_config())
        return engine, callback, fake

    def test_invalid_or_oversize_input_does_not_allocate_gpu(self):
        engine, callback, _ = self.engine()
        for text in ("", "x" * 5121):
            with self.assertRaises(InputError):
                engine.predict(text)
        callback.assert_not_called()

    def test_context_overflow_is_rejected_before_gpu_allocation(self):
        engine, callback, fake = self.engine(token_count=3585)
        with patch.dict("sys.modules", {"tokenizers": fake}):
            with self.assertRaises(InputError):
                engine.predict("example")
        callback.assert_not_called()

    def test_request_sends_token_ids_and_preserves_empty_result_warning(self):
        engine, callback, fake = self.engine()
        with patch.dict("sys.modules", {"tokenizers": fake}):
            result = engine.predict("example")
        callback.assert_called_once_with(list(range(10)))
        shown = present("example", result)
        self.assertEqual(shown.status, "no_entities_detected")
        self.assertEqual(shown.redacted_text, "")
        self.assertEqual(shown.details["format"], "BF16 base + original PEFT LoRA")

    def test_gpu_errors_do_not_echo_inputs_or_credentials(self):
        engine, callback, fake = self.engine()
        callback.side_effect = RuntimeError("private input or credential from an upstream error")
        with patch.dict("sys.modules", {"tokenizers": fake}):
            with self.assertRaises(BackendError) as caught:
                engine.predict("example")
        self.assertNotIn("credential", str(caught.exception))

    def test_private_repo_requires_immutable_revision_and_secret(self):
        valid = {"PII_ADAPTER_REPO_ID": "example/private-adapter", "PII_ADAPTER_REVISION": "a" * 40, "HF_TOKEN": "test-only"}
        self.assertEqual(deployment_settings(valid), ("example/private-adapter", "a" * 40, "test-only"))
        for changed in ({"PII_ADAPTER_REVISION": "main"}, {"HF_TOKEN": ""}, {"PII_ADAPTER_REPO_ID": ""}):
            with self.assertRaises(BackendError):
                deployment_settings({**valid, **changed})


def response_context(value):
    context = Mock()
    context.__enter__ = Mock(return_value=value)
    context.__exit__ = Mock(return_value=False)
    return context
