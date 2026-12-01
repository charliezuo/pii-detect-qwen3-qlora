import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("zerogpu_publisher", ROOT / "scripts/publish_zerogpu.py")
publisher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publisher)


class MissingRepository(Exception):
    pass


class ZeroGpuPublisherTests(unittest.TestCase):
    def setUp(self):
        hub = types.ModuleType("huggingface_hub")
        hub.CommitOperationAdd = lambda **kw: kw
        errors = types.ModuleType("huggingface_hub.errors")
        errors.RepositoryNotFoundError = MissingRepository
        patched = patch.dict(sys.modules, {"huggingface_hub": hub, "huggingface_hub.errors": errors})
        patched.start()
        self.addCleanup(patched.stop)
        self.api = Mock()
        self.api.whoami.return_value = {"name": "example"}
        self.api.space_info.return_value = types.SimpleNamespace(sdk="gradio", sha="source-old")
        self.api.get_space_runtime.return_value = types.SimpleNamespace(requested_hardware="zero-a10g")
        self.api.list_repo_files.return_value = ["README.md", ".gitattributes"]
        self.api.model_info.return_value = types.SimpleNamespace(private=True, sha="adapter-old")
        self.api.create_commit.side_effect = [types.SimpleNamespace(oid="adapter-new"), types.SimpleNamespace(oid="source-new")]

    def publish(self):
        return publisher.publish(self.api, "example/pii", "example/private-adapter",
            {"adapter_model.safetensors": b"test-only"}, {"app.py": b"source"})

    def test_public_source_payload_contains_no_weights(self):
        files = publisher.source_payload()
        self.assertFalse(any(name.endswith((".safetensors", ".gguf", ".bin")) for name in files))
        self.assertIn("requirements.txt", files)
        self.assertEqual(files["app.py"], ROOT / "deployment/zerogpu/app.py")

    def test_wrong_owner_and_non_zerogpu_do_not_upload(self):
        self.api.whoami.return_value = {"name": "other"}
        with self.assertRaises(RuntimeError):
            self.publish()
        self.api.whoami.return_value = {"name": "example"}
        self.api.get_space_runtime.return_value.requested_hardware = "t4-small"
        with self.assertRaises(RuntimeError):
            self.publish()
        self.api.create_commit.assert_not_called()
        self.api.request_space_hardware.assert_not_called()

    def test_public_adapter_repo_is_never_uploaded_or_changed(self):
        self.api.model_info.return_value.private = False
        with self.assertRaises(RuntimeError):
            self.publish()
        self.api.create_commit.assert_not_called()
        self.api.update_repo_visibility.assert_not_called()

    def test_private_visibility_is_rechecked_before_adapter_upload(self):
        self.api.model_info.side_effect = [types.SimpleNamespace(private=True, sha="a"), types.SimpleNamespace(private=False, sha="b")]
        with self.assertRaises(RuntimeError):
            self.publish()
        self.api.create_commit.assert_not_called()

    def test_separate_private_adapter_and_public_source_commits_no_login_secret_copy(self):
        result = self.publish()
        commits = self.api.create_commit.call_args_list
        self.assertEqual(commits[0].args, ("example/private-adapter",))
        self.assertEqual(commits[0].kwargs["repo_type"], "model")
        self.assertEqual(commits[1].args, ("example/pii",))
        self.assertEqual(commits[1].kwargs["operations"][0]["path_in_repo"], "app.py")
        self.api.add_space_secret.assert_not_called()
        self.assertEqual(result["adapter_revision"], "adapter-new")
        self.api.add_space_variable.assert_any_call("example/pii", key="PII_ADAPTER_REVISION", value="adapter-new")
