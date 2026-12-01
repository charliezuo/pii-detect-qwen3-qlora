"""Publication boundaries use mocks; no credentials, network or uploads."""
import importlib.util
import io
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("space_publisher", ROOT / "scripts/publish_space.py")
publisher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publisher)


class MissingRepository(Exception):
    pass


class SpacePublisherTests(unittest.TestCase):
    def setUp(self):
        hub = types.ModuleType("huggingface_hub")
        hub.CommitOperationAdd = lambda **kw: kw
        hub.SpaceHardware = types.SimpleNamespace(CPU_BASIC="cpu-basic")
        errors = types.ModuleType("huggingface_hub.errors")
        errors.RepositoryNotFoundError = MissingRepository
        self.modules = patch.dict(sys.modules, {"huggingface_hub": hub, "huggingface_hub.errors": errors})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.api = Mock()
        self.api.whoami.return_value = {"name": "example-owner", "isPro": True}
        self.api.space_info.return_value = types.SimpleNamespace(visibility="protected", sdk="docker", sha="old")
        self.api.list_repo_files.return_value = ["README.md", ".gitattributes"]
        self.api.get_space_runtime.return_value = types.SimpleNamespace(requested_hardware="cpu-basic")
        self.api.create_commit.return_value = types.SimpleNamespace(oid="new")

    def publish(self):
        return publisher.publish(self.api, "example-owner", "pii-demo", {"README.md": b"demo"})

    def test_wrong_owner_and_missing_pro_stop_before_creation(self):
        for identity in ({"name": "someone-else", "isPro": True}, {"name": "example-owner", "isPro": False}):
            self.api.whoami.return_value = identity
            with self.assertRaises(RuntimeError):
                self.publish()
        self.api.space_info.assert_not_called()
        self.api.create_repo.assert_not_called()
        self.api.create_commit.assert_not_called()

    def test_public_space_and_paid_hardware_are_not_changed_or_uploaded(self):
        self.api.space_info.return_value.visibility = "public"
        with self.assertRaises(RuntimeError):
            self.publish()
        self.api.space_info.return_value.visibility = "protected"
        self.api.get_space_runtime.return_value.requested_hardware = "t4-small"
        with self.assertRaises(RuntimeError):
            self.publish()
        self.api.create_commit.assert_not_called()
        self.api.request_space_hardware.assert_not_called()

    def test_visibility_is_rechecked_immediately_before_commit(self):
        self.api.space_info.side_effect = [types.SimpleNamespace(visibility="protected", sdk="docker", sha="old"),
                                           types.SimpleNamespace(visibility="public", sdk="docker", sha="old")]
        with self.assertRaises(RuntimeError):
            self.publish()
        self.api.create_commit.assert_not_called()

    def test_new_space_uses_only_protected_cpu_basic_and_parent_guard(self):
        info = self.api.space_info.return_value
        self.api.space_info.side_effect = [MissingRepository(), info, info]
        result = self.publish()
        self.assertEqual(result["visibility"], "protected")
        self.api.create_repo.assert_called_once_with("example-owner/pii-demo", repo_type="space",
            visibility="protected", space_sdk="docker", space_hardware="cpu-basic")
        args = self.api.create_commit.call_args.kwargs
        self.assertEqual(args["parent_commit"], "old")
        self.assertIsInstance(args["operations"][0]["path_or_fileobj"], io.BytesIO)

    def test_unrelated_space_is_not_overwritten(self):
        self.api.list_repo_files.return_value = ["README.md", "other_app.py"]
        with self.assertRaises(RuntimeError):
            self.publish()
        self.api.create_commit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
