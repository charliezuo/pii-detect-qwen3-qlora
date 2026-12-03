"""Prepare or publish source to an existing ZeroGPU Space; weights go only to a private model repo."""
import argparse
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from app_backend import checked_file
from zerogpu_backend import load_config

PROJECT_URL = "https://github.com/charliezuo/pii-detect-qwen3-qlora"
MARKER = "deployment/project_manifest.json"
SOURCE_FILES = ["src/pii_core.py", "src/app_backend.py", "src/app_presenter.py", "src/gradio_app.py",
    "src/zerogpu_backend.py", "configs/zerogpu_model.json", "reports/v2/cpu_tuned_report.json",
    "src/ettin_core.py", "src/ettin_policy.py", "src/ettin_backend.py", "src/deployment_app.py",
    "src/ettin_process.py", "src/ettin_worker.py",
    "configs/ettin_deployment.json", "reports/ettin/deployment_selection_report.json"]


def adapter_payload(directory):
    config = load_config()
    files = {name: checked_file(Path(directory) / name, sha) for name, sha in config["adapter_files"].items()}
    files["README.md"] = ("---\nbase_model: Qwen/Qwen3-1.7B\nlibrary_name: peft\n---\n\n"
        "# Qwen3 PII v2 private adapter\n\nOriginal v2 LoRA adapter. The base model is downloaded separately. "
        "No training records or prediction files are included. Applicable dataset/model terms are described at "
        + PROJECT_URL + "/blob/main/THIRD_PARTY_NOTICES.md. This repository does not grant additional artifact rights.\n").encode()
    files[MARKER] = json.dumps({"project": PROJECT_URL, "files": config["adapter_files"]}).encode()
    return files


def source_payload():
    files = {name: ROOT / name for name in SOURCE_FILES}
    files.update({"app.py": ROOT / "deployment/zerogpu/app.py", "README.md": ROOT / "deployment/zerogpu/README.md",
        "requirements.txt": ROOT / "requirements-zerogpu.txt"})
    files[MARKER] = json.dumps({"project": PROJECT_URL, "backend": "Ettin CPU + SIN policy / Qwen ZeroGPU BF16 + PEFT",
        "private_adapter": True, "private_ettin": True}).encode()
    return files


def ensure_project_repo(api, repo_id, repo_type, info):
    files = set(api.list_repo_files(repo_id, repo_type=repo_type))
    if MARKER not in files and files - {"README.md", ".gitattributes"}:
        raise RuntimeError("The destination contains unrelated work; no files were overwritten.")
    if MARKER in files:
        from huggingface_hub import hf_hub_download
        marker = json.loads(Path(hf_hub_download(repo_id, MARKER, repo_type=repo_type, token=api.token)).read_text())
        if marker.get("project") != PROJECT_URL:
            raise RuntimeError("The destination belongs to a different project.")


def commit_files(api, repo_id, repo_type, files, parent, message=None):
    from huggingface_hub import CommitOperationAdd
    operations = [CommitOperationAdd(path_in_repo=name,
        path_or_fileobj=value if isinstance(value, Path) else io.BytesIO(value)) for name, value in files.items()]
    return api.create_commit(repo_id, repo_type=repo_type, operations=operations, parent_commit=parent,
        commit_message=message or "Deploy verified Qwen3 PII v2 " + ("private adapter" if repo_type == "model" else "ZeroGPU app"))


def publish(api, space_id, adapter_repo, adapter_files, source_files):
    from huggingface_hub.errors import RepositoryNotFoundError
    owner = space_id.split("/")[0]
    if api.whoami()["name"] != owner or adapter_repo.split("/")[0] != owner:
        raise RuntimeError("The authenticated user must own both deployment repositories.")
    space = api.space_info(space_id)
    runtime = api.get_space_runtime(space_id)
    hardware = getattr(runtime, "requested_hardware", None) or getattr(runtime, "hardware", None)
    if space.sdk != "gradio" or str(getattr(hardware, "value", hardware)) != "zero-a10g":
        raise RuntimeError("The existing Space must already use Gradio and ZeroGPU. Hardware was not changed.")
    ensure_project_repo(api, space_id, "space", space)
    try:
        model = api.model_info(adapter_repo)
    except RepositoryNotFoundError:
        api.create_repo(adapter_repo, repo_type="model", private=True)
        model = api.model_info(adapter_repo)
    if not model.private:
        raise RuntimeError("Adapter upload requires a private model repository; visibility was not changed.")
    ensure_project_repo(api, adapter_repo, "model", model)
    model = api.model_info(adapter_repo)
    if not model.private:
        raise RuntimeError("The adapter repository is no longer private; nothing was uploaded.")
    adapter_commit = commit_files(api, adapter_repo, "model", adapter_files, model.sha)
    api.add_space_variable(space_id, key="PII_ADAPTER_REPO_ID", value=adapter_repo)
    api.add_space_variable(space_id, key="PII_ADAPTER_REVISION", value=adapter_commit.oid)
    space = api.space_info(space_id)
    source_commit = commit_files(api, space_id, "space", source_files, space.sha)
    # Never copy the deployment login token into the Space. The owner supplies a
    # separate read-only token scoped to this private model via the Settings UI.
    return {"space": space_id, "source_commit": source_commit.oid, "private_adapter_repo": adapter_repo,
        "adapter_revision": adapter_commit.oid, "runtime_secret_required": "HF_TOKEN: read-only access to the private adapter repo",
        "hardware_unchanged": "zero-a10g"}


def write_payload(files, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for name, value in files.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value.read_bytes() if isinstance(value, Path) else value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--space", required=True)
    parser.add_argument("--adapter-repo", required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--prepare-dir", type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    adapter_files, source_files = adapter_payload(args.adapter_dir), source_payload()
    if args.prepare_dir:
        write_payload(source_files, args.prepare_dir / "public-space")
        write_payload(adapter_files, args.prepare_dir / "PRIVATE-adapter")
    if args.publish:
        from huggingface_hub import HfApi
        result = publish(HfApi(), args.space, args.adapter_repo, adapter_files, source_files)
    else:
        result = {"dry_run": True, "space": args.space, "public_files": list(source_files),
            "private_adapter_repo": args.adapter_repo, "private_files": list(adapter_files), "hardware": "existing ZeroGPU only"}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
