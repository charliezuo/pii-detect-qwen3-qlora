"""Publish a CPU Docker app with its adapter only to a protected HF Space.

Default invocation is a dry run. Authentication uses HF's standard local login
or an environment token; credentials are never written into the application.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from app_backend import checked_file

SOURCE_FILES = ["Dockerfile", ".dockerignore", "requirements-app.txt", "app.py", "src/pii_core.py",
    "src/app_backend.py", "src/app_presenter.py", "src/gradio_app.py", "configs/app_model.json",
    "reports/v2/cpu_tuned_report.json", "deployment/model/README.md"]
SOURCE_FILES += ["src/ettin_core.py","src/ettin_policy.py","src/ettin_backend.py","src/deployment_app.py",
    "src/ettin_process.py","src/ettin_worker.py",
    "configs/ettin_deployment.json","reports/ettin/deployment_selection_report.json"]
MARKER = "deployment/space_manifest.json"
PROJECT_URL = "https://github.com/charliezuo/pii-detect-qwen3-qlora"


def source_payload(adapter):
    config = json.loads((ROOT / "configs/app_model.json").read_text(encoding="utf-8"))
    checked_file(adapter, config["adapter_sha256"])
    files = {name: ROOT / name for name in SOURCE_FILES}
    files["README.md"] = ROOT / "deployment/SPACE_README.md"
    files["deployment/model/" + config["adapter_filename"]] = Path(adapter).resolve()
    marker = {"project": PROJECT_URL, "model": config["model_name"], "adapter_sha256": config["adapter_sha256"],
              "required_visibility": "protected", "hardware": "cpu-basic"}
    files[MARKER] = json.dumps(marker, indent=2).encode("utf-8")
    return files


def publish(api, owner, space_name, files):
    from huggingface_hub import CommitOperationAdd, SpaceHardware
    from huggingface_hub.errors import RepositoryNotFoundError
    identity = api.whoami()
    if identity["name"] != owner:
        raise RuntimeError("Authenticated Hugging Face user differs from the requested owner.")
    if not identity.get("isPro", False):
        raise RuntimeError("This CPU/protected Space requires a personal PRO account. No Space or hardware was created.")
    repo_id = owner + "/" + space_name
    try:
        info = api.space_info(repo_id)
    except RepositoryNotFoundError:
        api.create_repo(repo_id, repo_type="space", visibility="protected", space_sdk="docker",
                        space_hardware=SpaceHardware.CPU_BASIC)
        info = api.space_info(repo_id)
    if info.visibility != "protected" or info.sdk != "docker":
        raise RuntimeError("Adapter upload is allowed only to a protected Docker Space; no visibility was changed.")
    existing = set(api.list_repo_files(repo_id, repo_type="space"))
    if MARKER not in existing and existing - {"README.md", ".gitattributes"}:
        raise RuntimeError("The existing Space is not an empty project Space; refusing to overwrite unrelated work.")
    if MARKER in existing:
        from huggingface_hub import hf_hub_download
        marker = json.loads(Path(hf_hub_download(repo_id, MARKER, repo_type="space", token=api.token)).read_text())
        if marker.get("project") != PROJECT_URL:
            raise RuntimeError("The existing Space belongs to a different project.")
    runtime = api.get_space_runtime(repo_id)
    requested = getattr(runtime, "requested_hardware", None)
    if requested is not None and str(getattr(requested, "value", requested)) != "cpu-basic":
        raise RuntimeError("The Space has non-basic hardware requested; no hardware billing settings were changed.")
    operations = [CommitOperationAdd(path_in_repo=name,
        path_or_fileobj=value if isinstance(value, Path) else io.BytesIO(value)) for name, value in files.items()]
    # Recheck privacy immediately before the adapter leaves the computer.
    info = api.space_info(repo_id)
    if info.visibility != "protected":
        raise RuntimeError("Space visibility changed before upload; nothing was uploaded.")
    commit = api.create_commit(repo_id, repo_type="space", operations=operations, parent_commit=info.sha,
        commit_message="Deploy PII Lab Gradio CPU app with private v2 adapter")
    return {"space": repo_id, "commit": commit.oid, "visibility": "protected", "hardware": "cpu-basic",
            "owner_url": "https://huggingface.co/spaces/" + repo_id}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--space-name", default="pii-detect-qwen3-qlora")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--publish", action="store_true", help="Create/update the protected Space; otherwise inspect the payload only")
    args = parser.parse_args()
    files = source_payload(args.adapter)
    if not args.publish:
        print(json.dumps({"dry_run": True, "destination": args.owner + "/" + args.space_name,
            "visibility": "protected", "hardware": "cpu-basic", "files": list(files),
            "runtime_credentials": "none; public base downloads and bundled private adapter"}, indent=2))
        return
    from huggingface_hub import HfApi
    result = publish(HfApi(), args.owner, args.space_name, files)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
