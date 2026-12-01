"""Freeze an auditable A07 integration candidate and hash its source/config inputs."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_CONFIG = "configs/research/a07_integration_candidate_20261201.json"
FROZEN_FILES = [
    ".github/workflows/verify.yml",
    "requirements.txt",
    "requirements-a-release.txt",
    "configs/research/a07_integration_candidate_20261201.json",
    "l3_system/main.py",
    "l3_system/runtime.py",
    "l3_system/scheduling/agent_transport.py",
    "l3_system/scheduling/message_bus.py",
    "l3_system/scheduling/worker_registry.py",
    "l3_system/execution/execution_agent.py",
    "l3_system/agents/scheduling_agent.py",
    "l3_system/agents/monitoring_agent.py",
    "l3_system/ui/app.py",
    "l3_system/ui/operator_session.py",
    "l3_system/ui/templates/dashboard.html",
    "l3_system/ui/templates/running.html",
    "l3_system/tests/test_live_orchestration_contracts.py",
    "l3_system/tests/test_failure_paths.py",
    "l3_system/tests/test_a23_integration.py",
    "l3_system/tests/test_a05_agent_message_lifecycle.py",
    "l3_system/tests/test_a06_console_status.py",
    "l3_system/tests/test_a07_integration_freeze.py",
    "experiments/freeze_a07_candidate.py",
    "experiments/verify_a07_integration.py",
]


def git(*args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True, stderr=subprocess.STDOUT
    ).strip()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def package_versions():
    versions = {}
    for package in ("numpy", "casadi", "gym", "Flask", "pyzmq", "torch", "scikit-learn"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def build_manifest():
    dirty = git("status", "--porcelain")
    if dirty:
        raise RuntimeError(
            "Refusing to freeze a dirty working tree; commit or discard changes first: "
            + dirty
        )
    files = []
    for relative in FROZEN_FILES:
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"Frozen input is missing: {relative}")
        data = path.read_bytes()
        files.append({
            "path": relative,
            "size_bytes": len(data),
            "sha256": sha256_bytes(data),
        })
    aggregate = "\n".join(
        f"{item['path']}:{item['sha256']}" for item in sorted(files, key=lambda x: x["path"])
    ).encode("utf-8")
    config = json.loads((ROOT / CANDIDATE_CONFIG).read_text(encoding="utf-8"))
    commit_parts = git("rev-list", "--parents", "-n", "1", "HEAD").split()
    parents = commit_parts[1:]
    source_commit = commit_parts[0]
    return {
        "candidate_id": config["candidate_id"],
        "candidate_status": config["candidate_status"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": source_commit,
        "source_commit_parents": parents,
        "source_base_commit": parents[0] if len(parents) > 1 else None,
        "source_branch_commit": parents[1] if len(parents) > 1 else source_commit,
        "github_event_name": os.environ.get("GITHUB_EVENT_NAME"),
        "github_ref": os.environ.get("GITHUB_REF"),
        "github_head_ref": os.environ.get("GITHUB_HEAD_REF"),
        "github_base_ref": os.environ.get("GITHUB_BASE_REF"),
        "source_tag": git("describe", "--tags", "--always"),
        "working_tree_clean": True,
        "python_version": sys.version,
        "platform": platform.platform(),
        "dependency_versions": package_versions(),
        "configuration": config,
        "frozen_files": files,
        "aggregate_source_sha256": sha256_bytes(aggregate),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = build_manifest()
    canonical = json.dumps(
        manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    digest = sha256_bytes(canonical)
    manifest["manifest_sha256"] = digest
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output / "manifest.sha256").write_text(digest + "  manifest.json\n", encoding="utf-8")
    print(json.dumps({
        "candidate_id": manifest["candidate_id"],
        "source_commit": manifest["source_commit"],
        "aggregate_source_sha256": manifest["aggregate_source_sha256"],
        "manifest_sha256": digest,
        "frozen_file_count": len(manifest["frozen_files"]),
        "working_tree_clean": manifest["working_tree_clean"],
        "output": str(args.output),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
