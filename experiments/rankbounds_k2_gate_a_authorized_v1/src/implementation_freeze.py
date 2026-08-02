"""Hash-freeze the committed implementation and inventory reused read-only evidence."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path
from typing import Any

from .common import (
    MODEL_BYTES,
    MODEL_PATH,
    MODEL_SHA256,
    REPO_ROOT,
    RESOLVED_SOURCE_COMMIT,
    TRACE_DIR,
    TRACE_MANIFEST_SHA256,
    WORK_DIR,
    ContractError,
    canonical_json_sha256,
    run_git,
    sha256_file,
    utc_now,
    write_json,
)
from .verify_inputs import DECLARED_SOURCE_ARTIFACTS, TRACE_FILES


IMPLEMENTATION_GLOBS = (
    "src/*.py",
    "config/*.json",
    "scripts/*.ps1",
    "scripts/*.sh",
    "tests/*.py",
)


def _git_bytes(*args: str) -> bytes:
    result = subprocess.run(
        ["git", "-c", f"safe.directory={REPO_ROOT.as_posix()}", *args],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    )
    return result.stdout


def _implementation_paths() -> list[Path]:
    paths: set[Path] = set()
    for pattern in IMPLEMENTATION_GLOBS:
        paths.update(path for path in WORK_DIR.glob(pattern) if path.is_file())
    return sorted(paths, key=lambda path: path.relative_to(WORK_DIR).as_posix())


def freeze_implementation() -> dict[str, Any]:
    head = run_git("rev-parse", "HEAD").stdout.strip()
    if (
        run_git(
            "merge-base", "--is-ancestor", RESOLVED_SOURCE_COMMIT, head, check=False
        ).returncode
        != 0
    ):
        raise ContractError("implementation HEAD does not descend from source commit")

    records: list[dict[str, Any]] = []
    for path in _implementation_paths():
        repo_relative = path.relative_to(REPO_ROOT).as_posix()
        work_relative = path.relative_to(WORK_DIR).as_posix()
        committed_blob = run_git(
            "rev-parse", f"{head}:{repo_relative}", check=False
        )
        if committed_blob.returncode != 0:
            raise ContractError(f"implementation file is not committed: {work_relative}")
        worktree_blob = run_git(
            "hash-object", "--path", repo_relative, str(path), check=False
        )
        if worktree_blob.returncode != 0 or worktree_blob.stdout.strip() != committed_blob.stdout.strip():
            raise ContractError(f"implementation file differs from HEAD: {work_relative}")
        committed_bytes = _git_bytes("cat-file", "blob", committed_blob.stdout.strip())
        records.append(
            {
                "relative_path": work_relative,
                "git_blob_sha1": committed_blob.stdout.strip(),
                "committed_blob_bytes": len(committed_bytes),
                "committed_blob_sha256": hashlib.sha256(committed_bytes).hexdigest(),
            }
        )

    payload: dict[str, Any] = {
        "schema": "rankbounds-k2-gate-a-implementation-freeze-v1",
        "generated_utc": utc_now(),
        "status": "pass",
        "resolved_source_commit": RESOLVED_SOURCE_COMMIT,
        "implementation_commit": head,
        "file_count": len(records),
        "files": records,
        "file_inventory_sha256": canonical_json_sha256(records),
        "worktree_files_match_committed_blobs": True,
        "heldout_opened": False,
    }
    payload["freeze_content_sha256"] = canonical_json_sha256(payload)
    write_json(WORK_DIR / "provenance" / "implementation_freeze.json", payload)
    return payload


def inventory_reused_artifacts() -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for name, path in sorted(DECLARED_SOURCE_ARTIFACTS.items()):
        records.append(
            {
                "name": name,
                "path": path.relative_to(REPO_ROOT).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "access": "read_only_full_file_hash",
            }
        )
    for relative, (expected_bytes, expected_sha) in sorted(TRACE_FILES.items()):
        path = TRACE_DIR / relative
        observed = {
            "name": f"authenticated_trace_{relative.replace('/', '_')}",
            "path": path.relative_to(REPO_ROOT).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "access": "read_only_full_file_hash",
        }
        if observed["bytes"] != expected_bytes or observed["sha256"] != expected_sha:
            raise ContractError(f"reused trace artifact differs: {relative}")
        records.append(observed)
    records.append(
        {
            "name": "authoritative_model",
            "path": MODEL_PATH.resolve().as_posix(),
            "bytes": MODEL_BYTES,
            "sha256": MODEL_SHA256,
            "access": "read_only_full_hash_authenticated_by_source_before",
        }
    )
    payload: dict[str, Any] = {
        "schema": "rankbounds-k2-reused-artifact-inventory-v1",
        "generated_utc": utc_now(),
        "status": "pass",
        "resolved_source_commit": RESOLVED_SOURCE_COMMIT,
        "trace_manifest_sha256": TRACE_MANIFEST_SHA256,
        "records": records,
        "inventory_sha256": canonical_json_sha256(records),
        "source_access": "read_only",
        "heldout_opened": False,
    }
    write_json(WORK_DIR / "provenance" / "reused_artifacts.json", payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    freeze = freeze_implementation()
    reused = inventory_reused_artifacts()
    print(
        f"implementation={freeze['implementation_commit']} files={freeze['file_count']} "
        f"reused={len(reused['records'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
