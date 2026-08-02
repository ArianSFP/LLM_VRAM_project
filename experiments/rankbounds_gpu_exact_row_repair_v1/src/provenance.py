"""Immutable-input snapshots and exact repository isolation comparisons."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

from common import REPO_ROOT, SOURCE_BRANCH, SOURCE_COMMIT, WORK_DIR, environment_record, run_git, sha256_file, utc_now, write_json


SOURCE_DIR = REPO_ROOT / "experiments" / "rankbounds_k2_signed_directional_v1"
MULTILAYER_SOURCE_DIR = REPO_ROOT / "experiments" / "rankbounds_multilayer_dynamic_adjoint_v1"
DIRECT_PAIR_SOURCE_DIR = REPO_ROOT / "experiments" / "rankbounds_candidate_major_direct_pair_v1"
ORIGINAL_SOURCE_DIR = REPO_ROOT / "rankbounds_codex_pack_real_qwen_v2"


def _relative(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def _file_record(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "relative_path": _relative(path),
        "bytes": stat.st_size,
        "sha256": sha256_file(path),
    }


def _tree_digest(records: Iterable[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for record in records:
        digest.update(record["relative_path"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(record["bytes"]).encode("ascii"))
        digest.update(b"\0")
        digest.update(record["sha256"].encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _tracked_files_below(root: Path) -> list[Path]:
    """Return repository-authenticated files without traversing ignored caches.

    The declared source trees contain interpreter environments, compiler caches,
    and historical temporary directories.  Those are neither scientific inputs
    nor repository source, and recursively walking them is both nondeterministic
    and vulnerable to unreadable cache entries.  Scientific trace/model payloads
    are authenticated separately by their dedicated verification stages.
    """

    relative_root = _relative(root)
    output = run_git("ls-files", "-z", "--", relative_root)
    paths: list[Path] = []
    for name in (item for item in output.split("\0") if item):
        path = REPO_ROOT / name
        if not path.is_file():
            raise FileNotFoundError(f"tracked source path is absent or not a regular file: {name}")
        paths.append(path)
    return sorted(paths, key=_relative)


def snapshot_directory(root: Path) -> dict[str, Any]:
    files = _tracked_files_below(root)
    records = [_file_record(path) for path in files]
    return {
        "schema": "rankbounds-gpu-exact-row-source-snapshot-v1",
        "captured_utc": utc_now(),
        "root": _relative(root),
        "scope": "git_tracked_regular_files; declared scientific payloads are authenticated separately",
        "file_count": len(records),
        "total_bytes": sum(record["bytes"] for record in records),
        "tree_sha256": _tree_digest(records),
        "files": records,
    }


def tracked_paths_outside_work_dir() -> list[Path]:
    output = run_git("ls-files", "-z")
    names = [name for name in output.split("\0") if name]
    prefix = _relative(WORK_DIR).rstrip("/") + "/"
    paths: list[Path] = []
    for name in names:
        normalized = name.replace("\\", "/")
        if normalized == prefix[:-1] or normalized.startswith(prefix):
            continue
        path = REPO_ROOT / name
        if not path.is_file():
            raise FileNotFoundError(f"tracked path is absent or not a regular file: {name}")
        paths.append(path)
    return sorted(paths, key=_relative)


def snapshot_repository_outside() -> dict[str, Any]:
    records = [_file_record(path) for path in tracked_paths_outside_work_dir()]
    return {
        "schema": "rankbounds-gpu-exact-row-repository-outside-snapshot-v1",
        "captured_utc": utc_now(),
        "work_dir": _relative(WORK_DIR),
        "scope": "git_tracked_regular_files_outside_work_dir",
        "file_count": len(records),
        "total_bytes": sum(record["bytes"] for record in records),
        "tree_sha256": _tree_digest(records),
        "files": records,
    }


def compare(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    left = {row["relative_path"]: (row["bytes"], row["sha256"]) for row in before["files"]}
    right = {row["relative_path"]: (row["bytes"], row["sha256"]) for row in after["files"]}
    changed = sorted(path for path in left.keys() & right.keys() if left[path] != right[path])
    return {
        "status": "pass" if not changed and left.keys() == right.keys() else "fail",
        "added": sorted(right.keys() - left.keys()),
        "removed": sorted(left.keys() - right.keys()),
        "changed": changed,
        "before_tree_sha256": before["tree_sha256"],
        "after_tree_sha256": after["tree_sha256"],
    }


def capture(phase: str) -> dict[str, Any]:
    if phase not in {"before", "after"}:
        raise ValueError("phase must be before or after")
    resolved = run_git("rev-parse", SOURCE_BRANCH)
    if resolved != SOURCE_COMMIT:
        raise RuntimeError(f"source branch advanced during experiment: {resolved}")
    outputs = {
        "source": snapshot_directory(SOURCE_DIR),
        "multilayer_source": snapshot_directory(MULTILAYER_SOURCE_DIR),
        "direct_pair_source": snapshot_directory(DIRECT_PAIR_SOURCE_DIR),
        "original_source": snapshot_directory(ORIGINAL_SOURCE_DIR),
        "repository_outside": snapshot_repository_outside(),
    }
    for name, value in outputs.items():
        write_json(WORK_DIR / "provenance" / f"{name}_{phase}.json", value)
    if phase == "before":
        write_json(WORK_DIR / "provenance" / "environment.json", environment_record())
        write_json(
            WORK_DIR / "provenance" / "implementation_freeze.json",
            {
                "schema": "rankbounds-gpu-exact-row-implementation-freeze-v1",
                "frozen_utc": utc_now(),
                "source_branch": SOURCE_BRANCH,
                "source_commit": resolved,
                "documented_earlier_freeze": "ae5a9b045c56b1c15688aa7bb64c6414aa2582fa",
                "documented_earlier_freeze_matches": resolved == "ae5a9b045c56b1c15688aa7bb64c6414aa2582fa",
            },
        )
        write_json(WORK_DIR / "provenance" / "integrity_incidents.json", {"schema": "rankbounds-integrity-incidents-v1", "incidents": []})
    comparisons: dict[str, Any] = {}
    if phase == "after":
        for name, value in outputs.items():
            before = json.loads((WORK_DIR / "provenance" / f"{name}_before.json").read_text(encoding="utf-8"))
            comparisons[name] = compare(before, value)
        write_json(WORK_DIR / "provenance" / "isolation_comparison.json", comparisons)
        if any(item["status"] != "pass" for item in comparisons.values()):
            raise RuntimeError("immutable source or tracked repository isolation check failed")
    return {"phase": phase, "resolved_source_commit": resolved, "snapshots": {name: value["tree_sha256"] for name, value in outputs.items()}, "comparisons": comparisons}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("before", "after"))
    arguments = parser.parse_args()
    print(json.dumps(capture(arguments.phase), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
