#!/usr/bin/env python3
"""Freeze committed K=2 implementation bytes without freezing an operating point.

The manifest is derived from Git blobs at the checked-out commit, not from an
uncommitted working tree.  Every selected on-disk file must match its committed
blob.  Generated runs, traces, databases, caches and provenance outputs are
excluded.  This record does not authorize held-out access, Gate A, an operating
point, or scientific use.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Final, Iterable, Sequence


SCHEMA: Final[str] = "rankbounds-k2-implementation-freeze-v1"
SOURCE_PARENT_COMMIT: Final[str] = "f957a5f78faa1cf66cfbec487daf4590e0b1956b"
SOURCE_EXPERIMENT_HEAD: Final[str] = "39206f5afaf96474f6edb5bbb7c2bc831c4e88ac"
MODEL_SHA256: Final[str] = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
CAPTURE_MANIFEST_SHA256: Final[str] = "915e187e0cea5f5dd6db4384dd0061acbd4d70cb491c5eab47df03ca9488aeee"
WORK_DIRECTORY_NAME: Final[str] = "rankbounds_k2_signed_directional_v1"
IMPLEMENTATION_DIRECTORIES: Final[tuple[str, ...]] = ("src", "scripts", "tests", "config")
IMPLEMENTATION_DOCUMENTS: Final[tuple[str, ...]] = (
    "README.md",
    "MATHEMATICAL_CONTRACT.md",
    "TRACE_CONTRACT.md",
    "VJP_CONTRACT.md",
    "SIGNED_SWIGLU_CONTRACT.md",
    "DATABASE_FORMAT.md",
    "EVIDENCE_BOUNDARY.md",
    "LIMITATIONS.md",
    "NO_UPSTREAM_MODIFICATIONS.md",
    "SOURCE_RELATIONSHIP.md",
)
SEALED_VJP_DEPENDENCIES: Final[tuple[str, ...]] = (
    "src/genuine_suffix_vjp.py",
    "src/genuine_two_layer_replay.py",
    "src/gguf_tensor_reader.py",
    "src/interval_arithmetic.py",
    "src/k2_trace_adapter.py",
    "src/raw_capture_assembler.py",
    "src/reverse_vjp.py",
    "src/swiglu_remainder.py",
    "src/two_layer_replay.py",
)


class FreezeError(RuntimeError):
    """The implementation cannot be bound to a clean descendant commit."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _run_git(
    repository: Path,
    arguments: Sequence[str],
    *,
    binary: bool = False,
) -> bytes | str:
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=repository,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=not binary,
            encoding=None if binary else "utf-8",
            errors=None if binary else "replace",
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise FreezeError(f"git {' '.join(arguments)} could not run: {error}") from error
    if completed.returncode:
        stderr = (
            completed.stderr.decode("utf-8", "replace")
            if binary
            else completed.stderr
        )
        raise FreezeError(
            f"git {' '.join(arguments)} failed ({completed.returncode}): {stderr.strip()}"
        )
    return completed.stdout


def _git_text(repository: Path, *arguments: str) -> str:
    value = _run_git(repository, arguments)
    assert isinstance(value, str)
    return value.strip()


def _git_bytes(repository: Path, *arguments: str) -> bytes:
    value = _run_git(repository, arguments, binary=True)
    assert isinstance(value, bytes)
    return value


def discover_repository(work_dir: Path) -> Path:
    resolved = work_dir.resolve(strict=True)
    if resolved.name != WORK_DIRECTORY_NAME:
        raise FreezeError(f"unexpected WORK_DIR name: {resolved}")
    for candidate in resolved.parents:
        if (candidate / ".git").exists():
            expected = candidate / "experiments" / WORK_DIRECTORY_NAME
            if expected.resolve(strict=True) != resolved:
                raise FreezeError("WORK_DIR is not the pinned experiment path in its repository")
            return candidate
    raise FreezeError("could not find the repository containing WORK_DIR")


def _commit(value: str, *, name: str) -> str:
    result = value.strip().lower()
    if len(result) != 40 or any(character not in "0123456789abcdef" for character in result):
        raise FreezeError(f"{name} is not a lowercase 40-character Git commit")
    return result


def commit_relationship(repository: Path, requested_head: str | None = None) -> dict[str, Any]:
    head = _commit(_git_text(repository, "rev-parse", "HEAD"), name="checked-out HEAD")
    if requested_head is not None and _commit(requested_head, name="requested HEAD") != head:
        raise FreezeError("requested new experiment head differs from checked-out HEAD")
    if head == SOURCE_EXPERIMENT_HEAD:
        raise FreezeError(
            "implementation freeze requires a committed new experiment head distinct from source"
        )
    parent_merge_base = _git_text(
        repository, "merge-base", SOURCE_PARENT_COMMIT, SOURCE_EXPERIMENT_HEAD
    )
    parent_counts = _git_text(
        repository,
        "rev-list",
        "--left-right",
        "--count",
        f"{SOURCE_PARENT_COMMIT}...{SOURCE_EXPERIMENT_HEAD}",
    ).split()
    source_merge_base = _git_text(
        repository, "merge-base", SOURCE_EXPERIMENT_HEAD, head
    )
    source_counts = _git_text(
        repository,
        "rev-list",
        "--left-right",
        "--count",
        f"{SOURCE_EXPERIMENT_HEAD}...{head}",
    ).split()
    if len(parent_counts) != 2 or len(source_counts) != 2:
        raise FreezeError("Git ahead/behind count output is malformed")
    parent_only, source_ahead = (int(item) for item in parent_counts)
    source_only, new_ahead = (int(item) for item in source_counts)
    if not (
        parent_merge_base == SOURCE_PARENT_COMMIT
        and parent_only == 0
        and source_ahead == 1
    ):
        raise FreezeError("pinned parent/source one-commit relationship changed")
    if not (
        source_merge_base == SOURCE_EXPERIMENT_HEAD
        and source_only == 0
        and new_ahead >= 1
    ):
        raise FreezeError("new experiment head is not a strict source descendant")
    return {
        "source_parent_commit": SOURCE_PARENT_COMMIT,
        "source_experiment_head": SOURCE_EXPERIMENT_HEAD,
        "new_experiment_head": head,
        "parent_source_merge_base": parent_merge_base,
        "parent_source_ahead_by": source_ahead,
        "parent_source_behind_by": parent_only,
        "new_source_merge_base": source_merge_base,
        "new_experiment_ahead_by": new_ahead,
        "new_experiment_behind_by": source_only,
    }


def _selected_repository_paths(repository: Path, work_dir: Path) -> tuple[str, ...]:
    prefix = work_dir.relative_to(repository).as_posix()
    selected = tuple(
        f"{prefix}/{relative}" for relative in (*IMPLEMENTATION_DIRECTORIES, *IMPLEMENTATION_DOCUMENTS)
    )
    raw = _git_bytes(
        repository,
        "ls-tree",
        "-r",
        "-z",
        "--full-tree",
        "HEAD",
        "--",
        *selected,
    )
    paths: list[str] = []
    for entry in raw.split(b"\0"):
        if not entry:
            continue
        try:
            metadata, encoded_path = entry.split(b"\t", 1)
            mode, kind, _ = metadata.decode("ascii").split()
            path = encoded_path.decode("utf-8", "surrogateescape")
        except (ValueError, UnicodeError) as error:
            raise FreezeError("git ls-tree output is malformed") from error
        if kind != "blob" or mode not in ("100644", "100755"):
            raise FreezeError(f"implementation entry is not a regular committed blob: {path}")
        paths.append(path)
    if not paths or len(set(paths)) != len(paths):
        raise FreezeError("committed implementation inventory is empty or duplicated")
    return tuple(sorted(paths, key=str.casefold))


def _require_clean_selected_paths(repository: Path, selected: Iterable[str]) -> None:
    raw = _git_bytes(
        repository,
        "status",
        "--porcelain=v1",
        "-z",
        "--untracked-files=all",
        "--",
        *tuple(selected),
    )
    if raw:
        rows = [item.decode("utf-8", "replace") for item in raw.split(b"\0") if item]
        raise FreezeError(f"implementation paths are not clean: {rows[:10]}")


def committed_implementation_records(
    repository: Path, work_dir: Path
) -> tuple[dict[str, Any], ...]:
    prefix = work_dir.relative_to(repository).as_posix()
    scope = tuple(
        f"{prefix}/{relative}"
        for relative in (*IMPLEMENTATION_DIRECTORIES, *IMPLEMENTATION_DOCUMENTS)
    )
    # Directory-scoped status is required here: checking only paths already in
    # HEAD would silently omit a newly added, uncommitted dependency or script.
    _require_clean_selected_paths(repository, scope)
    selected = _selected_repository_paths(repository, work_dir)
    prefix += "/"
    records: list[dict[str, Any]] = []
    for repository_relative in selected:
        blob = _git_bytes(repository, "show", f"HEAD:{repository_relative}")
        disk_path = repository / repository_relative
        try:
            disk = disk_path.read_bytes()
        except OSError as error:
            raise FreezeError(f"cannot read implementation file: {disk_path}") from error
        if disk != blob:
            raise FreezeError(f"working file differs from committed blob: {repository_relative}")
        relative = repository_relative.removeprefix(prefix)
        records.append(
            {
                "relative_path": relative,
                "bytes": len(blob),
                "sha256": sha256_bytes(blob),
                "git_blob_oid": _git_text(repository, "rev-parse", f"HEAD:{repository_relative}"),
            }
        )
    by_relative = {record["relative_path"]: record for record in records}
    missing = [path for path in SEALED_VJP_DEPENDENCIES if path not in by_relative]
    if missing:
        raise FreezeError(f"sealed VJP committed dependencies are missing: {missing}")
    return tuple(records)


def build_freeze_manifest(
    work_dir: Path, *, requested_head: str | None = None
) -> dict[str, Any]:
    work = work_dir.resolve(strict=True)
    repository = discover_repository(work)
    relationship = commit_relationship(repository, requested_head)
    records = committed_implementation_records(repository, work)
    dependencies = [
        next(record for record in records if record["relative_path"] == relative)
        for relative in SEALED_VJP_DEPENDENCIES
    ]
    return {
        "schema": SCHEMA,
        "generated_utc": utc_now(),
        **relationship,
        "model_sha256": MODEL_SHA256,
        "capture_manifest_sha256": CAPTURE_MANIFEST_SHA256,
        "code_tree_sha256": sha256_bytes(canonical_bytes(list(records))),
        "implementation_file_count": len(records),
        "implementation_files": list(records),
        "sealed_vjp_dependency_sha256": {
            record["relative_path"]: record["sha256"] for record in dependencies
        },
        "inventory_source": "committed_git_blobs_verified_equal_to_worktree",
        "operating_point_frozen": False,
        "heldout_authorized": False,
        "heldout_opened": False,
        "gate_a_replay_agreement_passed": False,
        "scientific_use_authorized": False,
        "status": "implementation_frozen_only_no_operating_point",
    }


def write_freeze(output: Path, payload: dict[str, Any], work_dir: Path) -> None:
    work = work_dir.resolve(strict=True)
    target = output.resolve(strict=False)
    expected = (work / "provenance" / "implementation_freeze.json").resolve(strict=False)
    if target != expected:
        raise FreezeError(f"implementation freeze output must be exactly {expected}")
    if target.exists():
        raise FreezeError(f"refusing to overwrite implementation freeze: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    if temporary.exists():
        raise FreezeError(f"stale temporary freeze exists: {temporary}")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--new-experiment-head")
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    output = args.output or args.work_dir / "provenance" / "implementation_freeze.json"
    try:
        payload = build_freeze_manifest(
            args.work_dir, requested_head=args.new_experiment_head
        )
        write_freeze(output, payload, args.work_dir)
    except (OSError, ValueError, FreezeError) as error:
        print(
            json.dumps(
                {"status": "blocked", "reason": f"{type(error).__name__}: {error}"},
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 2
    print(
        json.dumps(
            {
                "status": payload["status"],
                "new_experiment_head": payload["new_experiment_head"],
                "code_tree_sha256": payload["code_tree_sha256"],
                "implementation_file_count": payload["implementation_file_count"],
                "output": str(output.resolve()),
                "scientific_use_authorized": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
