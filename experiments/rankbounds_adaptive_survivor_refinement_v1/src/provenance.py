"""Fail-closed content provenance for the adaptive survivor experiment."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Iterable


SOURCE_BRANCH = "agent/rankbounds-candidate-major-direct-pair-v1"
SOURCE_COMMIT = "2258680e8fe888429012ff5741b54bef45ef2144"
EXPERIMENT_BRANCH = "agent/rankbounds-adaptive-survivor-refinement-v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-c", f"safe.directory={repo.as_posix()}", *args],
        cwd=repo,
        check=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return result.stdout.strip()


def enumerate_repository(
    repo: Path, work_dir: Path
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    records: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    excluded = {repo / ".git", work_dir}

    def onerror(error: OSError) -> None:
        errors.append(
            {
                "path": str(Path(error.filename).resolve()) if error.filename else "unknown",
                "type": type(error).__name__,
                "message": str(error),
            }
        )

    for root_text, directory_names, file_names in os.walk(
        repo, topdown=True, onerror=onerror, followlinks=False
    ):
        root = Path(root_text)
        kept: list[str] = []
        for name in sorted(directory_names, key=str.casefold):
            candidate = root / name
            try:
                resolved = candidate.resolve()
            except OSError as exc:
                onerror(exc)
                continue
            if any(resolved == item or item in resolved.parents for item in excluded):
                continue
            if not candidate.is_symlink():
                kept.append(name)
        directory_names[:] = kept
        for name in sorted(file_names, key=str.casefold):
            path = root / name
            try:
                resolved = path.resolve()
                if any(resolved == item or item in resolved.parents for item in excluded):
                    continue
                stat = path.stat()
                records.append(
                    {
                        "relative_path": path.relative_to(repo).as_posix(),
                        "bytes": int(stat.st_size),
                        "sha256": sha256_file(path),
                    }
                )
            except (OSError, ValueError) as exc:
                errors.append(
                    {"path": str(path), "type": type(exc).__name__, "message": str(exc)}
                )
    records.sort(key=lambda row: str(row["relative_path"]).casefold())
    errors.sort(key=lambda row: (row["path"].casefold(), row["message"]))
    return records, errors


def aggregate(records: Iterable[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in records:
        digest.update(str(row["relative_path"]).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(row["sha256"]).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(row["bytes"]).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def scoped_errors(errors: list[dict[str, str]], directory: Path) -> list[dict[str, str]]:
    root = str(directory.resolve()).casefold().rstrip("\\/")
    return [
        row
        for row in errors
        if row["path"].casefold() == root
        or row["path"].casefold().startswith(root + os.sep)
    ]


def manifest(
    phase: str,
    repo: Path,
    work_dir: Path,
    records: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> dict[str, Any]:
    return {
        "schema": "rankbounds-adaptive-survivor-file-manifest-v1",
        "phase": phase,
        "generated_utc": utc_now(),
        "repository_root": str(repo),
        "work_dir": str(work_dir),
        "hash_algorithm": "sha256",
        "file_count": len(records),
        "total_bytes": sum(int(row["bytes"]) for row in records),
        "aggregate_sha256": aggregate(records),
        "enumeration_errors": errors,
        "files": records,
    }


def run(work_dir: Path, phase: str) -> dict[str, Any]:
    work_dir = work_dir.resolve()
    repo = work_dir.parents[1]
    scopes = {
        "source": repo / "experiments" / "rankbounds_candidate_major_direct_pair_v1",
        "survivor_source": repo / "experiments" / "rankbounds_survivor_signed_certificate_v1",
        "dual_source": repo / "experiments" / "rankbounds_signed_dual_atlas_v1",
        "trace_source": repo / "experiments" / "rankbounds_token_certification_v1",
    }
    records, errors = enumerate_repository(repo, work_dir)
    provenance = work_dir / "provenance"
    for name, directory in scopes.items():
        prefix = directory.relative_to(repo).as_posix().rstrip("/") + "/"
        selected = [row for row in records if str(row["relative_path"]).startswith(prefix)]
        atomic_json(
            provenance / f"{name}_{phase}.json",
            manifest(
                phase,
                repo,
                work_dir,
                selected,
                scoped_errors(errors, directory),
            ),
        )
    atomic_json(
        provenance / f"repository_outside_{phase}.json",
        manifest(phase, repo, work_dir, records, errors),
    )
    source_commit = git(repo, "rev-parse", SOURCE_BRANCH)
    head = git(repo, "rev-parse", "HEAD")
    checkpoint = {
        "schema": "rankbounds-adaptive-survivor-source-checkpoint-v1",
        "phase": phase,
        "generated_utc": utc_now(),
        "source_branch": SOURCE_BRANCH,
        "source_commit": source_commit,
        "expected_source_commit": SOURCE_COMMIT,
        "source_commit_matches": source_commit == SOURCE_COMMIT,
        "current_branch": git(repo, "branch", "--show-current"),
        "expected_experiment_branch": EXPERIMENT_BRANCH,
        "current_head": head,
        "committed_paths_since_source": git(repo, "diff", "--name-only", f"{SOURCE_COMMIT}..{head}"),
        "tracked_status": git(repo, "status", "--porcelain=v1", "--untracked-files=no"),
        "untracked_status": git(repo, "status", "--porcelain=v1", "--untracked-files=normal"),
        "enumeration_error_count": len(errors),
    }
    atomic_json(provenance / f"source_checkpoint_{phase}.json", checkpoint)
    return {
        "phase": phase,
        "source_commit": source_commit,
        "repository_file_count": len(records),
        "enumeration_error_count": len(errors),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("before", "after"), required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.work_dir, args.phase), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
