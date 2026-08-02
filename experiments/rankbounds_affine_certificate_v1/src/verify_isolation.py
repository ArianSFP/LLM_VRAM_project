"""Compare deterministic before/after manifests for isolation closure."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


WORK_DIR = Path(__file__).resolve().parents[1]
REPOSITORY = WORK_DIR.parents[1]
SOURCE_DIR = REPOSITORY / "experiments/rankbounds_token_certification_v1"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def file_map(manifest: dict[str, Any]) -> dict[str, tuple[int, str]]:
    result: dict[str, tuple[int, str]] = {}
    for row in manifest.get("files", []):
        byte_count = row.get("size_bytes", row.get("bytes"))
        if byte_count is None:
            raise ValueError(f"manifest row lacks a byte count: {row!r}")
        result[row["path"]] = (int(byte_count), row["sha256"])
    return result


def differences(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    left, right = file_map(before), file_map(after)
    return {
        "added": sorted(set(right) - set(left)),
        "removed": sorted(set(left) - set(right)),
        "changed": sorted(
            key for key in set(left) & set(right) if left[key] != right[key]
        ),
        "before_tree_sha256": before.get("tree_sha256"),
        "after_tree_sha256": after.get("tree_sha256"),
    }


def snapshot(root: Path, output: Path, label: str, excludes: list[str]) -> None:
    allowed_outputs = {
        WORK_DIR / "tmp/source_isolation_current.json",
        WORK_DIR / "provenance/source_after.json",
        WORK_DIR / "provenance/repository_outside_after.json",
    }
    if output.exists():
        if output not in allowed_outputs:
            raise RuntimeError(f"refusing to replace unexpected snapshot: {output}")
        output.unlink()
    command = [
        sys.executable,
        str(WORK_DIR / "scripts/snapshot_tree.py"),
        "--root",
        str(root),
        "--output",
        str(output),
        "--label",
        label,
    ]
    for value in excludes:
        command.extend(["--exclude", value])
    subprocess.run(command, check=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    source_before = WORK_DIR / "provenance/source_before.json"
    repo_before = WORK_DIR / "provenance/repository_outside_before.json"
    if not source_before.is_file() or not repo_before.is_file():
        raise SystemExit("BLOCKED: before manifests are missing")

    source_after = WORK_DIR / (
        "provenance/source_after.json"
        if args.finalize
        else "tmp/source_isolation_current.json"
    )
    snapshot(SOURCE_DIR, source_after, "source_after" if args.finalize else "source_current", [])
    source_diff = differences(load(source_before), load(source_after))

    repo_diff: dict[str, Any] | None = None
    if args.finalize:
        repo_after = WORK_DIR / "provenance/repository_outside_after.json"
        snapshot(
            REPOSITORY,
            repo_after,
            "repository_outside_after",
            [".git", "experiments/rankbounds_affine_certificate_v1"],
        )
        repo_diff = differences(load(repo_before), load(repo_after))

    result = {
        "schema": "rankbounds-affine-isolation-audit-v1",
        "final": args.finalize,
        "source": source_diff,
        "repository_outside_work_dir": repo_diff,
        "source_unchanged": not any(
            source_diff[key] for key in ("added", "removed", "changed")
        ),
        "repository_outside_unchanged": (
            None
            if repo_diff is None
            else not any(repo_diff[key] for key in ("added", "removed", "changed"))
        ),
    }
    output = WORK_DIR / (
        "provenance/isolation_final_audit.json"
        if args.finalize
        else "tmp/isolation_current_audit.json"
    )
    output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, sort_keys=True))
    if not result["source_unchanged"]:
        return 10
    if args.finalize and not result["repository_outside_unchanged"]:
        return 11
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
