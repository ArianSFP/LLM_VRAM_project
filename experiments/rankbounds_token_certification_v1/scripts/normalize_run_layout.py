"""Complete the required per-run directory skeleton without overwriting evidence.

Several stage engines intentionally emit their native CSVs at the run root.
This mechanical finalisation pass preserves those files and copies them into
``tables/`` while creating only missing metadata/documents/directories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any


REQUIRED_DIRECTORIES = (
    "tables",
    "plots",
    "checkpoints",
    "logs",
    "failures",
    "hard_cases",
)
REQUIRED_FILES = (
    "resolved_config.json",
    "provenance.json",
    "summary.json",
    "STATUS.md",
    "REPORT.md",
)


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_new(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f"{path.name}.partial.{os.getpid()}")
    with temporary.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _json_new(path: Path, value: Any) -> None:
    _write_new(
        path,
        (
            json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False)
            + "\n"
        ).encode("utf-8"),
    )


def _status(run: Path) -> tuple[str, str]:
    if (run / "SUPERSEDED.md").is_file():
        return "superseded", "This run is retained for provenance only."
    if (run / "FAILED_ATTEMPT.md").is_file() or (run / "failure.json").is_file():
        return "failed", "This run produced no accepted measurement result."
    return (
        "native_stage_artifacts_present",
        "See native stage files; missing metrics remain unavailable.",
    )


def normalize_run(run: Path, *, dry_run: bool = False) -> dict[str, Any]:
    if not run.is_dir() or run.is_symlink():
        raise ValueError(f"run path is absent or a reparse/symlink: {run}")
    actions: list[str] = []
    for name in REQUIRED_DIRECTORIES:
        path = run / name
        if not path.exists():
            actions.append(f"mkdir:{name}")
            if not dry_run:
                path.mkdir()
        elif not path.is_dir() or path.is_symlink():
            raise ValueError(f"required run directory is unsafe: {path}")

    for source in sorted(run.glob("*.csv")):
        destination = run / "tables" / source.name
        if not destination.exists():
            actions.append(f"copy_table:{source.name}")
            if not dry_run:
                temporary = destination.with_name(
                    f"{destination.name}.partial.{os.getpid()}"
                )
                shutil.copyfile(source, temporary)
                os.replace(temporary, destination)

    status, note = _status(run)
    if not (run / "resolved_config.json").exists():
        actions.append("create:resolved_config.json")
        if not dry_run:
            _json_new(
                run / "resolved_config.json",
                {
                    "schema": "rankbounds-token-certification-layout-wrapper-v1",
                    "run_id": run.name,
                    "status": status,
                    "scientific_configuration": "see native stage artifacts",
                },
            )
    if not (run / "summary.json").exists():
        actions.append("create:summary.json")
        if not dry_run:
            _json_new(
                run / "summary.json",
                {
                    "schema": "rankbounds-token-certification-layout-summary-v1",
                    "run_id": run.name,
                    "status": status,
                    "measurement_availability": "unavailable_without_native_summary",
                    "certificate_claim": False,
                    "note": note,
                },
            )
    if not (run / "provenance.json").exists():
        actions.append("create:provenance.json")
        if not dry_run:
            native = {}
            for path in sorted(run.iterdir(), key=lambda item: item.name):
                if (
                    path.is_file()
                    and path.name not in REQUIRED_FILES
                    and not path.is_symlink()
                ):
                    native[path.name] = {
                        "bytes": path.stat().st_size,
                        "sha256": _hash(path),
                    }
            _json_new(
                run / "provenance.json",
                {
                    "schema": "rankbounds-token-certification-layout-provenance-v1",
                    "run_id": run.name,
                    "native_root_artifacts_before_layout_metadata": native,
                },
            )
    if not (run / "STATUS.md").exists():
        actions.append("create:STATUS.md")
        if not dry_run:
            _write_new(
                run / "STATUS.md",
                (
                    "# Run status\n\n"
                    f"Status: `{status}`\n\n{note}\n"
                ).encode("utf-8"),
            )
    if not (run / "REPORT.md").exists():
        actions.append("create:REPORT.md")
        if not dry_run:
            _write_new(
                run / "REPORT.md",
                (
                    "# Run report\n\n"
                    f"Run: `{run.name}`\n\n"
                    f"Status: `{status}`\n\n{note}\n\n"
                    "This layout wrapper does not reinterpret a missing result "
                    "as zero and does not add an evidence grade.\n"
                ).encode("utf-8"),
            )
    return {"run_id": run.name, "actions": actions}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.work_dir.resolve()
    runs = root / "runs"
    runs.relative_to(root)
    results = [
        normalize_run(path, dry_run=args.dry_run)
        for path in sorted(runs.iterdir(), key=lambda item: item.name)
        if path.is_dir() and not path.is_symlink()
    ]
    missing = []
    if not args.dry_run:
        for run in runs.iterdir():
            if not run.is_dir():
                continue
            for name in (*REQUIRED_DIRECTORIES, *REQUIRED_FILES):
                if not (run / name).exists():
                    missing.append(f"{run.name}/{name}")
    print(
        json.dumps(
            {
                "run_count": len(results),
                "dry_run": args.dry_run,
                "actions": sum(len(item["actions"]) for item in results),
                "missing_after": missing,
            },
            indent=2,
        )
    )
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
