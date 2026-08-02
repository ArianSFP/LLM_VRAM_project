"""Fail-closed run-bundle and scientific-table helpers.

The helpers intentionally know nothing about model payloads.  They enforce the
identity fields required for every scientific table row and make unavailable
results explicit rather than manufacturing numeric zeroes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


class ReportingError(RuntimeError):
    """Raised when a run bundle or table would be scientifically ambiguous."""


REQUIRED_ROW_FIELDS: tuple[str, ...] = (
    "run_id",
    "source_parent_commit",
    "source_experiment_head",
    "new_experiment_head",
    "model_sha",
    "trace_sha",
    "split",
    "sequence",
    "token_position",
    "evidence_grade",
    "layer",
    "projection",
    "expert",
    "candidate",
    "competitor",
    "competitor_count",
    "precision",
    "method",
    "basis",
    "rank",
    "complete_vocabulary_status",
    "route_status",
    "containment_status",
    "heldout_opened_status",
)

RUN_CHILDREN: tuple[str, ...] = (
    "tables",
    "plots",
    "checkpoints",
    "logs",
    "failures",
)


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )


def atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_json(path: Path, value: Any) -> None:
    atomic_bytes(path, _json_bytes(value))


def atomic_text(path: Path, value: str) -> None:
    atomic_bytes(path, value.encode("utf-8"))


def sha256_file(path: Path, *, chunk_bytes: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_rows(rows: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    if not rows:
        raise ReportingError("scientific table may not be empty")
    fields = tuple(rows[0].keys())
    missing = [field for field in REQUIRED_ROW_FIELDS if field not in fields]
    if missing:
        raise ReportingError(f"scientific table is missing identity fields: {missing}")
    if len(set(fields)) != len(fields):
        raise ReportingError("scientific table contains duplicate field names")
    for index, row in enumerate(rows):
        if tuple(row.keys()) != fields:
            raise ReportingError(f"row {index} field order/schema differs")
        empty = [field for field in REQUIRED_ROW_FIELDS if row[field] is None or row[field] == ""]
        if empty:
            raise ReportingError(f"row {index} has empty identity fields: {empty}")
        if row["heldout_opened_status"] not in (True, False, "true", "false"):
            raise ReportingError(f"row {index} has invalid heldout status")
    return fields


def atomic_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields = validate_rows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def create_run_bundle(
    work_dir: Path,
    run_id: str,
    *,
    resolved_config: Mapping[str, Any],
    provenance: Mapping[str, Any],
    initial_status: str = "in_progress",
) -> Path:
    if not run_id or any(character in run_id for character in "\\/:"):
        raise ReportingError("run_id must be a nonempty path-safe name")
    root = work_dir.resolve(strict=True)
    run_dir = root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    for child in RUN_CHILDREN:
        (run_dir / child).mkdir(parents=True, exist_ok=True)
    atomic_json(run_dir / "resolved_config.json", dict(resolved_config))
    atomic_json(run_dir / "provenance.json", dict(provenance))
    atomic_json(
        run_dir / "summary.json",
        {"run_id": run_id, "status": initial_status, "results_available": False},
    )
    atomic_text(run_dir / "STATUS.md", f"# Status\n\n{initial_status}\n")
    atomic_text(
        run_dir / "REPORT.md",
        "# Report\n\nNo scientific result is available until this run completes.\n",
    )
    return run_dir


def unavailable_record(reason: str, *, blocking_operation: str | None = None) -> dict[str, Any]:
    if not reason.strip():
        raise ReportingError("an unavailable result requires a reason")
    return {
        "availability": "unavailable",
        "numeric_value": None,
        "reason": reason,
        "blocking_operation": blocking_operation,
    }


def remote_only_manifest(
    entries: Iterable[Mapping[str, Any]], *, root: str = "/workspace"
) -> dict[str, Any]:
    normalized: list[dict[str, Any]] = []
    prefix = root.rstrip("/") + "/"
    for entry in entries:
        path = str(entry.get("remote_path", ""))
        if not path.startswith(prefix):
            raise ReportingError(f"remote-only path is outside {root}: {path}")
        if "reason" not in entry or not str(entry["reason"]).strip():
            raise ReportingError(f"remote-only artifact lacks a reason: {path}")
        normalized.append(dict(entry))
    return {
        "schema": "rankbounds-k2-remote-only-manifest-v1",
        "root": root,
        "entries": sorted(normalized, key=lambda item: str(item["remote_path"])),
    }
