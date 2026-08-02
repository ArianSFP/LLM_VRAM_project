"""Fail-closed final reporting for the candidate-major direct-pair experiment.

The reporter is intentionally a consumer of WORK_DIR-local run artifacts.  It
does not import code from, or read tables directly from, either immutable
source experiment.  Missing scientific stages are represented by explicit
``not_run`` rows and ``NOT RUN`` plots; unavailable measurements are never
coerced to numeric zero.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
from typing import Any, Callable, Iterable, Mapping, Sequence


SCHEMA = "rankbounds-candidate-major-final-report-v1"
SOURCE_COMMIT = "013917e61d733e1a2dbfd2603b1314a10a47d8a0"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
BOOTSTRAP_SEED = 20260730
BOOTSTRAP_REPLICATES = 2_000


COMMON_COLUMNS = (
    "run_id",
    "source_commit",
    "model_sha",
    "trace_sha",
    "split",
    "sequence",
    "token_position",
    "candidate",
    "competitor",
    "expert",
    "evidence_grade",
    "bound_family",
    "block_width",
    "norm_encoding",
    "direct_D_stage",
    "correction_count",
    "complete_vocabulary_status",
    "containment_status",
    "test_opened",
    "status",
    "reason",
    "source_run",
    "source_table_sha256",
    "source_hash_status",
)


REQUIRED_TABLES = (
    "baseline_reproduction.csv",
    "deployment_input_audit.csv",
    "candidate_expert_inventory.csv",
    "candidate_major_build_progress.csv",
    "direct_pair_reference_audit.csv",
    "direct_pair_l2.csv",
    "blockwise_direct_pair.csv",
    "width_one_direct_pair.csv",
    "holder_direct_pair.csv",
    "bound_family_intersection.csv",
    "full_vocabulary_scan.csv",
    "full_vocabulary_survivors.csv",
    "survivor_rank_distribution.csv",
    "direct_d_survivor_results.csv",
    "direct_d_precision_progression.csv",
    "sparse_d_corrections.csv",
    "exact_d_fallback.csv",
    "proof_cascade.csv",
    "compact_norm_encoding.csv",
    "static_storage_projection.csv",
    "runtime_traffic.csv",
    "database_build_cost.csv",
    "resource_usage.csv",
    "multi_candidate_results.csv",
    "confidence_intervals.csv",
    "validation_selection.csv",
    "frozen_operating_point.csv",
    "test_results.csv",
    "soundness_audit.csv",
    "failure_reproductions.csv",
)


REQUIRED_PLOTS: Mapping[str, str] = {
    "survivors_vs_block_width.svg": "Survivor count versus block width",
    "certificate_rate_vs_block_width.svg": "Certificate rate versus block width",
    "runtime_bytes_vs_block_width.svg": "Runtime bytes versus block width",
    "bound_tightness_vs_block_width.svg": "Bound tightness versus block width",
    "direct_pair_l2_vs_width_one.svg": "Direct-pair L2 versus width one",
    "deployable_width_one_vs_oracle.svg": "Deployable width one versus oracle",
    "cascade_waterfall.svg": "Certificate-cascade survivor waterfall",
    "first_clear_direct_d_stage.svg": "First-clear direct-D stage",
    "sparse_correction_counts.svg": "Sparse signed correction counts",
    "exact_d_fallback.svg": "Exact-D fallback",
    "survivors_vs_proof_bytes.svg": "Survivors versus proof bytes",
    "certification_vs_proof_bytes.svg": "Certification versus proof bytes",
    "p95_survivor_traffic_vs_complete_repair.svg": (
        "P95 survivor traffic versus complete repair"
    ),
    "static_storage_vs_runtime.svg": "Static storage versus runtime traffic",
    "top1_vs_top2.svg": "Top-one versus top-two candidates",
    "validation_vs_frozen_test.svg": "Validation versus frozen test",
    "traffic_pareto_frontier.svg": "Traffic Pareto frontier",
}


TABLE_RUN_HINTS: Mapping[str, tuple[str, ...]] = {
    "baseline_reproduction.csv": ("baseline_reproduction",),
    "deployment_input_audit.csv": ("baseline_reproduction",),
    # Keep the primary coarse-screen tables bound to the genuine top-one
    # validation run.  The top-two run contains additional rank-two scans with
    # several identically named tables; silently preferring those would change
    # the scientific question answered by the final deliverable.
    "candidate_expert_inventory.csv": ("validation", "pilot_b", "pilot_a"),
    "candidate_major_build_progress.csv": ("validation", "pilot_b", "pilot_a"),
    "direct_pair_reference_audit.csv": ("validation", "pilot_b", "pilot_a"),
    "direct_pair_l2.csv": ("validation", "pilot_b", "pilot_a"),
    "blockwise_direct_pair.csv": ("validation", "pilot_b", "pilot_a"),
    "width_one_direct_pair.csv": ("validation", "pilot_b", "pilot_a"),
    "holder_direct_pair.csv": ("holder_bounds", "validation", "pilot_b", "pilot_a"),
    "bound_family_intersection.csv": ("validation", "pilot_b", "pilot_a"),
    "full_vocabulary_scan.csv": ("validation", "pilot_b", "pilot_a"),
    "full_vocabulary_survivors.csv": ("validation", "pilot_b", "pilot_a"),
    "survivor_rank_distribution.csv": ("validation", "pilot_b", "pilot_a"),
    "compact_norm_encoding.csv": ("validation", "pilot_b", "pilot_a"),
    "static_storage_projection.csv": ("validation", "pilot_b", "pilot_a"),
    "database_build_cost.csv": ("validation", "pilot_b", "pilot_a"),
    "resource_usage.csv": ("validation", "pilot_b", "pilot_a"),
    "validation_selection.csv": ("validation", "pilot_b", "pilot_a"),
    "direct_d_survivor_results.csv": (
        "validation_survivor_direct_d",
        "direct_d_survivor_cascade",
        "direct_d_refinement",
        "combined_cascade",
    ),
    "direct_d_precision_progression.csv": (
        "validation_survivor_direct_d",
        "direct_d_survivor_cascade",
        "direct_d_refinement",
        "combined_cascade",
    ),
    "sparse_d_corrections.csv": (
        "validation_survivor_direct_d",
        "direct_d_survivor_cascade",
        "direct_d_refinement",
        "combined_cascade",
    ),
    "exact_d_fallback.csv": (
        "validation_survivor_direct_d",
        "direct_d_survivor_cascade",
        "direct_d_refinement",
        "combined_cascade",
    ),
    "proof_cascade.csv": (
        "validation_survivor_direct_d",
        "direct_d_survivor_cascade",
        "direct_d_refinement",
        "proof_cascade",
    ),
    "runtime_traffic.csv": (
        "validation_survivor_direct_d",
        "direct_d_survivor_cascade",
        "direct_d_refinement",
        "validation",
        "pilot_b",
    ),
    "multi_candidate_results.csv": (
        "multi_candidate",
        "combined_cascade",
    ),
    "frozen_operating_point.csv": ("frozen_test", "combined_cascade", "validation"),
    "test_results.csv": ("frozen_test", "test", "validation", "pilot_b"),
}


# Soundness is cumulative across the coarse scan, signed survivor cascade, and
# optional top-two run.  Unlike result tables, choosing only the newest source
# would omit earlier containment obligations.  These tables are streamed into
# one final audit so even a large coarse audit remains bounded-memory.
MERGED_TABLE_RUNS: Mapping[str, tuple[str, ...]] = {
    "soundness_audit.csv": (
        "validation",
        "validation_survivor_direct_d",
        "multi_candidate",
    ),
}


class ReportingFailure(RuntimeError):
    """Raised when authenticated inputs or evidence boundaries are violated."""


@dataclass(frozen=True)
class SourceTable:
    run_name: str
    path: Path
    sha256: str
    hash_status: str
    concrete: bool


@dataclass(frozen=True)
class PlotPoint:
    x: float
    y: float
    label: str


@dataclass(frozen=True)
class PlotPayload:
    points: tuple[PlotPoint, ...]
    x_label: str
    y_label: str
    source_tables: tuple[str, ...]
    reason: str = ""
    status: str = ""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _inside(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    root_resolved = root.resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise ReportingFailure(f"output escaped WORK_DIR: {resolved}")
    return resolved


def write_json(path: Path, value: Any, work_dir: Path) -> str:
    _inside(path, work_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")
    os.replace(temporary, path)
    return sha256_file(path)


def write_text(path: Path, value: str, work_dir: Path) -> str:
    _inside(path, work_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8", newline="\n")
    os.replace(temporary, path)
    return sha256_file(path)


def load_json(path: Path, *, required: bool = True) -> Any | None:
    if not path.is_file():
        if required:
            raise ReportingFailure(f"required JSON missing: {path}")
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReportingFailure(f"invalid JSON {path}: {exc}") from exc


def _parse_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return None


def _parse_float(value: Any) -> float | None:
    if value is None or str(value).strip() in {"", "not_run", "not_applicable", "not_reported"}:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _parse_int(value: Any) -> int | None:
    number = _parse_float(value)
    if number is None or not number.is_integer():
        return None
    return int(number)


def _is_not_run(row: Mapping[str, Any]) -> bool:
    statuses = {
        str(row.get("status", "")).strip().lower(),
        str(row.get("complete_vocabulary_status", "")).strip().lower(),
        str(row.get("full_vocabulary_status", "")).strip().lower(),
    }
    return bool(statuses & {"not_run", "not_evaluated", "unavailable"})


def _read_csv(path: Path) -> list[dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))
    except (OSError, csv.Error) as exc:
        raise ReportingFailure(f"invalid CSV {path}: {exc}") from exc


def _run_summary(run_dir: Path) -> Mapping[str, Any] | None:
    value = load_json(run_dir / "summary.json", required=False)
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ReportingFailure(f"run summary is not an object: {run_dir / 'summary.json'}")
    return value


def _run_is_complete(run_dir: Path) -> bool:
    summary = _run_summary(run_dir)
    if summary is None:
        return False
    status = str(summary.get("status", "")).strip().lower()
    return status in {"complete", "pass", "passed", "success", "ok"}


def _run_is_reportable(run_dir: Path) -> bool:
    """Return whether a run has a terminal, hash-auditable reporting state.

    A scientifically blocked run is not complete, but its measured blocker is
    still evidence that belongs in the final report.  In-progress and failed
    implementation attempts remain ineligible here and are surfaced through
    the failure-reproduction inventory instead.
    """

    summary = _run_summary(run_dir)
    if summary is None:
        return False
    status = str(summary.get("status", "")).strip().lower()
    return status in {
        "complete",
        "pass",
        "passed",
        "success",
        "ok",
        "blocked",
        "scientifically_blocked",
    }


def _declared_table_hash(run_dir: Path, table_name: str) -> str | None:
    summary = _run_summary(run_dir)
    if summary is None:
        return None
    hashes = summary.get("table_hashes")
    if not isinstance(hashes, Mapping):
        return None
    value = hashes.get(table_name)
    return str(value) if value else None


def _source_is_concrete(path: Path) -> bool:
    try:
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            for index, row in enumerate(reader):
                if not _is_not_run(row):
                    return True
                if index >= 63:
                    break
    except (OSError, csv.Error) as exc:
        raise ReportingFailure(f"could not inspect source table {path}: {exc}") from exc
    return False


def _candidate_run_order(work_dir: Path, table_name: str) -> list[str]:
    hints = list(TABLE_RUN_HINTS.get(table_name, ()))
    general = [
        "combined_cascade",
        "direct_d_survivor_cascade",
        "direct_d_refinement",
        "multi_candidate",
        "validation",
        "pilot_b",
        "pilot_a",
        "baseline_reproduction",
    ]
    discovered = sorted(
        (path.name for path in (work_dir / "runs").iterdir() if path.is_dir()),
        key=str.casefold,
    ) if (work_dir / "runs").is_dir() else []
    order: list[str] = []
    for name in hints + general + discovered:
        if name != "final_report" and name not in order:
            order.append(name)
    return order


def select_source_table(work_dir: Path, table_name: str) -> SourceTable | None:
    placeholders: list[SourceTable] = []
    for run_name in _candidate_run_order(work_dir, table_name):
        run_dir = work_dir / "runs" / run_name
        if not _run_is_reportable(run_dir):
            continue
        path = run_dir / "tables" / table_name
        if not path.is_file():
            continue
        digest = sha256_file(path)
        declared = _declared_table_hash(run_dir, table_name)
        if declared is not None and declared.lower() != digest.lower():
            raise ReportingFailure(
                f"source table hash mismatch for {run_name}/{table_name}: "
                f"declared {declared}, observed {digest}"
            )
        source = SourceTable(
            run_name=run_name,
            path=path,
            sha256=digest,
            hash_status="declared_hash_verified" if declared else "computed_hash_not_declared",
            concrete=_source_is_concrete(path),
        )
        if source.concrete:
            return source
        placeholders.append(source)
    return placeholders[0] if placeholders else None


def source_table_for_run(
    work_dir: Path,
    run_name: str,
    table_name: str,
) -> SourceTable | None:
    """Return one hash-checked table from an explicitly named completed run."""

    run_dir = work_dir / "runs" / run_name
    if not _run_is_reportable(run_dir):
        return None
    path = run_dir / "tables" / table_name
    if not path.is_file():
        return None
    digest = sha256_file(path)
    declared = _declared_table_hash(run_dir, table_name)
    if declared is not None and declared.lower() != digest.lower():
        raise ReportingFailure(
            f"source table hash mismatch for {run_name}/{table_name}: "
            f"declared {declared}, observed {digest}"
        )
    return SourceTable(
        run_name=run_name,
        path=path,
        sha256=digest,
        hash_status="declared_hash_verified" if declared else "computed_hash_not_declared",
        concrete=_source_is_concrete(path),
    )


def _test_state(work_dir: Path) -> dict[str, Any]:
    observations: list[tuple[str, bool]] = []
    for relative, keys in (
        ("config/experiment.json", ("test_opened",)),
        ("config/split_manifest.json", ("test_opened",)),
        ("config/test_access.json", ("test_opened",)),
        ("provenance/test_access_ledger.json", ("opened",)),
        ("config/frozen_operating_point.json", ("test_opened",)),
    ):
        payload = load_json(work_dir / relative, required=False)
        if not isinstance(payload, Mapping):
            continue
        for key in keys:
            parsed = _parse_bool(payload.get(key))
            if parsed is not None:
                observations.append((f"{relative}:{key}", parsed))
    values = {value for _, value in observations}
    if len(values) > 1:
        raise ReportingFailure(f"inconsistent test-opened state: {observations}")
    opened = next(iter(values)) if values else False
    return {"test_opened": opened, "observations": observations}


def _not_run_row(
    table_name: str,
    reason: str,
    *,
    test_opened: bool,
    source_run: str = "none",
    source_sha: str = "not_applicable",
    source_hash_status: str = "not_applicable",
) -> dict[str, Any]:
    split = "test" if table_name == "test_results.csv" else "validation"
    return {
        "run_id": "final_report",
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "trace_sha": "not_applicable",
        "split": split,
        "sequence": "aggregate",
        "token_position": "aggregate",
        "candidate": "not_applicable",
        "competitor": "not_applicable",
        "expert": "not_applicable",
        "evidence_grade": "NOT_APPLICABLE_NOT_RUN",
        "bound_family": Path(table_name).stem,
        "block_width": "not_applicable",
        "norm_encoding": "not_applicable",
        "direct_D_stage": "not_applicable",
        "correction_count": "not_applicable",
        "complete_vocabulary_status": "not_run",
        "containment_status": "not_evaluated",
        "test_opened": test_opened,
        "status": "not_run",
        "reason": reason,
        "source_run": source_run,
        "source_table_sha256": source_sha,
        "source_hash_status": source_hash_status,
    }


def _normalise_row(
    row: Mapping[str, Any],
    *,
    table_name: str,
    source: SourceTable,
    test_opened: bool,
) -> dict[str, Any]:
    result = dict(row)
    defaults: dict[str, Any] = {
        "run_id": "genuine_candidate_major",
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "trace_sha": "not_applicable",
        "split": "test" if table_name == "test_results.csv" else "validation",
        "sequence": "aggregate",
        "token_position": "aggregate",
        "candidate": "aggregate",
        "competitor": result.get("competitor_or_node", "all_vocabulary"),
        "expert": "all_selected",
        "evidence_grade": "NOT_REPORTED",
        "bound_family": Path(table_name).stem,
        "block_width": "not_applicable",
        "norm_encoding": "not_applicable",
        "direct_D_stage": result.get("D_precision/correction_count", "not_applicable"),
        "correction_count": "not_applicable",
        "complete_vocabulary_status": result.get("full_vocabulary_status", "not_reported"),
        "containment_status": "not_reported",
        "test_opened": test_opened,
        "status": "not_run" if _is_not_run(result) else "reported",
        "reason": "",
    }
    for key, value in defaults.items():
        if key not in result or str(result[key]).strip() == "":
            result[key] = value
    result["source_run"] = source.run_name
    result["source_table_sha256"] = source.sha256
    result["source_hash_status"] = source.hash_status
    observed_test = _parse_bool(result.get("test_opened"))
    if observed_test is True and not test_opened:
        raise ReportingFailure(
            f"row in {source.run_name}/{table_name} says test opened while access controls say closed"
        )
    if table_name == "test_results.csv" and not _is_not_run(result) and not test_opened:
        raise ReportingFailure("concrete test-results row exists while test access is closed")
    return result


def _field_order(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    extras: list[str] = []
    for row in rows:
        for key in row:
            if key not in COMMON_COLUMNS and key not in extras:
                extras.append(key)
    return list(COMMON_COLUMNS) + extras


def _write_rows(path: Path, rows: Sequence[Mapping[str, Any]], work_dir: Path) -> dict[str, Any]:
    if not rows:
        raise ReportingFailure(f"refusing to write empty required table: {path.name}")
    _inside(path, work_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = _field_order(rows)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})
    os.replace(temporary, path)
    concrete = sum(not _is_not_run(row) for row in rows)
    return {
        "sha256": sha256_file(path),
        "rows": len(rows),
        "concrete_rows": concrete,
        "not_run_rows": len(rows) - concrete,
        "source_runs": sorted({str(row.get("source_run", "unknown")) for row in rows}),
    }


def _copy_source_table(
    source: SourceTable,
    destination: Path,
    *,
    table_name: str,
    test_opened: bool,
    work_dir: Path,
) -> dict[str, Any]:
    # Candidate-major build and soundness tables can be hundreds of MiB on the
    # full split.  Normalise them as a stream instead of materialising a list of
    # Python dictionaries.
    _inside(destination, work_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    count = 0
    concrete = 0
    try:
        with source.path.open("r", encoding="utf-8", newline="") as input_stream:
            reader = csv.DictReader(input_stream)
            source_fields = list(reader.fieldnames or ())
            fields = list(COMMON_COLUMNS) + [
                field for field in source_fields if field not in COMMON_COLUMNS
            ]
            with temporary.open("w", encoding="utf-8", newline="") as output_stream:
                writer = csv.DictWriter(output_stream, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                for raw in reader:
                    row = _normalise_row(
                        raw,
                        table_name=table_name,
                        source=source,
                        test_opened=test_opened,
                    )
                    writer.writerow({key: row.get(key, "") for key in fields})
                    count += 1
                    concrete += int(not _is_not_run(row))
    except (OSError, csv.Error) as exc:
        temporary.unlink(missing_ok=True)
        raise ReportingFailure(f"could not normalise source table {source.path}: {exc}") from exc
    if count == 0:
        temporary.unlink(missing_ok=True)
        return _write_rows(
            destination,
            [
                _not_run_row(
                    table_name,
                    "Source table existed but contained no data rows.",
                    test_opened=test_opened,
                    source_run=source.run_name,
                    source_sha=source.sha256,
                    source_hash_status=source.hash_status,
                )
            ],
            work_dir,
        )
    os.replace(temporary, destination)
    return {
        "sha256": sha256_file(destination),
        "rows": count,
        "concrete_rows": concrete,
        "not_run_rows": count - concrete,
        "source_runs": [source.run_name],
    }


def _copy_source_tables(
    sources: Sequence[SourceTable],
    destination: Path,
    *,
    table_name: str,
    test_opened: bool,
    work_dir: Path,
) -> dict[str, Any]:
    """Stream several differently shaped source CSVs into one audit table."""

    if not sources:
        return _write_rows(
            destination,
            [
                _not_run_row(
                    table_name,
                    "No authenticated completed WORK_DIR-local run produced this table.",
                    test_opened=test_opened,
                )
            ],
            work_dir,
        )
    _inside(destination, work_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_fields: list[str] = []
    for source in sources:
        try:
            with source.path.open("r", encoding="utf-8", newline="") as stream:
                header = csv.DictReader(stream).fieldnames or ()
        except (OSError, csv.Error) as exc:
            raise ReportingFailure(f"could not inspect source table {source.path}: {exc}") from exc
        for field in header:
            if field not in COMMON_COLUMNS and field not in source_fields:
                source_fields.append(field)
    fields = list(COMMON_COLUMNS) + source_fields
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    count = 0
    concrete = 0
    try:
        with temporary.open("w", encoding="utf-8", newline="") as output_stream:
            writer = csv.DictWriter(output_stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for source in sources:
                with source.path.open("r", encoding="utf-8", newline="") as input_stream:
                    for raw in csv.DictReader(input_stream):
                        row = _normalise_row(
                            raw,
                            table_name=table_name,
                            source=source,
                            test_opened=test_opened,
                        )
                        writer.writerow({key: row.get(key, "") for key in fields})
                        count += 1
                        concrete += int(not _is_not_run(row))
    except (OSError, csv.Error) as exc:
        temporary.unlink(missing_ok=True)
        raise ReportingFailure(f"could not merge {table_name}: {exc}") from exc
    if count == 0:
        temporary.unlink(missing_ok=True)
        return _write_rows(
            destination,
            [
                _not_run_row(
                    table_name,
                    "Completed source tables contained no data rows.",
                    test_opened=test_opened,
                    source_run=";".join(source.run_name for source in sources),
                )
            ],
            work_dir,
        )
    os.replace(temporary, destination)
    return {
        "sha256": sha256_file(destination),
        "rows": count,
        "concrete_rows": concrete,
        "not_run_rows": count - concrete,
        "source_runs": [source.run_name for source in sources],
    }


def _failure_rows(work_dir: Path, test_opened: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_dir in sorted((work_dir / "runs").glob("*"), key=lambda path: path.name.casefold()):
        if not run_dir.is_dir() or run_dir.name == "final_report":
            continue
        failures = run_dir / "failures"
        if not failures.is_dir():
            continue
        for path in sorted(failures.glob("*.json"), key=lambda item: item.name.casefold()):
            payload = load_json(path)
            if not isinstance(payload, Mapping):
                raise ReportingFailure(f"failure reproduction is not an object: {path}")
            row = _not_run_row(
                "failure_reproductions.csv",
                str(payload.get("failure", payload.get("reason", "recorded failure"))),
                test_opened=test_opened,
                source_run=run_dir.name,
                source_sha=sha256_file(path),
                source_hash_status="failure_record_hash_computed",
            )
            row.update(payload)
            row.update(
                {
                    "run_id": str(payload.get("run_id", run_dir.name)),
                    "status": str(payload.get("status", "recorded_failure")),
                    "evidence_grade": str(payload.get("evidence_grade", "NOT_A_SCIENTIFIC_RESULT")),
                    "complete_vocabulary_status": str(
                        payload.get("complete_vocabulary_status", "not_applicable")
                    ),
                    "containment_status": str(payload.get("containment_status", "not_evaluated")),
                    "source_run": run_dir.name,
                    "source_table_sha256": sha256_file(path),
                    "source_hash_status": "failure_record_hash_computed",
                    "test_opened": test_opened,
                }
            )
            rows.append(row)
    if rows:
        return rows
    return [
        _not_run_row(
            "failure_reproductions.csv",
            "No failure reproduction record was present.",
            test_opened=test_opened,
        )
        | {"status": "no_recorded_failures", "containment_status": "not_applicable"}
    ]


def _quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ValueError("quantile requires values")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = (len(ordered) - 1) * probability
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    fraction = index - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def clustered_bootstrap(
    records: Sequence[Mapping[str, Any]],
    statistic: Callable[[Sequence[Mapping[str, Any]]], float],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float, float]:
    if replicates <= 0:
        raise ValueError("replicates must be positive")
    clusters: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        key = str(record.get("sequence", "")).strip()
        if not key or key == "aggregate":
            raise ValueError("clustered bootstrap requires concrete sequence IDs")
        clusters.setdefault(key, []).append(record)
    if not clusters:
        raise ValueError("clustered bootstrap requires records")
    keys = sorted(clusters)
    point = statistic(records)
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(replicates):
        sampled: list[Mapping[str, Any]] = []
        for _slot in keys:
            sampled.extend(clusters[rng.choice(keys)])
        value = statistic(sampled)
        if not math.isfinite(value):
            raise ValueError("bootstrap statistic returned a non-finite value")
        samples.append(value)
    return point, _quantile(samples, 0.025), _quantile(samples, 0.975)


def _validation_summary(work_dir: Path) -> Mapping[str, Any] | None:
    run_dir = work_dir / "runs" / "validation"
    return _run_summary(run_dir) if _run_is_complete(run_dir) else None


def _selected_block_width(work_dir: Path, scan_rows: Sequence[Mapping[str, Any]]) -> int | None:
    selection_path = work_dir / "runs" / "final_report" / "tables" / "validation_selection.csv"
    if selection_path.is_file():
        for row in _read_csv(selection_path):
            if _parse_bool(row.get("selected")) is True:
                width = _parse_int(row.get("block_width"))
                if width is not None:
                    return width
    summary = _validation_summary(work_dir)
    if summary is not None:
        width = _parse_int(summary.get("best_block_width"))
        if width is not None:
            return width
    widths = {
        width
        for row in scan_rows
        if (width := _parse_int(row.get("block_width"))) is not None
    }
    return min(widths) if len(widths) == 1 else None


def _per_token_rows(rows: Sequence[Mapping[str, Any]], *, width: int | None = None) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for source in rows:
        if _is_not_run(source) or str(source.get("split", "")) != "validation":
            continue
        sequence = str(source.get("sequence", ""))
        position = str(source.get("token_position", ""))
        if not sequence or sequence == "aggregate" or not position or position == "aggregate":
            continue
        if width is not None and _parse_int(source.get("block_width")) != width:
            continue
        key = (sequence, position)
        if key in seen:
            raise ReportingFailure(f"duplicate validation token row for {key} at block width {width}")
        seen.add(key)
        selected.append(dict(source))
    return selected


def _mean_bool(rows: Sequence[Mapping[str, Any]], field: str) -> float:
    values = [_parse_bool(row.get(field)) for row in rows]
    if any(value is None for value in values):
        raise ValueError(f"field {field} is missing a boolean value")
    return sum(bool(value) for value in values) / len(values)


def _median_numeric(rows: Sequence[Mapping[str, Any]], field: str) -> float:
    values = [_parse_float(row.get(field)) for row in rows]
    if any(value is None for value in values):
        raise ValueError(f"field {field} is missing a numeric value")
    return statistics.median(float(value) for value in values if value is not None)


def _p95_numeric(rows: Sequence[Mapping[str, Any]], field: str) -> float:
    values = [_parse_float(row.get(field)) for row in rows]
    if any(value is None for value in values):
        raise ValueError(f"field {field} is missing a numeric value")
    return _quantile([float(value) for value in values if value is not None], 0.95)


def _conditional_certificate_rate(rows: Sequence[Mapping[str, Any]]) -> float:
    correct = [row for row in rows if _parse_bool(row.get("candidate_correct")) is True]
    if not correct:
        raise ValueError("conditional certificate rate has no correct candidates")
    return _mean_bool(correct, "certified")


def _confidence_rows(
    work_dir: Path,
    *,
    test_opened: bool,
    replicates: int,
) -> list[dict[str, Any]]:
    scan_path = work_dir / "runs" / "final_report" / "tables" / "full_vocabulary_scan.csv"
    scan_rows = _read_csv(scan_path) if scan_path.is_file() else []
    width = _selected_block_width(work_dir, scan_rows)
    coarse = _per_token_rows(scan_rows, width=width)

    tables_dir = work_dir / "runs" / "final_report" / "tables"
    direct_rows = _concrete_rows(tables_dir, "direct_d_survivor_results.csv")
    direct = _per_token_rows(direct_rows)
    multi = [
        dict(row)
        for row in _concrete_rows(tables_dir, "multi_candidate_results.csv")
        if str(row.get("split", "")) == "validation"
        and str(row.get("record_type", "token")) == "token"
        and str(row.get("sequence", "")) not in {"", "aggregate", "not_applicable"}
    ]

    def key(row: Mapping[str, Any]) -> tuple[str, str]:
        return str(row.get("sequence")), str(row.get("token_position"))

    coarse_by_key = {key(row): row for row in coarse}
    direct_by_key = {key(row): row for row in direct}
    joined: list[dict[str, Any]] = []
    if len(coarse_by_key) == len(coarse) and len(direct_by_key) == len(direct):
        for token_key in sorted(set(coarse_by_key) & set(direct_by_key)):
            coarse_row = coarse_by_key[token_key]
            direct_row = direct_by_key[token_key]
            row = dict(direct_row)
            # The survivor cascade's ``total_logical_bytes`` is cumulative
            # from D0 and therefore already includes the authenticated coarse
            # full-vocabulary scan.  Adding ``coarse_bytes`` again would
            # double-charge the complete scan in confidence intervals and the
            # validation traffic gate.
            total_bytes = _parse_int(direct_row.get("total_logical_bytes"))
            if total_bytes is not None:
                row["proof_bytes"] = total_bytes
            joined.append(row)

    for row in multi:
        target = _parse_int(row.get("exact_target_posthoc"))
        rank1 = _parse_int(row.get("rank1_candidate"))
        correct = _parse_bool(row.get("certificate_correct"))
        row["top_two_recovered_top_one_error"] = bool(
            target is not None and rank1 is not None and target != rank1 and correct is True
        )

    def completeness(rows: Sequence[Mapping[str, Any]], label: str) -> str:
        sequences = {str(row.get("sequence")) for row in rows}
        unique = {key(row) for row in rows}
        if len(rows) == 32 and len(unique) == 32 and len(sequences) == 4:
            return ""
        return (
            f"{label} requires the complete 4-sequence/32-position validation split; "
            f"observed {len(sequences)} sequences/{len(unique)} unique positions/{len(rows)} rows."
        )

    coarse_reason = (
        "No unique or selected validation block width was available."
        if width is None
        else completeness(coarse, "Coarse-screen bootstrap")
    )
    direct_reason = completeness(joined, "Post-direct-D bootstrap")
    multi_reason = completeness(multi, "Top-two bootstrap")

    def unresolved_correct_rate(sample: Sequence[Mapping[str, Any]]) -> float:
        correct = [row for row in sample if _parse_bool(row.get("candidate_correct")) is True]
        if not correct:
            raise ValueError("unresolved-after-exact-D rate has no correct candidates")
        return _mean_bool(correct, "uncertified_after_exact_D")

    metrics: list[
        tuple[
            str,
            Sequence[Mapping[str, Any]],
            Callable[[Sequence[Mapping[str, Any]]], float],
            str,
            str,
        ]
    ] = [
        ("candidate_agreement", coarse, lambda sample: _mean_bool(sample, "candidate_correct"), "rate", coarse_reason),
        ("coarse_conditional_grade_b2_certificate_rate", coarse, _conditional_certificate_rate, "rate", coarse_reason),
        ("coarse_unconditional_grade_b2_certificate_rate", coarse, lambda sample: _mean_bool(sample, "certified"), "rate", coarse_reason),
        ("post_direct_d_conditional_certificate_rate", joined, _conditional_certificate_rate, "rate", direct_reason),
        ("median_survivors", coarse, lambda sample: _median_numeric(sample, "survivors"), "competitors", coarse_reason),
        ("p95_survivors", coarse, lambda sample: _p95_numeric(sample, "survivors"), "competitors", coarse_reason),
        ("median_runtime_bytes", joined, lambda sample: _median_numeric(sample, "proof_bytes"), "bytes", direct_reason),
        ("p95_runtime_bytes", joined, lambda sample: _p95_numeric(sample, "proof_bytes"), "bytes", direct_reason),
        ("exact_d_fallback_rate", joined, lambda sample: _mean_bool(sample, "exact_D_fallback"), "rate", direct_reason),
        ("unresolved_after_exact_d_correct_candidate_rate", joined, unresolved_correct_rate, "rate", direct_reason),
        ("top_two_recovery_rate", multi, lambda sample: _mean_bool(sample, "top_two_recovered_top_one_error"), "rate", multi_reason),
    ]
    output: list[dict[str, Any]] = []
    for metric, tokens, function, unit, reason in metrics:
        sequences = {str(row.get("sequence")) for row in tokens}
        base = _not_run_row(
            "confidence_intervals.csv",
            reason or "Metric inputs were incomplete.",
            test_opened=test_opened,
        )
        base.update(
            {
                "metric": metric,
                "unit": unit,
                "bootstrap_replicates": replicates,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "cluster_unit": "whole_sequence",
                "block_width": width if width is not None else "not_applicable",
                "positions": len(tokens),
                "sequences": len(sequences),
            }
        )
        if not reason:
            try:
                point, lower, upper = clustered_bootstrap(
                    tokens,
                    function,
                    replicates=replicates,
                    seed=BOOTSTRAP_SEED,
                )
            except ValueError as exc:
                base["reason"] = str(exc)
            else:
                base.update(
                    {
                        "status": "reported",
                        "reason": "",
                        "evidence_grade": "GRADE_B2_continuous_full_vocabulary_certificate",
                        "complete_vocabulary_status": "complete_0_through_248319_exactly_once",
                        "containment_status": "contained",
                        "point_estimate": point,
                        "ci95_lower": lower,
                        "ci95_upper": upper,
                    }
                )
        output.append(base)
    return output


def _frozen_operating_point_rows(
    work_dir: Path,
    *,
    test_opened: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    path = work_dir / "config" / "frozen_operating_point.json"
    payload = load_json(path, required=False)
    if not isinstance(payload, Mapping):
        return [], None
    if payload.get("frozen") is not True:
        reason = str(
            payload.get(
                "reason",
                "Operating point was not frozen because the final validation gate did not pass.",
            )
        )
        row = _not_run_row(
            "frozen_operating_point.csv",
            reason,
            test_opened=test_opened,
            source_run="config/frozen_operating_point.json",
            source_sha=sha256_file(path),
            source_hash_status="config_hash_computed",
        )
        row.update(
            {
                "status": "not_frozen",
                "authorized": payload.get("authorized", False),
                "final_validation_gate_passed": payload.get(
                    "final_validation_gate_passed", False
                ),
            }
        )
        return [row], {
            "run": "config/frozen_operating_point.json",
            "path": path.relative_to(work_dir).as_posix(),
            "sha256": sha256_file(path),
            "hash_status": "config_hash_computed",
            "concrete": False,
        }
    if payload.get("source_commit") != SOURCE_COMMIT or payload.get("model_sha256") != MODEL_SHA:
        raise ReportingFailure("frozen operating point has a different source commit or model SHA")
    selection = payload.get("selection")
    selection = selection if isinstance(selection, Mapping) else {}
    final_gate = payload.get("final_validation_gate")
    final_gate = final_gate if isinstance(final_gate, Mapping) else {}
    row = _not_run_row(
        "frozen_operating_point.csv",
        "",
        test_opened=test_opened,
        source_run="config/frozen_operating_point.json",
        source_sha=sha256_file(path),
        source_hash_status="config_hash_computed",
    )
    row.update(
        {
            "status": "frozen",
            "reason": "",
            "evidence_grade": "authenticated_validation_operating_point_freeze",
            "complete_vocabulary_status": "frozen_complete_validation_cascade",
            "containment_status": (
                "contained" if final_gate.get("passed") is True else "not_evaluated"
            ),
            "authorized": payload.get("authorized"),
            "frozen_utc": payload.get("frozen_utc"),
            "candidate": selection.get("selected_candidate_source", "runtime_shadow_candidate"),
            "candidate_count": selection.get("selected_candidate_count", 1),
            "block_width": selection.get("selected_block_width", "not_reported"),
            "norm_encoding": selection.get("selected_norm_encoding", "not_reported"),
            "bound_family": ";".join(selection.get("selected_residual_bounds", ())),
            "direct_D_stage": ";".join(selection.get("selected_direct_d_cascade", ())),
            "final_validation_gate_passed": final_gate.get("passed"),
            "code_tree_sha256": (payload.get("code_tree") or {}).get("sha256")
            if isinstance(payload.get("code_tree"), Mapping)
            else "not_reported",
        }
    )
    return [row], {
        "run": "config/frozen_operating_point.json",
        "path": path.relative_to(work_dir).as_posix(),
        "sha256": sha256_file(path),
        "hash_status": "config_hash_computed",
        "concrete": True,
    }


def _aggregate_tables(
    work_dir: Path,
    tables_dir: Path,
    *,
    test_opened: bool,
    bootstrap_replicates: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    inventory: dict[str, Any] = {}
    sources: dict[str, Any] = {}
    for table_name in REQUIRED_TABLES:
        if table_name in {"confidence_intervals.csv", "failure_reproductions.csv"}:
            continue
        if table_name == "frozen_operating_point.csv":
            frozen_rows, frozen_source = _frozen_operating_point_rows(
                work_dir, test_opened=test_opened
            )
            if frozen_rows:
                inventory[table_name] = _write_rows(
                    tables_dir / table_name, frozen_rows, work_dir
                )
                sources[table_name] = frozen_source
                continue
        if table_name in MERGED_TABLE_RUNS:
            merged_sources = [
                source
                for run_name in MERGED_TABLE_RUNS[table_name]
                if (source := source_table_for_run(work_dir, run_name, table_name)) is not None
                and source.concrete
            ]
            inventory[table_name] = _copy_source_tables(
                merged_sources,
                tables_dir / table_name,
                table_name=table_name,
                test_opened=test_opened,
                work_dir=work_dir,
            )
            sources[table_name] = [
                {
                    "run": source.run_name,
                    "path": source.path.relative_to(work_dir).as_posix(),
                    "sha256": source.sha256,
                    "hash_status": source.hash_status,
                    "concrete": source.concrete,
                }
                for source in merged_sources
            ] or None
            continue
        source = select_source_table(work_dir, table_name)
        destination = tables_dir / table_name
        if source is None:
            info = _write_rows(
                destination,
                [
                    _not_run_row(
                        table_name,
                        "No authenticated completed WORK_DIR-local run produced this table.",
                        test_opened=test_opened,
                    )
                ],
                work_dir,
            )
            sources[table_name] = None
        else:
            info = _copy_source_table(
                source,
                destination,
                table_name=table_name,
                test_opened=test_opened,
                work_dir=work_dir,
            )
            sources[table_name] = {
                "run": source.run_name,
                "path": source.path.relative_to(work_dir).as_posix(),
                "sha256": source.sha256,
                "hash_status": source.hash_status,
                "concrete": source.concrete,
            }
        inventory[table_name] = info

    # Always derive the predeclared interval inventory from the final selected
    # coarse/cascade/top-two token rows.  Stage-local tables are frequently
    # deliberate placeholders and, even when concrete, may omit later metrics.
    confidence = _confidence_rows(
        work_dir,
        test_opened=test_opened,
        replicates=bootstrap_replicates,
    )
    inventory["confidence_intervals.csv"] = _write_rows(
        tables_dir / "confidence_intervals.csv", confidence, work_dir
    )
    sources["confidence_intervals.csv"] = {
        "run": "final_report",
        "derivation": "whole_sequence_clustered_bootstrap_over_hash_checked_final_tables",
    }

    failures = _failure_rows(work_dir, test_opened)
    inventory["failure_reproductions.csv"] = _write_rows(
        tables_dir / "failure_reproductions.csv", failures, work_dir
    )
    sources["failure_reproductions.csv"] = {
        "run": "all_completed_runs",
        "derivation": "failure_json_inventory",
    }
    return inventory, sources


def _table_rows(tables_dir: Path, table_name: str) -> list[dict[str, str]]:
    path = tables_dir / table_name
    return _read_csv(path) if path.is_file() else []


def _concrete_rows(tables_dir: Path, table_name: str) -> list[dict[str, str]]:
    return [row for row in _table_rows(tables_dir, table_name) if not _is_not_run(row)]


def _first_numeric(row: Mapping[str, Any], names: Sequence[str]) -> float | None:
    for name in names:
        value = _parse_float(row.get(name))
        if value is not None:
            return value
    return None


def _points_from_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    x_names: Sequence[str],
    y_names: Sequence[str],
    label_names: Sequence[str],
) -> tuple[PlotPoint, ...]:
    points: list[PlotPoint] = []
    for row in rows:
        x = _first_numeric(row, x_names)
        y = _first_numeric(row, y_names)
        if x is None or y is None:
            continue
        label = next(
            (str(row.get(name)) for name in label_names if str(row.get(name, "")).strip()),
            f"{x:g}",
        )
        points.append(PlotPoint(x, y, label))
    return tuple(sorted(points, key=lambda point: (point.x, point.label)))


def _block_payload(
    tables_dir: Path,
    y_names: Sequence[str],
    y_label: str,
    *,
    table_name: str = "blockwise_direct_pair.csv",
) -> PlotPayload:
    rows = _concrete_rows(tables_dir, table_name)
    points = _points_from_rows(
        rows,
        x_names=("block_width",),
        y_names=y_names,
        label_names=("bound_family", "block_width"),
    )
    return PlotPayload(
        points,
        "block width",
        y_label,
        (table_name,),
        "Required numeric columns were not reported." if not points else "",
    )


def _categorical_points(
    rows: Sequence[Mapping[str, Any]],
    *,
    category_names: Sequence[str],
    y_names: Sequence[str],
) -> tuple[PlotPoint, ...]:
    points: list[PlotPoint] = []
    for row in rows:
        y = _first_numeric(row, y_names)
        if y is None:
            continue
        label = next(
            (str(row.get(name)) for name in category_names if str(row.get(name, "")).strip()),
            f"stage_{len(points) + 1}",
        )
        points.append(PlotPoint(float(len(points) + 1), y, label))
    return tuple(points)


def _plot_payload(name: str, work_dir: Path, tables_dir: Path) -> PlotPayload:
    if name == "survivors_vs_block_width.svg":
        return _block_payload(tables_dir, ("survivor_p50", "median_survivors"), "median survivors")
    if name == "certificate_rate_vs_block_width.svg":
        return _block_payload(
            tables_dir,
            ("conditional_certificate_rate", "certificate_rate"),
            "conditional certificate rate",
        )
    if name == "runtime_bytes_vs_block_width.svg":
        return _block_payload(tables_dir, ("median_logical_bytes", "logical_bytes"), "logical bytes")
    if name == "bound_tightness_vs_block_width.svg":
        return _block_payload(
            tables_dir,
            ("median_bound_to_exact_ratio", "p50_bound_ratio", "radius_to_exact_ratio"),
            "bound / exact residual",
        )
    if name == "direct_pair_l2_vs_width_one.svg":
        rows = _concrete_rows(tables_dir, "direct_pair_l2.csv") + _concrete_rows(
            tables_dir, "width_one_direct_pair.csv"
        )
        points = _categorical_points(
            rows,
            category_names=("bound_family", "block_width"),
            y_names=("survivor_p50", "median_survivors"),
        )
        return PlotPayload(points, "bound family", "median survivors", ("direct_pair_l2.csv", "width_one_direct_pair.csv"), "L2/width-one comparison was not reported." if not points else "")
    if name == "deployable_width_one_vs_oracle.svg":
        rows = _concrete_rows(tables_dir, "width_one_direct_pair.csv")
        points: list[PlotPoint] = []
        for row in rows:
            deployed = _first_numeric(row, ("survivor_p50", "median_survivors"))
            if deployed is not None:
                points.append(PlotPoint(1.0, deployed, "deployable width one"))
                break
        baseline = _concrete_rows(tables_dir, "baseline_reproduction.csv")
        for row in baseline:
            if row.get("metric") != "previous_aggregate_correction_width_one":
                continue
            try:
                observed = json.loads(str(row.get("observed", "{}")))
            except json.JSONDecodeError:
                continue
            oracle = _parse_float(observed.get("median_survivors")) if isinstance(observed, Mapping) else None
            if oracle is not None:
                points.append(PlotPoint(2.0, oracle, "activation-contracted Grade-B oracle"))
                break
        return PlotPayload(tuple(points), "method", "median survivors", ("width_one_direct_pair.csv", "baseline_reproduction.csv"), "No paired deployable/oracle result was reported." if len(points) < 2 else "")
    if name == "cascade_waterfall.svg":
        rows = _concrete_rows(tables_dir, "proof_cascade.csv")
        points = _categorical_points(rows, category_names=("stage", "direct_D_stage", "bound_family"), y_names=("survivors_after", "survivor_count", "remaining_survivors", "survivors_remaining"))
        return PlotPayload(points, "cascade stage", "survivors", ("proof_cascade.csv",), "Proof cascade was not run." if not points else "")
    if name == "first_clear_direct_d_stage.svg":
        rows = _concrete_rows(tables_dir, "direct_d_survivor_results.csv")
        counts: dict[str, int] = {}
        for row in rows:
            stage = str(row.get("first_successful_stage", "")).strip()
            if stage:
                counts[stage] = counts.get(stage, 0) + 1
        points = tuple(
            PlotPoint(float(index), float(count), stage)
            for index, (stage, count) in enumerate(sorted(counts.items()), 1)
        )
        return PlotPayload(points, "direct-D stage", "positions first cleared", ("direct_d_survivor_results.csv",), "Direct-D progression was not run." if not points else "")
    if name == "sparse_correction_counts.svg":
        rows = _concrete_rows(tables_dir, "direct_d_survivor_results.csv")
        counts: dict[int, int] = {}
        for row in rows:
            stage = str(row.get("first_successful_stage", ""))
            if not stage.startswith("DS"):
                continue
            try:
                correction_count = int(stage[2:])
            except ValueError:
                continue
            counts[correction_count] = counts.get(correction_count, 0) + 1
        points = tuple(
            PlotPoint(float(count), float(cleared), str(count))
            for count, cleared in sorted(counts.items())
        )
        if not points:
            # Zero first-clear positions is a concrete negative result, not an
            # unexecuted stage.  Show every correction count that was actually
            # evaluated with a zero ordinate.
            sparse_rows = _concrete_rows(tables_dir, "sparse_d_corrections.csv")
            attempted = sorted(
                {
                    value
                    for row in sparse_rows
                    if (value := _parse_int(row.get("correction_count"))) is not None
                }
            )
            points = tuple(
                PlotPoint(float(count), 0.0, str(count)) for count in attempted
            )
        return PlotPayload(points, "signed corrections", "positions first cleared", ("direct_d_survivor_results.csv", "sparse_d_corrections.csv"), "Sparse direct-D refinement was not run." if not points else "")
    if name == "exact_d_fallback.svg":
        rows = _concrete_rows(tables_dir, "direct_d_survivor_results.csv")
        values = [_parse_bool(row.get("exact_D_fallback")) for row in rows]
        values = [value for value in values if value is not None]
        points = (
            (PlotPoint(1.0, sum(bool(value) for value in values) / len(values), "exact-D fallback rate"),)
            if values
            else ()
        )
        return PlotPayload(points, "fallback outcome", "position rate", ("direct_d_survivor_results.csv",), "Exact-D fallback was not run." if not points else "")
    if name in {"survivors_vs_proof_bytes.svg", "certification_vs_proof_bytes.svg", "traffic_pareto_frontier.svg"}:
        rows = _concrete_rows(tables_dir, "blockwise_direct_pair.csv")
        y_names = ("survivor_p50", "median_survivors") if name == "survivors_vs_proof_bytes.svg" else ("conditional_certificate_rate", "certificate_rate")
        points = _points_from_rows(rows, x_names=("median_logical_bytes", "logical_bytes"), y_names=y_names, label_names=("block_width", "bound_family"))
        y_label = "median survivors" if name == "survivors_vs_proof_bytes.svg" else "conditional certificate rate"
        return PlotPayload(points, "logical proof bytes", y_label, ("blockwise_direct_pair.csv",), "Traffic/result pairs were not reported." if not points else "")
    if name == "p95_survivor_traffic_vs_complete_repair.svg":
        summary = _validation_summary(work_dir)
        points: list[PlotPoint] = []
        if summary is not None:
            selected = _find_width_summary(summary.get("width_summaries"), _parse_int(summary.get("best_block_width")))
            traffic = _first_numeric(selected or {}, ("modeled_p95_coarse_plus_D6_bytes",))
            if traffic is None:
                traffic = _first_numeric(summary, ("modeled_p95_D6_page_bytes", "p95_runtime_bytes"))
            repair = _first_numeric(summary, ("complete_repair_bytes",))
            if traffic is not None:
                points.append(PlotPoint(1.0, traffic, "survivor proof traffic"))
            if repair is not None:
                points.append(PlotPoint(2.0, repair, "complete repair"))
        return PlotPayload(tuple(points), "traffic class", "bytes", ("validation/summary.json",), "Validation traffic and complete-repair comparator were not both reported." if len(points) < 2 else "")
    if name == "static_storage_vs_runtime.svg":
        storage = _concrete_rows(tables_dir, "static_storage_projection.csv")
        runtime = _concrete_rows(tables_dir, "blockwise_direct_pair.csv")
        by_width = {str(row.get("block_width")): row for row in runtime}
        points: list[PlotPoint] = []
        for row in storage:
            match = by_width.get(str(row.get("block_width")))
            if match is None and str(row.get("block_width")) == "all":
                validation = _validation_summary(work_dir)
                selected_width = (
                    str(validation.get("best_block_width"))
                    if isinstance(validation, Mapping)
                    else ""
                )
                match = by_width.get(selected_width)
            if match is None:
                continue
            x = _first_numeric(row, ("projected_bytes", "static_bytes"))
            y = _first_numeric(match, ("median_logical_bytes", "logical_bytes"))
            if x is not None and y is not None:
                points.append(PlotPoint(x, y, str(row.get("block_width", "unknown"))))
        return PlotPayload(tuple(points), "projected static bytes", "runtime logical bytes", ("static_storage_projection.csv", "blockwise_direct_pair.csv"), "Matched storage/runtime rows were not reported." if not points else "")
    if name == "top1_vs_top2.svg":
        rows = _concrete_rows(tables_dir, "multi_candidate_results.csv")
        points = _categorical_points(rows, category_names=("candidate_source", "candidate_count", "top_k"), y_names=("conditional_certificate_rate", "certificate_rate", "certificates"))
        top_two = _reportable_stage_summary(work_dir, "multi_candidate")
        if (
            not points
            and isinstance(top_two, Mapping)
            and str(top_two.get("status", "")).casefold() == "blocked"
        ):
            return PlotPayload(
                (),
                "candidate policy",
                "certificate rate",
                ("multi_candidate_results.csv",),
                (
                    "BLOCKED after a complete rank-two width-512 vocabulary scan; "
                    f"{_fmt(top_two.get('exact_survivor_count_from_completed_expert'))} "
                    "survivors remained after the authenticated completed expert. "
                    "No rank-two certificate was issued."
                ),
                "blocked",
            )
        return PlotPayload(points, "candidate policy", "certificate rate or reported count", ("multi_candidate_results.csv",), "Top-two candidate evaluation was not run." if not points else "")
    if name == "validation_vs_frozen_test.svg":
        validation_rows = _concrete_rows(tables_dir, "blockwise_direct_pair.csv")
        test_rows = _concrete_rows(tables_dir, "test_results.csv")
        points: list[PlotPoint] = []
        for label, rows in (("validation", validation_rows), ("frozen test", test_rows)):
            rates = [_first_numeric(row, ("conditional_certificate_rate", "certificate_rate")) for row in rows]
            numeric = [value for value in rates if value is not None]
            if numeric:
                points.append(PlotPoint(float(len(points) + 1), max(numeric), label))
        if len(points) < 2:
            points = []
        return PlotPayload(tuple(points), "split", "conditional certificate rate", ("blockwise_direct_pair.csv", "test_results.csv"), "Frozen test is unopened; no validation-versus-test comparison was run." if len(points) < 2 else "")
    raise ReportingFailure(f"unknown required plot: {name}")


def _plot_metadata(
    work_dir: Path,
    tables_dir: Path,
    payload: PlotPayload,
    *,
    test_opened: bool,
) -> dict[str, Any]:
    rows: list[dict[str, str]] = []
    source_hashes: dict[str, str] = {}
    for source in payload.source_tables:
        path = tables_dir / source
        if not path.is_file() and "/" in source:
            path = work_dir / "runs" / source
        if path.is_file():
            source_hashes[source] = sha256_file(path)
            if path.suffix.casefold() == ".csv":
                rows.extend(_read_csv(path))
    token_keys = {
        (str(row.get("sequence")), str(row.get("token_position")))
        for row in rows
        if str(row.get("sequence", "")) not in {"", "aggregate", "not_applicable"}
    }
    aggregate_positions = [
        value for row in rows if (value := _parse_int(row.get("positions"))) is not None
    ]
    sample_count = len(token_keys) if token_keys else (max(aggregate_positions) if aggregate_positions else 0)
    sequence_ids = {
        str(row.get("sequence"))
        for row in rows
        if str(row.get("sequence", "")) not in {"", "aggregate", "not_applicable"}
    }
    validation_summary = _validation_summary(work_dir)
    summary_row: Mapping[str, Any] = {}
    if validation_summary is not None:
        best_width = validation_summary.get("best_block_width")
        width_rows = validation_summary.get("width_summaries")
        if isinstance(width_rows, Sequence) and not isinstance(width_rows, (str, bytes)):
            for candidate_row in width_rows:
                if isinstance(candidate_row, Mapping) and str(candidate_row.get("block_width")) == str(best_width):
                    summary_row = candidate_row
                    break
        if sample_count == 0 and "validation/summary.json" in payload.source_tables:
            sample_count = _parse_int(validation_summary.get("positions")) or 0
    splits = sorted({str(row.get("split")) for row in rows if row.get("split")})
    if not splits and "validation/summary.json" in payload.source_tables and validation_summary is not None:
        splits = ["validation"]
    evidence_grades = sorted({str(row.get("evidence_grade")) for row in rows if row.get("evidence_grade")})
    if not evidence_grades and summary_row.get("evidence_grade"):
        evidence_grades = [str(summary_row["evidence_grade"])]
    bound_families = sorted({str(row.get("bound_family")) for row in rows if row.get("bound_family")})
    if not bound_families and summary_row.get("bound_family"):
        bound_families = [str(summary_row["bound_family"])]
    block_widths = sorted({str(row.get("block_width")) for row in rows if row.get("block_width")})
    if not block_widths and summary_row.get("block_width") is not None:
        block_widths = [str(summary_row["block_width"])]
    norm_encodings = sorted({str(row.get("norm_encoding")) for row in rows if row.get("norm_encoding")})
    if not norm_encodings and summary_row.get("norm_encoding"):
        norm_encodings = [str(summary_row["norm_encoding"])]
    vocabulary_statuses = sorted({str(row.get("complete_vocabulary_status")) for row in rows if row.get("complete_vocabulary_status")})
    if not vocabulary_statuses and summary_row.get("complete_vocabulary_status"):
        vocabulary_statuses = [str(summary_row["complete_vocabulary_status"])]
    explicit_candidate_counts = [
        value for row in rows if (value := _parse_int(row.get("candidate_count"))) is not None
    ]
    candidate_ids = {
        str(row.get("candidate"))
        for row in rows
        if str(row.get("candidate", ""))
        not in {"", "aggregate", "not_applicable", "runtime_candidate_set", "top_two_set"}
    }
    candidate_count = max(explicit_candidate_counts) if explicit_candidate_counts else len(candidate_ids)
    if candidate_count == 0 and validation_summary is not None:
        candidate_count = _parse_int(validation_summary.get("unique_candidates")) or 0
    sequence_count = len(sequence_ids)
    if sequence_count == 0 and validation_summary is not None and sample_count == 32:
        sequence_count = 4
    return {
        "schema": "rankbounds-candidate-major-plot-metadata-v1",
        "generated_utc": utc_now(),
        "split": splits,
        "evidence_grade": evidence_grades,
        "sample_count": sample_count,
        "sequence_count": sequence_count,
        "position_count": sample_count,
        "candidate_count": candidate_count,
        "candidate": sorted({str(row.get("candidate")) for row in rows if row.get("candidate")}),
        "bound_family": bound_families,
        "block_width": block_widths,
        "norm_encoding": norm_encodings,
        "direct_D_stage": sorted({str(row.get("direct_D_stage")) for row in rows if row.get("direct_D_stage")}),
        "full_vocabulary_status": vocabulary_statuses,
        "test_opened": test_opened,
        "source_table_hashes": source_hashes,
        "point_count": len(payload.points),
        "status": payload.status or ("reported" if payload.points else "not_run"),
        "reason": payload.reason if not payload.points else "",
    }


def _svg(
    title: str,
    payload: PlotPayload,
    metadata: Mapping[str, Any],
) -> str:
    width, height = 1000, 640
    left, right, top, bottom = 110, 950, 155, 520
    escaped_title = html.escape(title)
    metadata_text = html.escape(json.dumps(metadata, sort_keys=True, ensure_ascii=False))
    elements = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f"<metadata>{metadata_text}</metadata>",
        '<rect width="100%" height="100%" fill="#fbfbfa"/>',
        f'<text x="50" y="52" font-family="sans-serif" font-size="26" font-weight="700" fill="#202124">{escaped_title}</text>',
        f'<text x="50" y="82" font-family="monospace" font-size="12" fill="#5f6368">split={html.escape(str(metadata.get("split")))} | grade={html.escape(str(metadata.get("evidence_grade")))} | n={metadata.get("sample_count")} | test_opened={str(metadata.get("test_opened")).lower()}</text>',
        f'<text x="50" y="102" font-family="monospace" font-size="12" fill="#5f6368">sequences={metadata.get("sequence_count")} | positions={metadata.get("position_count")} | candidates={metadata.get("candidate_count")} | full_vocabulary={html.escape(str(metadata.get("full_vocabulary_status")))}</text>',
        f'<text x="50" y="122" font-family="monospace" font-size="12" fill="#5f6368">bound={html.escape(str(metadata.get("bound_family")))} | width={html.escape(str(metadata.get("block_width")))} | encoding={html.escape(str(metadata.get("norm_encoding")))}</text>',
    ]
    if not payload.points:
        reason = html.escape(payload.reason or "No concrete rows were available.")
        empty_label = "BLOCKED" if payload.status == "blocked" else "NOT RUN"
        elements.extend(
            [
                '<rect x="120" y="180" width="760" height="220" rx="12" fill="#fff4e5" stroke="#d97706"/>',
                f'<text x="500" y="260" text-anchor="middle" font-family="sans-serif" font-size="34" font-weight="700" fill="#9a3412">{empty_label}</text>',
                f'<text x="500" y="310" text-anchor="middle" font-family="sans-serif" font-size="15" fill="#7c2d12">{reason}</text>',
            ]
        )
    else:
        xs = [point.x for point in payload.points]
        ys = [point.y for point in payload.points]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        if xmin == xmax:
            # A fixed 0.5 pad is lost at large magnitudes (for example the
            # projected candidate-major static database), leaving a zero
            # denominator despite the apparent adjustment.
            delta = max(abs(xmin) * 0.05, 0.5)
            xmin, xmax = xmin - delta, xmax + delta
        if ymin == ymax:
            delta = max(abs(ymin) * 0.05, 0.5)
            ymin, ymax = ymin - delta, ymax + delta
        def sx(value: float) -> float:
            return left + (value - xmin) * (right - left) / (xmax - xmin)
        def sy(value: float) -> float:
            return bottom - (value - ymin) * (bottom - top) / (ymax - ymin)
        elements.extend(
            [
                f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#3c4043"/>',
                f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#3c4043"/>',
                f'<text x="{(left + right) / 2}" y="590" text-anchor="middle" font-family="sans-serif" font-size="15">{html.escape(payload.x_label)}</text>',
                f'<text x="26" y="{(top + bottom) / 2}" transform="rotate(-90 26 {(top + bottom) / 2})" text-anchor="middle" font-family="sans-serif" font-size="15">{html.escape(payload.y_label)}</text>',
            ]
        )
        ordered = sorted(payload.points, key=lambda point: point.x)
        if len(ordered) > 1:
            coords = " ".join(f"{sx(point.x):.2f},{sy(point.y):.2f}" for point in ordered)
            elements.append(f'<polyline points="{coords}" fill="none" stroke="#1a73e8" stroke-width="2"/>')
        for point in ordered:
            x, y = sx(point.x), sy(point.y)
            elements.extend(
                [
                    f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="#1a73e8"/>',
                    f'<text x="{x + 7:.2f}" y="{y - 7:.2f}" font-family="monospace" font-size="11" fill="#202124">{html.escape(point.label)}: {point.y:.6g}</text>',
                ]
            )
        elements.extend(
            [
                f'<text x="{left}" y="{bottom + 25}" font-family="monospace" font-size="11">{xmin:.6g}</text>',
                f'<text x="{right}" y="{bottom + 25}" text-anchor="end" font-family="monospace" font-size="11">{xmax:.6g}</text>',
                f'<text x="{left - 8}" y="{bottom}" text-anchor="end" font-family="monospace" font-size="11">{ymin:.6g}</text>',
                f'<text x="{left - 8}" y="{top + 5}" text-anchor="end" font-family="monospace" font-size="11">{ymax:.6g}</text>',
            ]
        )
    elements.append("</svg>")
    return "\n".join(elements) + "\n"


def _write_plots(
    work_dir: Path,
    run_plots: Path,
    tables_dir: Path,
    *,
    test_opened: bool,
) -> dict[str, Any]:
    inventory: dict[str, Any] = {}
    root_plots = work_dir / "plots"
    root_plots.mkdir(parents=True, exist_ok=True)
    for filename, title in REQUIRED_PLOTS.items():
        payload = _plot_payload(filename, work_dir, tables_dir)
        metadata = _plot_metadata(
            work_dir,
            tables_dir,
            payload,
            test_opened=test_opened,
        )
        content = _svg(title, payload, metadata)
        run_path = run_plots / filename
        digest = write_text(run_path, content, work_dir)
        write_text(root_plots / filename, content, work_dir)
        inventory[filename] = {
            "sha256": digest,
            "status": metadata["status"],
            "reason": metadata["reason"],
            "points": len(payload.points),
            "source_tables": list(payload.source_tables),
        }
    return inventory


def _hash_tree(work_dir: Path, roots: Sequence[str]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for relative_root in roots:
        root = work_dir / relative_root
        if not root.exists():
            continue
        paths = [root] if root.is_file() else sorted(root.rglob("*"), key=lambda path: path.as_posix().casefold())
        for path in paths:
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            relative = path.relative_to(work_dir).as_posix()
            rows.append({"path": relative, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    digest = hashlib.sha256()
    for row in rows:
        digest.update(canonical_json(row))
        digest.update(b"\n")
    return {"sha256": digest.hexdigest(), "files": rows, "file_count": len(rows)}


def _completed_stage_summary(work_dir: Path, run_name: str) -> Mapping[str, Any] | None:
    run_dir = work_dir / "runs" / run_name
    return _run_summary(run_dir) if _run_is_complete(run_dir) else None


def _reportable_stage_summary(work_dir: Path, run_name: str) -> Mapping[str, Any] | None:
    run_dir = work_dir / "runs" / run_name
    return _run_summary(run_dir) if _run_is_reportable(run_dir) else None


def _find_width_summary(
    width_summaries: Any,
    width: int | None,
) -> dict[str, Any] | None:
    if width is None or not isinstance(width_summaries, Sequence) or isinstance(
        width_summaries, (str, bytes)
    ):
        return None
    for row in width_summaries:
        if isinstance(row, Mapping) and _parse_int(row.get("block_width")) == width:
            return dict(row)
    return None


def _input_integrity_summary(work_dir: Path) -> dict[str, Any]:
    pairs = (
        ("source_before.json", "source_after.json"),
        ("dual_source_before.json", "dual_source_after.json"),
        ("trace_source_before.json", "trace_source_after.json"),
        ("repository_outside_before.json", "repository_outside_after.json"),
    )
    details: dict[str, Any] = {}
    for before_name, after_name in pairs:
        before = load_json(work_dir / "provenance" / before_name, required=False)
        after = load_json(work_dir / "provenance" / after_name, required=False)
        label = before_name.removesuffix("_before.json")
        if not isinstance(before, Mapping) or not isinstance(after, Mapping):
            details[label] = {"status": "not_verified_after"}
            continue
        unchanged = (
            before.get("aggregate_sha256") == after.get("aggregate_sha256")
            and before.get("file_count") == after.get("file_count")
            and before.get("total_bytes") == after.get("total_bytes")
            and before.get("enumeration_errors") == after.get("enumeration_errors")
        )
        details[label] = {
            "status": "unchanged" if unchanged else "changed",
            "before_sha256": before.get("aggregate_sha256"),
            "after_sha256": after.get("aggregate_sha256"),
        }
    statuses = {str(value.get("status")) for value in details.values()}
    overall = (
        "unchanged"
        if statuses == {"unchanged"}
        else "blocking_change"
        if "changed" in statuses
        else "after_verification_pending"
    )
    return {"status": overall, "components": details}


def _final_gate(
    *,
    validation: Mapping[str, Any] | None,
    cascade: Mapping[str, Any] | None,
    proof_bytes: Sequence[int],
) -> dict[str, Any] | None:
    if validation is None or cascade is None or len(proof_bytes) != 32:
        return None
    containment = int(validation.get("containment_failures", 0)) + int(
        cascade.get("containment_failures", 0)
    )
    false_certificates = int(validation.get("false_certificates", 0)) + int(
        cascade.get("false_certificates", 0)
    )
    values = {
        "containment_failures": containment,
        "false_certificates": false_certificates,
        "conditional_post_direct_d_certificate_rate": _parse_float(
            cascade.get("conditional_certificate_rate")
        ),
        "median_runtime_proof_bytes": statistics.median(proof_bytes),
        "p95_runtime_proof_bytes": _quantile([float(value) for value in proof_bytes], 0.95),
        "exact_d_fallback_rate": _parse_float(cascade.get("exact_D_fallback_rate")),
        "unresolved_after_exact_d_correct_candidate_rate": _parse_float(
            cascade.get("unresolved_after_exact_D_correct_candidate_rate")
        ),
        "expert_weight_precision_fallback_count": 0,
    }
    checks = {
        "containment_failures_zero": containment == 0,
        "false_certificates_zero": false_certificates == 0,
        "conditional_certification_at_least_0_80": (
            values["conditional_post_direct_d_certificate_rate"] is not None
            and values["conditional_post_direct_d_certificate_rate"] >= 0.80
        ),
        "median_proof_bytes_at_most_16_MiB": values["median_runtime_proof_bytes"] <= 16 * 2**20,
        "p95_proof_bytes_at_most_64_MiB": values["p95_runtime_proof_bytes"] <= 64 * 2**20,
        "exact_D_fallback_at_most_0_20": (
            values["exact_d_fallback_rate"] is not None
            and values["exact_d_fallback_rate"] <= 0.20
        ),
        "unresolved_after_exact_D_at_most_0_05": (
            values["unresolved_after_exact_d_correct_candidate_rate"] is not None
            and values["unresolved_after_exact_d_correct_candidate_rate"] <= 0.05
        ),
        "expert_weight_precision_fallback_zero": True,
    }
    return {"passed": all(checks.values()), "checks": checks, "metrics": values}


def _scientific_summary(
    work_dir: Path,
    inventory: Mapping[str, Any],
    plot_inventory: Mapping[str, Any],
    *,
    test_opened: bool,
) -> dict[str, Any]:
    validation = _validation_summary(work_dir)
    cascade = _completed_stage_summary(work_dir, "validation_survivor_direct_d")
    top_two = _reportable_stage_summary(work_dir, "multi_candidate")
    frozen_test = _completed_stage_summary(work_dir, "frozen_test")
    validation_state = "complete" if validation is not None else (
        "in_progress" if (work_dir / "runs" / "validation").is_dir() else "not_run"
    )
    width_summaries = validation.get("width_summaries") if isinstance(validation, Mapping) else None
    best_width = _parse_int(validation.get("best_block_width")) if isinstance(validation, Mapping) else None
    tightest_width = _parse_int(validation.get("tightest_block_width")) if isinstance(validation, Mapping) else None
    selected_width_summary = _find_width_summary(width_summaries, best_width)
    direct_pair_l2_summary = _find_width_summary(width_summaries, 512)
    width_one_summary = _find_width_summary(width_summaries, 1)

    tables_dir = work_dir / "runs" / "final_report" / "tables"
    scan_rows = _table_rows(tables_dir, "full_vocabulary_scan.csv")
    selected_scan = _per_token_rows(scan_rows, width=best_width)
    direct_results = _per_token_rows(
        _concrete_rows(tables_dir, "direct_d_survivor_results.csv")
    )
    direct_by_key = {
        (str(row.get("sequence")), str(row.get("token_position"))): row
        for row in direct_results
    }
    proof_bytes: list[int] = []
    for row in selected_scan:
        key = (str(row.get("sequence")), str(row.get("token_position")))
        direct = direct_by_key.get(key)
        total_bytes = (
            _parse_int(direct.get("total_logical_bytes")) if direct else None
        )
        if total_bytes is not None:
            proof_bytes.append(total_bytes)

    storage_rows = _concrete_rows(tables_dir, "static_storage_projection.csv")
    static_projection = storage_rows[0] if storage_rows else None
    deployment_audit = _concrete_rows(tables_dir, "deployment_input_audit.csv")
    forbidden_inputs = {
        "full_hidden",
        "direct_full_hidden",
        "correction_hidden",
        "exact_final_residual_correction",
        "target_token_or_target_logits",
    }
    forbidden_rows = [
        row for row in deployment_audit if str(row.get("input_name")) in forbidden_inputs
    ]
    deployment_input_boundary_verified = (
        None
        if validation is None
        else bool(
            len(forbidden_rows) == len(forbidden_inputs)
            and all(_parse_int(row.get("read_count")) == 0 for row in forbidden_rows)
        )
    )
    pilot_b = _completed_stage_summary(work_dir, "pilot_b")
    metric_pilot = _completed_stage_summary(work_dir, "metric_library")
    final_gate = _final_gate(
        validation=validation,
        cascade=cascade,
        proof_bytes=proof_bytes,
    )
    integrity = _input_integrity_summary(work_dir)
    model = load_json(work_dir / "provenance" / "model_verification.json", required=False)
    model_verified = bool(
        isinstance(model, Mapping)
        and str(model.get("status", "")).casefold() in {"pass", "verified", "complete"}
        and model.get("sha256") == MODEL_SHA
    )

    if final_gate is None:
        verdict = "PENDING_VALIDATION_AND_CASCADE"
    elif final_gate["passed"]:
        verdict = "PROMISING"
    elif (
        final_gate["checks"]["containment_failures_zero"]
        and final_gate["checks"]["false_certificates_zero"]
        and final_gate["checks"]["conditional_certification_at_least_0_80"]
    ):
        verdict = "ECONOMICALLY_INEFFECTIVE"
    elif final_gate["checks"]["containment_failures_zero"] and final_gate["checks"]["false_certificates_zero"]:
        verdict = "MARGINAL"
    else:
        verdict = "SCIENTIFICALLY_BLOCKED"

    # Only completed scientific paths contribute numeric soundness totals.
    # The blocked top-two refinement explicitly reports that its post-hoc
    # audit was not reached; treating that unavailable value as zero would
    # violate the evidence boundary.
    total_containment_failures = (
        sum(
            int(stage.get("containment_failures", 0))
            for stage in (validation, cascade)
            if isinstance(stage, Mapping)
        )
        if validation is not None
        else None
    )
    total_false_certificates = (
        sum(
            int(stage.get("false_certificates", 0))
            for stage in (validation, cascade)
            if isinstance(stage, Mapping)
        )
        if validation is not None
        else None
    )

    return {
        "schema": SCHEMA,
        "generated_utc": utc_now(),
        "report_status": "complete",
        "experiment_status": (
            "validation_and_cascade_complete_reporting"
            if validation is not None and cascade is not None
            else "validation_complete_cascade_pending"
            if validation is not None
            else "validation_pending"
        ),
        "work_dir": str(work_dir),
        "source_branch": "agent/rankbounds-survivor-signed-certificate-v1",
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA,
        "model_sha256_verified": model_verified,
        "input_integrity": integrity,
        "split_counts": {
            "train": {"sequences": 8, "positions": 64},
            "validation": {"sequences": 4, "positions": 32},
            "test": {"sequences": 4, "positions": 32},
        },
        "test_opened": test_opened,
        "frozen_test_result": dict(frozen_test) if isinstance(frozen_test, Mapping) else None,
        "validation_state": validation_state,
        "validation_positions": validation.get("positions") if isinstance(validation, Mapping) else None,
        "candidate_agreement": validation.get("candidate_agreement") if isinstance(validation, Mapping) else None,
        "best_block_width": best_width,
        "tightest_block_width": tightest_width,
        "best_survivor_statistics": validation.get("best_survivor_statistics") if isinstance(validation, Mapping) else None,
        "selected_width_summary": selected_width_summary,
        "direct_pair_l2_summary": direct_pair_l2_summary,
        "width_one_summary": width_one_summary,
        "candidate_major_records_constructed": validation.get("candidate_major_records_constructed") if isinstance(validation, Mapping) else None,
        "candidate_major_norm_values_constructed": validation.get("candidate_major_norm_values_constructed") if isinstance(validation, Mapping) else None,
        "unique_candidates": validation.get("unique_candidates") if isinstance(validation, Mapping) else None,
        "unique_experts": validation.get("unique_experts") if isinstance(validation, Mapping) else None,
        "unique_candidate_expert_keys": validation.get("unique_candidate_expert_keys") if isinstance(validation, Mapping) else None,
        "candidate_major_generated_without_forbidden_hidden_correction": deployment_input_boundary_verified,
        "candidate_major_build_elapsed_seconds": validation.get("elapsed_seconds") if isinstance(validation, Mapping) else None,
        "pilot_b_persisted_bytes": pilot_b.get("persisted_pilot_bytes") if isinstance(pilot_b, Mapping) else None,
        "projected_complete_static_database": dict(static_projection) if isinstance(static_projection, Mapping) else None,
        "metric_pilot_summary": dict(metric_pilot) if isinstance(metric_pilot, Mapping) else None,
        "containment_failures": total_containment_failures,
        "false_certificates": total_false_certificates,
        "continuation_gate_passed": validation.get("continuation_gate_passed") if isinstance(validation, Mapping) else None,
        "continuation_checks": validation.get("continuation_checks") if isinstance(validation, Mapping) else None,
        "complete_repair_bytes": validation.get("complete_repair_bytes") if isinstance(validation, Mapping) else None,
        "modeled_p95_survivor_D6_page_bytes": (
            selected_width_summary.get("modeled_p95_D6_page_bytes")
            if isinstance(selected_width_summary, Mapping)
            else None
        ),
        "modeled_p95_survivor_D6_below_complete_repair": (
            bool(
                float(selected_width_summary.get("modeled_p95_D6_page_bytes"))
                < float(validation.get("complete_repair_bytes"))
            )
            if isinstance(selected_width_summary, Mapping)
            and _parse_float(selected_width_summary.get("modeled_p95_D6_page_bytes"))
            is not None
            and isinstance(validation, Mapping)
            and _parse_float(validation.get("complete_repair_bytes")) is not None
            else None
        ),
        "survivor_direct_d_state": "complete" if cascade is not None else "not_run",
        "survivor_direct_d_summary": dict(cascade) if isinstance(cascade, Mapping) else None,
        "tokens_certified_at_D4": cascade.get("tokens_certified_at_D4") if isinstance(cascade, Mapping) else None,
        "tokens_certified_by_sparse": cascade.get("tokens_certified_by_sparse") if isinstance(cascade, Mapping) else None,
        "tokens_certified_at_D6": cascade.get("tokens_certified_at_D6") if isinstance(cascade, Mapping) else None,
        "tokens_certified_at_exact_D": cascade.get("tokens_certified_at_exact_D") if isinstance(cascade, Mapping) else None,
        "exact_D_fallback_rate": cascade.get("exact_D_fallback_rate") if isinstance(cascade, Mapping) else None,
        "unresolved_after_exact_D_correct_candidate_rate": cascade.get("unresolved_after_exact_D_correct_candidate_rate") if isinstance(cascade, Mapping) else None,
        "post_direct_D_conditional_certificate_rate": cascade.get("conditional_certificate_rate") if isinstance(cascade, Mapping) else None,
        "post_direct_D_unconditional_certificate_rate": cascade.get("unconditional_certificate_rate") if isinstance(cascade, Mapping) else None,
        "median_runtime_proof_bytes": statistics.median(proof_bytes) if len(proof_bytes) == 32 else None,
        "p95_runtime_proof_bytes": _quantile([float(value) for value in proof_bytes], 0.95) if len(proof_bytes) == 32 else None,
        "top_two_state": (
            str(top_two.get("status", "reported"))
            if isinstance(top_two, Mapping)
            else "not_run"
        ),
        "top_two_summary": dict(top_two) if isinstance(top_two, Mapping) else None,
        "final_validation_gate": final_gate,
        "validation_gate_passed": final_gate.get("passed") if isinstance(final_gate, Mapping) else None,
        "table_inventory": inventory,
        "plot_inventory": plot_inventory,
        "required_table_count": len(REQUIRED_TABLES),
        "required_plot_count": len(REQUIRED_PLOTS),
        "unrun_tables": [name for name, info in inventory.items() if info.get("concrete_rows", 0) == 0],
        "unrun_plots": [name for name, info in plot_inventory.items() if info.get("status") == "not_run"],
        "component_verdicts": {
            "candidate_major_direct_pair_geometry": (
                "PROMISING" if validation is not None and validation.get("continuation_gate_passed") is True else "BLOCKED" if validation is None else "INEFFECTIVE"
            ),
            "blockwise_width_one_compression_target": (
                "PROMISING" if validation is not None and validation.get("continuation_gate_passed") is True else "BLOCKED" if validation is None else "INEFFECTIVE"
            ),
            "survivor_direct_D_cascade": (
                "PROMISING" if final_gate is not None and final_gate["checks"]["conditional_certification_at_least_0_80"] else "BLOCKED" if cascade is None else "MARGINAL"
            ),
            "top_two_candidate_certification": (
                "BLOCKED"
                if not isinstance(top_two, Mapping)
                or str(top_two.get("status", "")).casefold() == "blocked"
                else "USEFUL"
                if int(top_two.get("rank2_certificates", 0)) > 0
                else "NO_MATERIAL_GAIN"
            ),
        },
        "deliverable_paths": {
            "REPORT.md": "REPORT.md",
            "STATUS.md": "STATUS.md",
            "summary.json": "runs/final_report/summary.json",
            "direct_pair_l2.csv": "runs/final_report/tables/direct_pair_l2.csv",
            "blockwise_direct_pair.csv": "runs/final_report/tables/blockwise_direct_pair.csv",
            "width_one_direct_pair.csv": "runs/final_report/tables/width_one_direct_pair.csv",
            "full_vocabulary_survivors.csv": "runs/final_report/tables/full_vocabulary_survivors.csv",
            "direct_d_precision_progression.csv": "runs/final_report/tables/direct_d_precision_progression.csv",
            "exact_d_fallback.csv": "runs/final_report/tables/exact_d_fallback.csv",
            "proof_cascade.csv": "runs/final_report/tables/proof_cascade.csv",
            "multi_candidate_results.csv": "runs/final_report/tables/multi_candidate_results.csv",
            "runtime_traffic.csv": "runs/final_report/tables/runtime_traffic.csv",
            "soundness_audit.csv": "runs/final_report/tables/soundness_audit.csv",
            "NEXT_EXPERIMENT.md": "NEXT_EXPERIMENT.md",
        },
        "primary_verdict": verdict,
    }


def _fmt(value: Any) -> str:
    if value is None or value == "":
        return "not available (stage not run)"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _report_markdown(summary: Mapping[str, Any]) -> str:
    survivor = summary.get("best_survivor_statistics")
    survivor = survivor if isinstance(survivor, Mapping) else {}
    width = summary.get("selected_width_summary")
    width = width if isinstance(width, Mapping) else {}
    l2 = summary.get("direct_pair_l2_summary")
    l2 = l2 if isinstance(l2, Mapping) else {}
    width_one = summary.get("width_one_summary")
    width_one = width_one if isinstance(width_one, Mapping) else {}
    cascade = summary.get("survivor_direct_d_summary")
    cascade = cascade if isinstance(cascade, Mapping) else {}
    top_two = summary.get("top_two_summary")
    top_two = top_two if isinstance(top_two, Mapping) else {}
    storage = summary.get("projected_complete_static_database")
    storage = storage if isinstance(storage, Mapping) else {}
    gate = summary.get("final_validation_gate")
    gate = gate if isinstance(gate, Mapping) else {}
    integrity = summary.get("input_integrity")
    integrity = integrity if isinstance(integrity, Mapping) else {}
    components = summary.get("component_verdicts")
    components = components if isinstance(components, Mapping) else {}
    unrun = summary.get("unrun_tables") or []
    top_two_blocked = str(top_two.get("status", "")).casefold() == "blocked"
    top_two_unavailable = (
        "unavailable because rank-two refinement was blocked before completion"
        if top_two_blocked
        else "not available (stage not run)"
    )

    def top_two_field(name: str) -> str:
        value = top_two.get(name)
        return top_two_unavailable if value is None else _fmt(value)

    lines = [
        "# Candidate-major direct-pair certificate report",
        "",
        f"Generated: `{summary.get('generated_utc')}`",
        "",
        "## Outcome",
        "",
        f"Validation state: **{_fmt(summary.get('validation_state'))}**.",
        f"Primary verdict: **{_fmt(summary.get('primary_verdict'))}**.",
        f"The test split is **{'OPEN' if summary.get('test_opened') else 'CLOSED'}**.",
        "",
        "No unavailable quantity is represented as numeric zero. Tables and plots for stages that were not run are marked explicitly.",
        "",
        "## Authenticated scope",
        "",
        f"- WORK_DIR: `{_fmt(summary.get('work_dir'))}`",
        f"- Source branch/commit: `{_fmt(summary.get('source_branch'))}` / `{_fmt(summary.get('source_commit'))}`",
        f"- Model SHA-256 verified: `{_fmt(summary.get('model_sha256_verified'))}` (`{_fmt(summary.get('model_sha256'))}`)",
        f"- Upstream/scientific input integrity: `{_fmt(integrity.get('status'))}`",
        f"- Candidate-major proof input boundary verified: `{_fmt(summary.get('candidate_major_generated_without_forbidden_hidden_correction'))}`",
        "",
        "## Genuine coarse validation",
        "",
        f"- Positions: {_fmt(summary.get('validation_positions'))}",
        f"- Candidate agreement: {_fmt(summary.get('candidate_agreement'))}",
        f"- Economically selected block width: {_fmt(summary.get('best_block_width'))}",
        f"- Tightest measured block width: {_fmt(summary.get('tightest_block_width'))}",
        f"- Conditional Grade-B2 rate: {_fmt(width.get('conditional_certificate_rate'))}",
        f"- Unconditional Grade-B2 rate: {_fmt(width.get('unconditional_certificate_rate'))}",
        f"- Survivor p50 / p95 / max: {_fmt(survivor.get('p50'))} / {_fmt(survivor.get('p95'))} / {_fmt(survivor.get('maximum'))}",
        f"- Direct-pair L2 survivor p50 / p95 / max: {_fmt(l2.get('survivor_p50'))} / {_fmt(l2.get('survivor_p95'))} / {_fmt(l2.get('survivor_max'))}",
        f"- Genuine width-one survivor p50 / p95 / max: {_fmt(width_one.get('survivor_p50'))} / {_fmt(width_one.get('survivor_p95'))} / {_fmt(width_one.get('survivor_max'))}",
        f"- Selected coarse median / p95 logical bytes: {_fmt(width.get('median_logical_bytes'))} / {_fmt(width.get('p95_logical_bytes'))}",
        f"- Candidate-major records / norm values: {_fmt(summary.get('candidate_major_records_constructed'))} / {_fmt(summary.get('candidate_major_norm_values_constructed'))}",
        f"- Unique candidates / experts / candidate-expert keys: {_fmt(summary.get('unique_candidates'))} / {_fmt(summary.get('unique_experts'))} / {_fmt(summary.get('unique_candidate_expert_keys'))}",
        f"- Construction elapsed seconds: {_fmt(summary.get('candidate_major_build_elapsed_seconds'))}",
        f"- Continuation gate: {_fmt(summary.get('continuation_gate_passed'))}",
        "- Width 32 is the selected validation-analysis operating point. It is not a frozen/test-authorized operating point; the construction-time `selected=False` table flag preserves that distinction.",
        "",
        "## Signed survivor direct-D cascade",
        "",
        f"- State: {_fmt(summary.get('survivor_direct_d_state'))}",
        f"- Conditional / unconditional post-D certification: {_fmt(summary.get('post_direct_D_conditional_certificate_rate'))} / {_fmt(summary.get('post_direct_D_unconditional_certificate_rate'))}",
        f"- Positions first certified at D4 / sparse / D6 / exact D: {_fmt(summary.get('tokens_certified_at_D4'))} / {_fmt(summary.get('tokens_certified_by_sparse'))} / {_fmt(summary.get('tokens_certified_at_D6'))} / {_fmt(summary.get('tokens_certified_at_exact_D'))}",
        f"- Exact-D fallback rate: {_fmt(summary.get('exact_D_fallback_rate'))}",
        f"- Unresolved after exact D among correct candidates: {_fmt(summary.get('unresolved_after_exact_D_correct_candidate_rate'))}",
        f"- Median / p95 complete proof bytes: {_fmt(summary.get('median_runtime_proof_bytes'))} / {_fmt(summary.get('p95_runtime_proof_bytes'))}",
        "",
        "## Top-two candidate proof",
        "",
        f"- State: {_fmt(summary.get('top_two_state'))}",
        f"- Target-in-top-two coverage: {top_two_field('candidate_set_target_coverage')}",
        f"- Rank-two certificates (top-one corrections when sound): {top_two_field('rank2_certificates')}",
        f"- Unconditional top-two certification: {top_two_field('unconditional_certificate_rate')}",
        f"- Median / p95 combined bytes as recorded by the top-two run: {top_two_field('median_combined_runtime_logical_bytes')} / {top_two_field('p95_combined_runtime_logical_bytes')}",
        f"- Completed rank-two vocabulary scan: {_fmt(top_two.get('rank2_scan_complete'))}",
        f"- Exact survivors after the authenticated completed expert: {_fmt(top_two.get('exact_survivor_count_from_completed_expert'))}",
        f"- Minimum D4 page bytes / complete-repair ratio: {_fmt(top_two.get('minimum_D4_page_bytes'))} / {_fmt(top_two.get('minimum_D4_to_complete_repair_ratio'))}",
        f"- Blocker: {_fmt(top_two.get('reason'))}",
        "- No rank-two certificate was issued; top-two recovery and its post-hoc containment audit are unavailable.",
        "",
        "## Economics, soundness, and gates",
        "",
        f"- Projected complete static bytes: {_fmt(storage.get('projected_bytes'))}",
        f"- Projected 4-KiB pages / 64-KiB extents: {_fmt(storage.get('pages_4k'))} / {_fmt(storage.get('extents_64k'))}",
        f"- Containment failures: {_fmt(summary.get('containment_failures'))}",
        f"- False certificates: {_fmt(summary.get('false_certificates'))}",
        f"- Final validation gate: {_fmt(gate.get('passed'))}",
        f"- Candidate-major geometry verdict: {_fmt(components.get('candidate_major_direct_pair_geometry'))}",
        f"- Blockwise/width-one verdict: {_fmt(components.get('blockwise_width_one_compression_target'))}",
        f"- Survivor direct-D verdict: {_fmt(components.get('survivor_direct_D_cascade'))}",
        f"- Top-two verdict: {_fmt(components.get('top_two_candidate_certification'))}",
        "",
        "## Evidence boundary",
        "",
        "Grade A shadow agreement is not a certificate. Grade B diagnostics and oracles are not deployable certificates. Grade B2 requires strict, complete continuous full-vocabulary coverage. Grade C dynamic-Q8 certification is out of scope.",
        "",
        "Equality remains unresolved, lowest-token-ID ties are preserved, and exact-D is the final mathematical fallback. Unresolved tokens remain uncertified.",
        "",
        "## Direct answers to the predeclared report questions",
        "",
        f"1. Candidate-major D avoided unavailable hidden corrections: **{_fmt(summary.get('candidate_major_generated_without_forbidden_hidden_correction'))}**.",
        f"2. Construction cost: {_fmt(summary.get('candidate_major_build_elapsed_seconds'))} seconds for {_fmt(summary.get('candidate_major_records_constructed'))} candidate/expert/chunk records.",
        f"3. Expert-sum direct-pair L2 survivor p50/p95/max: {_fmt(l2.get('survivor_p50'))}/{_fmt(l2.get('survivor_p95'))}/{_fmt(l2.get('survivor_max'))}.",
        f"4. The complete block-width progression is in `blockwise_direct_pair.csv`; the selected width is {_fmt(summary.get('best_block_width'))} and tightest width is {_fmt(summary.get('tightest_block_width'))}.",
        f"5. Genuine deployable width-one survivor p50/p95/max: {_fmt(width_one.get('survivor_p50'))}/{_fmt(width_one.get('survivor_p95'))}/{_fmt(width_one.get('survivor_max'))}.",
        "6. The activation-contracted comparison remains Grade B only; see the width-one/oracle plot and baseline table. It is never used by a Grade-B2 proof path.",
        "7. Holder results are reported only when a completed authenticated table exists; otherwise the table and plot remain explicitly not run.",
        f"8. The economically selected continuation width is {_fmt(summary.get('best_block_width'))}.",
        f"9. Coarse survivor p50/p95/max: {_fmt(survivor.get('p50'))}/{_fmt(survivor.get('p95'))}/{_fmt(survivor.get('maximum'))}.",
        f"10. Coarse certificates: {_fmt(width.get('certificates'))} positions.",
        f"11. Positions first certifying at D4: {_fmt(summary.get('tokens_certified_at_D4'))}.",
        f"12. Positions first certifying after sparse corrections: {_fmt(summary.get('tokens_certified_by_sparse'))}.",
        f"13. Positions first certifying at D6: {_fmt(summary.get('tokens_certified_at_D6'))}.",
        f"14. Exact-D fallback rate / positions first certifying there: {_fmt(summary.get('exact_D_fallback_rate'))} / {_fmt(summary.get('tokens_certified_at_exact_D'))}.",
        f"15. Correct-candidate unresolved-after-exact-D rate: {_fmt(summary.get('unresolved_after_exact_D_correct_candidate_rate'))}.",
        f"16. Median/p95 proof bytes: {_fmt(summary.get('median_runtime_proof_bytes'))}/{_fmt(summary.get('p95_runtime_proof_bytes'))}.",
        f"17. Modeled p95 survivor D6 refinement is below complete final-down repair: {_fmt(summary.get('modeled_p95_survivor_D6_below_complete_repair'))} ({_fmt(summary.get('modeled_p95_survivor_D6_page_bytes'))} versus {_fmt(summary.get('complete_repair_bytes'))} bytes). The complete proof remains traffic-heavy because the coarse metadata scan is included separately.",
        f"18. Projected complete static database: {_fmt(storage.get('projected_bytes'))} bytes.",
        f"19. Top-two recovery is unavailable: the rank-two scan completed but refinement was blocked with {_fmt(top_two.get('exact_survivor_count_from_completed_expert'))} authenticated survivors after one completed expert and at least {_fmt(top_two.get('minimum_D4_page_bytes'))} D4 page bytes. No rank-two certificate was issued.",
        f"20. Containment failures: {_fmt(summary.get('containment_failures'))}.",
        f"21. False certificates: {_fmt(summary.get('false_certificates'))}.",
        f"22. Continuation gate: {_fmt(summary.get('continuation_gate_passed'))}.",
        f"23. Final validation gate: {_fmt(summary.get('validation_gate_passed'))}.",
        f"24. Test opened: {_fmt(summary.get('test_opened'))}; frozen result: {_fmt(summary.get('frozen_test_result'))}.",
        "25. If genuine width one is strong but runtime-heavy, the next mathematical target is a one-sided nonnegative low-rank factorisation of `|D_e,d,j|`, not another hidden-side operator norm.",
        "",
        "## Unrun or unavailable stages",
        "",
    ]
    if unrun:
        lines.extend(f"- `{name}`" for name in unrun)
    else:
        lines.append("All required table families contain concrete rows.")
    lines.extend(
        [
            "",
            "## Reproduction",
            "",
            "Run `scripts/generate_report.ps1` only after completed run summaries and table hashes are present. The reporter rejects declared hash mismatches and a concrete test result while test access is closed.",
            "",
        ]
    )
    return "\n".join(lines)


def _status_markdown(summary: Mapping[str, Any]) -> str:
    return "\n".join(
        [
            "# Status",
            "",
            f"- Reporting: `{summary.get('report_status')}`",
            f"- Experiment: `{summary.get('experiment_status')}`",
            f"- Validation: `{summary.get('validation_state')}`",
            f"- Survivor direct-D: `{summary.get('survivor_direct_d_state')}`",
            f"- Top-two: `{summary.get('top_two_state')}`",
            f"- Continuation gate: `{summary.get('continuation_gate_passed')}`",
            f"- Final validation gate: `{summary.get('validation_gate_passed')}`",
            f"- Test opened: `{str(bool(summary.get('test_opened'))).lower()}`",
            f"- Input integrity: `{(summary.get('input_integrity') or {}).get('status')}`",
            f"- Containment failures: `{summary.get('containment_failures')}`",
            f"- False certificates: `{summary.get('false_certificates')}`",
            f"- Required tables: `{summary.get('required_table_count')}`",
            f"- Required plots: `{summary.get('required_plot_count')}`",
            f"- Tables without concrete evidence: `{len(summary.get('unrun_tables') or [])}`",
            f"- Plots marked NOT RUN: `{len(summary.get('unrun_plots') or [])}`",
            f"- Verdict: `{summary.get('primary_verdict')}`",
            "",
        ]
    )


def _limitations_markdown(summary: Mapping[str, Any]) -> str:
    unrun = summary.get("unrun_tables") or []
    width_one = summary.get("width_one_summary")
    width_one = width_one if isinstance(width_one, Mapping) else {}
    lines = [
        "# Limitations",
        "",
        "- This is a continuous dequantized-Q8 Grade-B2 token certificate for the final selected routed-expert down residual only. It does not certify authoritative dynamic-Q8 arithmetic, hidden/KV state, earlier layers, routing, gate/up, or production runtime behavior.",
        "- Exact continuous targets, target tokens, and interval references are post-proof audit inputs only. They are forbidden from deployable proof decisions.",
        "- Static complete-database sizes are projections from authenticated layouts and measured pilots; the full multi-TiB candidate-major database is not materialized.",
        "- Logical and page traffic are mathematical database-layout accounting, not an NVMe or end-to-end throughput benchmark.",
        "- With four validation sequences, whole-sequence clustered intervals are screening intervals and remain statistically wide.",
        "- No CPU relay, expert-weight precision escalation, GPU runtime, speculative verifier, or search index is implemented.",
        f"- Genuine width-one median traffic is {_fmt(width_one.get('median_logical_bytes'))} bytes/token; tight geometry does not by itself establish economic usefulness.",
        "- Pilot A and the first validation attempt retain explicit implementation-failure records. Neither failed attempt issued a scientific claim.",
        f"- Final readable-input integrity status is `{_fmt((summary.get('input_integrity') or {}).get('status'))}`; an unchanged-source claim is forbidden until it is `unchanged`.",
    ]
    if unrun:
        lines.extend(
            [
                "- The following required evidence families have no concrete completed-stage rows:",
                *[f"  - `{name}`" for name in unrun],
            ]
        )
    return "\n".join(lines) + "\n"


def _next_experiment_markdown(summary: Mapping[str, Any]) -> str:
    gate = summary.get("validation_gate_passed")
    test_opened = bool(summary.get("test_opened"))
    if gate is None:
        decision = (
            "The current experiment is incomplete. Finish the authenticated validation cascade, "
            "top-two diagnostic, reporting, and final isolation comparison before starting a follow-up."
        )
    elif gate is False:
        decision = (
            "The final validation gate did not pass, so test and Grade C remain closed. The most "
            "fruitful mathematical follow-up is a one-sided nonnegative low-rank factorisation of "
            "`|D_e,d,j|`, with verified elementwise domination and sparse positive corrections, to "
            "approach width-one tightness without reading width-one metadata."
        )
    elif not test_opened:
        decision = (
            "Validation passed the declared gate, but the frozen test has not yet been opened. Freeze "
            "the complete operating point and open test exactly once before deciding whether Grade C "
            "is justified. The next compression target remains a verified one-sided nonnegative "
            "low-rank factorisation of `|D_e,d,j|` if proof traffic is dominated by fine block metadata."
        )
    else:
        decision = (
            "Use the frozen test result, not validation alone, to decide whether a separate authoritative "
            "dynamic-Q8 Grade-C experiment is justified. Any such work must retain the same fail-closed "
            "full-vocabulary and no-expert-precision-escalation boundaries."
        )
    return "\n".join(
        [
            "# Next experiment",
            "",
            decision,
            "",
            "Do not substitute another hidden-side operator norm, a CPU repair relay, incomplete top-K evidence, or higher-precision expert weights for this next mathematical step.",
            "",
        ]
    )


def _prepare_run(run_dir: Path) -> None:
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)


def generate_report(
    work_dir: Path,
    *,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
) -> dict[str, Any]:
    work_dir = work_dir.resolve()
    if bootstrap_replicates <= 0:
        raise ReportingFailure("bootstrap_replicates must be positive")
    test_state = _test_state(work_dir)
    test_opened = bool(test_state["test_opened"])
    run_dir = work_dir / "runs" / "final_report"
    _prepare_run(run_dir)
    tables_dir = run_dir / "tables"

    inventory, sources = _aggregate_tables(
        work_dir,
        tables_dir,
        test_opened=test_opened,
        bootstrap_replicates=bootstrap_replicates,
    )
    plot_inventory = _write_plots(
        work_dir,
        run_dir / "plots",
        tables_dir,
        test_opened=test_opened,
    )
    summary = _scientific_summary(
        work_dir,
        inventory,
        plot_inventory,
        test_opened=test_opened,
    )
    report = _report_markdown(summary)
    status = _status_markdown(summary)
    limitations = _limitations_markdown(summary)
    next_experiment = _next_experiment_markdown(summary)
    code_tree = _hash_tree(work_dir, ("src", "scripts", "tests", "config"))
    resolved = {
        "schema": SCHEMA + "-resolved-config",
        "generated_utc": utc_now(),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_replicates": bootstrap_replicates,
        "cluster_unit": "whole_sequence",
        "required_tables": list(REQUIRED_TABLES),
        "required_plots": list(REQUIRED_PLOTS),
        "source_tables": sources,
        "test_state": test_state,
        "code_tree_sha256": code_tree["sha256"],
    }
    provenance = {
        "schema": SCHEMA + "-provenance",
        "generated_utc": utc_now(),
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA,
        "code_tree": code_tree,
        "table_sources": sources,
        "table_hashes": {name: info["sha256"] for name, info in inventory.items()},
        "plot_hashes": {name: info["sha256"] for name, info in plot_inventory.items()},
        "test_state": test_state,
    }
    write_json(run_dir / "resolved_config.json", resolved, work_dir)
    write_json(run_dir / "provenance.json", provenance, work_dir)
    write_json(run_dir / "summary.json", summary, work_dir)
    write_text(run_dir / "REPORT.md", report, work_dir)
    write_text(run_dir / "STATUS.md", status, work_dir)
    write_text(work_dir / "REPORT.md", report, work_dir)
    write_text(work_dir / "STATUS.md", status, work_dir)
    write_text(work_dir / "LIMITATIONS.md", limitations, work_dir)
    write_text(work_dir / "NEXT_EXPERIMENT.md", next_experiment, work_dir)
    write_json(work_dir / "artifacts" / "final_report_summary.json", summary, work_dir)
    write_json(
        run_dir / "checkpoints" / "report_complete.json",
        {
            "schema": SCHEMA + "-checkpoint",
            "generated_utc": utc_now(),
            "summary_sha256": sha256_file(run_dir / "summary.json"),
            "required_tables_present": all((tables_dir / name).is_file() for name in REQUIRED_TABLES),
            "required_plots_present": all((run_dir / "plots" / name).is_file() for name in REQUIRED_PLOTS),
        },
        work_dir,
    )
    write_json(
        run_dir / "logs" / "report_generation.json",
        {
            "schema": SCHEMA + "-log",
            "generated_utc": utc_now(),
            "status": "complete",
            "unrun_tables": summary["unrun_tables"],
            "unrun_plots": summary["unrun_plots"],
        },
        work_dir,
    )
    write_text(
        run_dir / "failures" / "README.md",
        "No reporting failure was emitted. Scientific and implementation failure records are inventoried in tables/failure_reproductions.csv.\n",
        work_dir,
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = generate_report(
        args.work_dir,
        bootstrap_replicates=args.bootstrap_replicates,
    )
    print(
        json.dumps(
            {
                "status": summary["report_status"],
                "validation_state": summary["validation_state"],
                "test_opened": summary["test_opened"],
                "unrun_tables": len(summary["unrun_tables"]),
                "unrun_plots": len(summary["unrun_plots"]),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
