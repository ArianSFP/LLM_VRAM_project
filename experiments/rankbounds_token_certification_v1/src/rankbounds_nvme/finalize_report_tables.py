"""Evidence-authenticated final study and legacy report tables.

This module is intentionally a *finalizer*, not an evaluator.  It never reads
Qwen weights, never creates sealing observations, and never turns absence into
success.  It performs four narrowly defined jobs:

* translate authoritative ``study_tables.py`` CSVs into the older T03--T22
  schemas in ``tables.py``;
* consolidate the sixteen required soundness checks, retaining the SHA-256 of
  every artifact used to support each status;
* import the explicitly allowed callback/backend calibration artifacts from a
  superseded run without importing any sealing result; and
* convert raw Stage B/C/D capture resource manifests into study and legacy
  resource rows while labelling Windows process-I/O counters correctly.

The CLI writes to a caller-selected output directory.  A normal invocation
therefore stages final products without modifying any source run artifact.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

from .study_tables import (
    COMMON_KEYS,
    STUDY_TABLE_SCHEMAS,
    write_study_rows,
)
from .tables import TABLE_SCHEMAS, write_rows_atomic


class FinalizationError(RuntimeError):
    """Raised when source evidence is incomplete, inconsistent, or invalid."""


FINAL_SOUNDNESS_COLUMNS = (
    "check_id",
    "check_name",
    "evidence_scope",
    "cases",
    "failures",
    "worst_violation",
    "status",
    "evidence_artifacts",
    "evidence_sha256",
    "notes",
)

LEGACY_AVAILABILITY_COLUMNS = (
    "table_id",
    "filename",
    "status",
    "row_count",
    "evidence_sources",
    "reason",
)

CAPTURE_RESOURCE_PROVENANCE_COLUMNS = (
    *COMMON_KEYS,
    "stage",
    "raw_capture_manifests",
    "manifest_sha256s",
    "committed_tokens",
    "records_written",
    "queue_stalls",
    "dropped_records",
    "process_io_counter_semantics",
    "physical_nvme_bytes_measured",
)

SOUNDNESS_CHECKS: tuple[tuple[str, str], ...] = (
    ("S01", "q8_code_level_reconstruction"),
    ("S02", "dequantized_w8_equals_w0_plus_residual"),
    ("S03", "basis_orthonormality"),
    ("S04", "path_orthogonality_where_applicable"),
    ("S05", "cauchy_schwarz_containment"),
    ("S06", "coefficient_quantization_containment"),
    ("S07", "outward_interval_arithmetic"),
    ("S08", "tail_radii_nonincreasing"),
    ("S09", "full_rank_ideal_tail_zero"),
    ("S10", "sealed_value_matches_rounded_reference"),
    ("S11", "exact_residual_row_fallback_matches_reference"),
    ("S12", "mixed_sealed_fallback_no_double_count"),
    ("S13", "routed_aggregate_interval_contains_exact"),
    ("S14", "whole_sequence_split_disjointness"),
    ("S15", "trace_checksum_dtype_shape_semantics"),
    ("S16", "resumed_uninterrupted_identity"),
)

CHECK_NAME_TO_ID = {name: check_id for check_id, name in SOUNDNESS_CHECKS}

_UNIT_T20_ALIASES: Mapping[str, tuple[str, ...]] = {
    "q8_reconstruction": ("S01",),
    "orthogonality": ("S03",),
    "interval_contains_reference": ("S05",),
    "rounding_midpoint_cases": ("S07",),
    "sealed_value_equals_reference": ("S10",),
    "fallback_equals_reference": ("S11",),
    "fallback_mixed_mask": ("S12",),
    "aggregate_interval_contains_reference": ("S13",),
}

_STUDY_AUDIT_ALIASES: Mapping[str, tuple[str, ...]] = {
    "q8_w0_residual_reconstruction": ("S02",),
    "cauchy_schwarz_interval": ("S05",),
    "tail_radius_monotonic": ("S08",),
    "sealed_value_matches_reference": ("S10",),
    "exact_row_fallback_matches_reference": ("S11",),
    "expert_interval_containment": ("S05",),
    "aggregate_interval_containment": ("S13",),
    "expert_sealed_bits": ("S10",),
    "aggregate_sealed_bits": ("S10",),
    "aggregate_exact_fallback_bits": ("S11",),
}

_BACKEND_IMPORT_FILES = (
    "backend_calibration.csv",
    "instrumentation_equivalence.csv",
    "INSTRUMENTATION_EQUIVALENCE.md",
    "backend_reference_comparison.csv",
    "backend_reference_summary.json",
    "hard_cases/backend_reference_hard_cases.csv",
    "provenance.json",
    "SUPERSEDED.md",
)

_EFFICACY_STUDY_TABLES = frozenset(
    {
        "layer_rank_requirements.csv",
        "row_sealing_by_rank.csv",
        "first_seal_waterfall.csv",
        "complete_vector_sealing.csv",
        "gate_up_joint_sealing.csv",
        "down_expert_sealing.csv",
        "down_aggregate_sealing.csv",
        "fallback_distribution.csv",
        "error_budget.csv",
        "traffic_pareto.csv",
        "codec_comparison.csv",
        "basis_comparison.csv",
        "precision_comparison.csv",
        "hard_layers.csv",
        "hard_experts.csv",
        "routing_weight_strata.csv",
        "activation_norm_strata.csv",
        "context_strata.csv",
        "domain_generalisation.csv",
        "expert_balanced_results.csv",
        "oracle_actions.csv",
    }
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FinalizationError(f"cannot read JSON artifact {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise FinalizationError(f"JSON artifact must contain an object: {path}")
    return value


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, allow_nan=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_csv(
    path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, object]]
) -> None:
    materialized = list(rows)
    expected = set(columns)
    for index, row in enumerate(materialized):
        if set(row) != expected:
            raise FinalizationError(
                f"{path.name} row {index} columns differ: "
                f"missing={sorted(expected - set(row))}, "
                f"extra={sorted(set(row) - expected)}"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(
            descriptor, "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(
                stream, fieldnames=columns, lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(materialized)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        shutil.copyfile(source, temporary)
        if _sha256(temporary) != _sha256(source):
            raise FinalizationError(f"copy authentication failed for {source}")
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _read_csv_exact(path: Path, columns: Sequence[str]) -> list[dict[str, str]]:
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if tuple(reader.fieldnames or ()) != tuple(columns):
                raise FinalizationError(
                    f"CSV header mismatch for {path}; "
                    f"expected={tuple(columns)!r}, actual={tuple(reader.fieldnames or ())!r}"
                )
            return list(reader)
    except OSError as exc:
        raise FinalizationError(f"cannot read CSV artifact {path}: {exc}") from exc


def _read_study_tables(
    tables_dir: Path, *, efficacy_allowed: bool
) -> tuple[dict[str, list[dict[str, str]]], dict[str, str]]:
    output: dict[str, list[dict[str, str]]] = {}
    hashes: dict[str, str] = {}
    for filename, columns in STUDY_TABLE_SCHEMAS.items():
        path = tables_dir / filename
        if not path.exists():
            output[filename] = []
            continue
        rows = _read_csv_exact(path, columns)
        if not efficacy_allowed and filename in _EFFICACY_STUDY_TABLES:
            rows = []
        output[filename] = rows
        hashes[filename] = _sha256(path)
    return output, hashes


def _number(value: object, *, default: float = 0.0) -> float:
    if value in (None, ""):
        return default
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _integer(value: object, *, default: int = 0) -> int:
    if value in (None, ""):
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return default


def _evidence_count(value: object, *, field: str) -> int:
    """Parse a nonnegative integral evidence count without silent coercion."""

    if isinstance(value, bool):
        raise FinalizationError(f"{field} must be a nonnegative integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise FinalizationError(
            f"{field} must be a nonnegative integer, got {value!r}"
        ) from exc
    if str(value).strip() not in {str(parsed), f"{parsed}.0"}:
        raise FinalizationError(
            f"{field} must be integral, got {value!r}"
        )
    if parsed < 0:
        raise FinalizationError(f"{field} must be nonnegative")
    return parsed


def _mean(values: Iterable[float]) -> float | str:
    data = list(values)
    return sum(data) / len(data) if data else ""


def _quantile(values: Iterable[float], q: float) -> float | str:
    data = sorted(values)
    if not data:
        return ""
    if len(data) == 1:
        return data[0]
    position = (len(data) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return data[lower]
    weight = position - lower
    return data[lower] * (1.0 - weight) + data[upper] * weight


def _weighted_mean(
    rows: Iterable[Mapping[str, str]], value: str, weight: str
) -> float | str:
    numerator = 0.0
    denominator = 0.0
    for row in rows:
        current_weight = _number(row.get(weight))
        if row.get(value) not in (None, "") and current_weight > 0:
            numerator += _number(row.get(value)) * current_weight
            denominator += current_weight
    return numerator / denominator if denominator else ""


def _group(
    rows: Iterable[dict[str, str]], fields: Sequence[str]
) -> dict[tuple[str, ...], list[dict[str, str]]]:
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(field, "") for field in fields)].append(row)
    return dict(grouped)


def _common(
    context: Mapping[str, str],
    *,
    split: str,
    evidence_grade: str | None = None,
    codec: str = "not_applicable",
    method: str = "not_applicable",
    rank: object = "not_applicable",
    precision: object = "not_applicable",
    target_dtype: str | None = None,
    trace_sha: str | None = None,
) -> dict[str, object]:
    return {
        "run_id": context["run_id"],
        "model_sha256": context["model_sha256"],
        "trace_manifest_sha256": (
            trace_sha if trace_sha is not None else context["trace_sha"]
        ),
        "split": split,
        "evidence_grade": (
            evidence_grade
            if evidence_grade is not None
            else context["evidence_grade"]
        ),
        "codec": codec,
        "basis_method": method,
        "rank": rank,
        "coefficient_precision": precision,
        "target_dtype": (
            target_dtype if target_dtype is not None else context["target_dtype"]
        ),
    }


def _context(run_dir: Path, *, allow_partial: bool) -> tuple[
    dict[str, str], dict[str, Any], dict[str, Any], dict[str, Any], bool
]:
    resolved_path = run_dir / "resolved_config.json"
    provenance_path = run_dir / "provenance.json"
    summary_path = run_dir / "summary.json"
    resolved = _json(resolved_path)
    provenance = _json(provenance_path)
    summary = _json(summary_path)
    hashes = {
        str(value).lower()
        for value in (
            resolved.get("expected_model_sha256"),
            provenance.get("model", {}).get("sha256")
            if isinstance(provenance.get("model"), Mapping)
            else None,
            summary.get("model_sha256"),
        )
        if value
    }
    if len(hashes) != 1:
        raise FinalizationError(
            f"target-run model SHA values are inconsistent: {sorted(hashes)}"
        )
    complete = bool(
        summary.get("complete")
        and summary.get("validation_complete")
        and summary.get("test_finalized_after_validation_selection")
    )
    if not complete and not allow_partial:
        raise FinalizationError(
            "finalization requires complete validation and post-selection test "
            "evidence; use --allow-partial only for explicitly non-efficacy staging"
        )
    traces = provenance.get("traces")
    trace_sha = ""
    if isinstance(traces, Mapping):
        trace_sha = str(traces.get("compact_manifest_sha256", ""))
    context = {
        "run_id": str(resolved.get("run_id") or summary.get("run_id") or run_dir.name),
        "model_sha256": next(iter(hashes)),
        "trace_sha": trace_sha,
        "calibration_trace_sha": (
            str(traces.get("calibration_manifest_sha256", ""))
            if isinstance(traces, Mapping)
            else ""
        ),
        "evidence_grade": str(
            summary.get("evidence_grade")
            or resolved.get("evidence_grade")
            or "unclassified"
        ),
        "target_dtype": str(resolved.get("target_dtype") or "float32"),
    }
    return context, resolved, provenance, summary, complete


def _expand_capture_input(specification: Path) -> list[Path]:
    value = _json(specification)
    if value.get("schema") == "rankbounds-raw-capture-set-v1":
        manifests: list[Path] = []
        sequences = value.get("sequences")
        if not isinstance(sequences, list):
            raise FinalizationError(
                f"capture set has no sequence list: {specification}"
            )
        for entry in sequences:
            if not isinstance(entry, Mapping):
                raise FinalizationError(f"invalid capture-set entry in {specification}")
            candidate = Path(str(entry.get("manifest_path", "")))
            if not candidate.is_absolute():
                candidate = specification.parent / candidate
            expected = str(entry.get("manifest_sha256", "")).lower()
            if not candidate.is_file() or not expected:
                raise FinalizationError(
                    f"capture-set manifest is missing: {candidate}"
                )
            actual = _sha256(candidate)
            if actual != expected:
                raise FinalizationError(
                    f"capture-set manifest hash mismatch for {candidate}"
                )
            manifests.append(candidate.resolve())
        return manifests
    return [specification.resolve()]


def capture_resource_rows(
    specifications: Sequence[tuple[str, Path]],
    *,
    context: Mapping[str, str],
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    """Build study resource rows from authenticated raw capture manifests."""

    resource_rows: list[dict[str, object]] = []
    provenance_rows: list[dict[str, object]] = []
    legacy_rows: list[dict[str, object]] = []
    for stage, specification in specifications:
        manifests = _expand_capture_input(specification)
        payloads = [_json(path) for path in manifests]
        if not payloads:
            continue
        for path, payload in zip(manifests, payloads, strict=True):
            if payload.get("run_status") != "complete":
                raise FinalizationError(f"capture manifest is not complete: {path}")
            observed_sha = str(payload.get("observed_model_sha256", "")).lower()
            expected_sha = str(payload.get("expected_model_sha256", "")).lower()
            if context["model_sha256"] not in {observed_sha, expected_sha}:
                raise FinalizationError(
                    f"capture manifest model SHA mismatch: {path}"
                )
            semantics = str(payload.get("process_io_counter_semantics", ""))
            if (
                "GetProcessIoCounters" not in semantics
                or "not asserted to equal physical NVMe" not in semantics
            ):
                raise FinalizationError(
                    f"capture manifest lacks the process-I/O caveat: {path}"
                )
            queue = payload.get("queue")
            if not isinstance(queue, Mapping):
                raise FinalizationError(f"capture queue evidence missing: {path}")
            if _integer(queue.get("dropped_record_count")) != 0:
                raise FinalizationError(f"capture dropped records: {path}")

        committed = sum(_integer(item.get("committed_token_count")) for item in payloads)
        records = sum(_integer(item.get("records_written")) for item in payloads)
        if committed <= 0 or records <= 0:
            raise FinalizationError(
                f"capture resource stage {stage!r} has no committed evidence"
            )
        elapsed = sum(_number(item.get("elapsed_committed_seconds")) for item in payloads)
        page_faults = sum(
            _integer(
                item.get("resource_deltas", {}).get("process_page_faults")
                if isinstance(item.get("resource_deltas"), Mapping)
                else None
            )
            for item in payloads
        )
        process_reads = sum(
            _integer(
                item.get("resource_deltas", {}).get("process_io_read_bytes")
                if isinstance(item.get("resource_deltas"), Mapping)
                else None
            )
            for item in payloads
        )
        process_writes = sum(
            _integer(
                item.get("resource_deltas", {}).get("process_io_write_bytes")
                if isinstance(item.get("resource_deltas"), Mapping)
                else None
            )
            for item in payloads
        )
        trace_bytes = sum(
            sum(
                _integer(entry.get("bytes"))
                for entry in item.get("raw_files", [])
                if isinstance(entry, Mapping)
            )
            for item in payloads
        )
        peak_working = max(
            (_integer(item.get("process_peak_working_set_bytes")) for item in payloads),
            default=0,
        )
        peak_commit = max(
            (_integer(item.get("process_private_commit_bytes_end")) for item in payloads),
            default=0,
        )
        minimum_available = min(
            (
                _integer(item.get("minimum_observed_system_available_physical_bytes"))
                for item in payloads
                if _integer(
                    item.get("minimum_observed_system_available_physical_bytes")
                )
                > 0
            ),
            default=0,
        )
        queue_stalls = sum(
            _integer(item.get("queue", {}).get("stall_count"))
            for item in payloads
            if isinstance(item.get("queue"), Mapping)
        )
        dropped = sum(
            _integer(item.get("queue", {}).get("dropped_record_count"))
            for item in payloads
            if isinstance(item.get("queue"), Mapping)
        )
        raw_dtype = "float32"
        common = _common(
            context,
            split="capture",
            rank="not_applicable",
            precision="not_applicable",
            target_dtype=raw_dtype,
        )
        label = (
            "low_memory_nvme_experiment_timing;"
            "storage_counters=windows_process_io_not_physical_nvme"
        )
        resource_rows.append(
            {
                **common,
                "stage": stage,
                "sequence_id": "ALL_STAGE",
                "token_position": -1,
                "layer": -1,
                "projection": "all_callback_tensors",
                "expert": -1,
                "working_set_peak_bytes": peak_working,
                "committed_virtual_bytes": peak_commit,
                "system_available_bytes": minimum_available,
                "page_faults": page_faults,
                # Deliberately retained as process-I/O counters.  They are not
                # copied into nvme_io.observed_read_bytes.
                "storage_read_bytes": process_reads,
                "storage_write_bytes": process_writes,
                "trace_bytes": trace_bytes,
                "elapsed_seconds": elapsed,
                "seconds_per_committed_token": (
                    elapsed / committed if committed else ""
                ),
                "timing_label": label,
            }
        )
        manifest_hashes = [_sha256(path) for path in manifests]
        provenance_rows.append(
            {
                **common,
                "stage": stage,
                "raw_capture_manifests": json.dumps(
                    [str(path) for path in manifests],
                    separators=(",", ":"),
                ),
                "manifest_sha256s": json.dumps(
                    manifest_hashes, separators=(",", ":")
                ),
                "committed_tokens": committed,
                "records_written": records,
                "queue_stalls": queue_stalls,
                "dropped_records": dropped,
                "process_io_counter_semantics": (
                    "Windows GetProcessIoCounters; includes process file I/O; "
                    "not a physical NVMe measurement"
                ),
                "physical_nvme_bytes_measured": False,
            }
        )
        legacy_rows.append(
            {
                "stage": stage,
                "projection": "all_callback_tensors",
                "cumulative_rank": "not_applicable",
                "coefficient_precision": "not_applicable",
                "macs": "",
                "scalar_ops": "",
                "bytes_read_vram": "",
                "bytes_read_host": process_reads,
                "kernel_or_call_count": records,
                "cpu_ms_measured": elapsed * 1000.0,
                "gpu_ms_measured": "",
                "h2d_ms_measured": "",
                "sync_ms_measured": "",
                "samples": committed,
                "timing_status": label,
            }
        )
    return resource_rows, provenance_rows, legacy_rows


def import_backend_artifacts(
    source_run: Path,
    destination: Path,
    *,
    context: Mapping[str, str],
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    dict[str, object],
]:
    """Authenticate and copy only the allowed cross-run backend artifacts."""

    summary_path = source_run / "backend_reference_summary.json"
    source_provenance_path = source_run / "provenance.json"
    raw_callback_path = source_run / "instrumentation_equivalence.csv"
    summary = _json(summary_path)
    source_provenance = _json(source_provenance_path)
    if summary.get("status") != "complete":
        raise FinalizationError("backend reference summary is not complete")
    if summary.get("fixture_status") != "authoritative_qwen":
        raise FinalizationError("backend reference is not authoritative Qwen evidence")
    model = summary.get("model")
    if not isinstance(model, Mapping) or str(model.get("sha256", "")).lower() != context[
        "model_sha256"
    ]:
        raise FinalizationError("backend reference model SHA does not match target run")
    trace_manifests = summary.get("trace_manifests")
    if not isinstance(trace_manifests, list) or not trace_manifests:
        raise FinalizationError("backend reference trace provenance is missing")
    calibration_hashes = {
        str(item.get("sha256", "")).lower()
        for item in trace_manifests
        if isinstance(item, Mapping)
    }
    if (
        context["calibration_trace_sha"]
        and context["calibration_trace_sha"] not in calibration_hashes
    ):
        raise FinalizationError(
            "backend reference calibration trace SHA does not match target run"
        )
    source_model = source_provenance.get("model")
    if (
        not isinstance(source_model, Mapping)
        or str(source_model.get("sha256", "")).lower() != context["model_sha256"]
    ):
        raise FinalizationError("source-run provenance model SHA mismatch")

    imported: list[dict[str, object]] = []
    artifact_dir = destination / "cross_run_backend"
    for relative in _BACKEND_IMPORT_FILES:
        source = source_run / Path(relative)
        if not source.is_file():
            raise FinalizationError(f"required backend artifact is missing: {source}")
        target = artifact_dir / relative.replace("/", "__").replace("\\", "__")
        source_sha = _sha256(source)
        _atomic_copy(source, target)
        imported.append(
            {
                "role": "callback_backend_calibration_only",
                "source_run": str(source_run.resolve()),
                "source_relative_path": relative.replace("\\", "/"),
                "source_sha256": source_sha,
                "bytes": source.stat().st_size,
                "copied_path": str(target.resolve()),
                "copied_sha256": _sha256(target),
                "sealing_rows_imported": False,
            }
        )

    callback_columns = (
        "status",
        "model_sha256",
        "llama_cpp_commit",
        "sequence_id",
        "committed_tokens",
        "committed_token_ids_match",
        "final_output_checksum_match",
        "dtype",
        "values",
        "exact_match_fraction",
        "max_abs_difference",
        "max_relative_difference",
        "ulp_p50",
        "ulp_p90",
        "ulp_p99",
        "maximum_ulp",
        "queue_stalls",
        "dropped_records",
        "observed_backend_difference",
        "conservative_empirical_envelope",
        "proven_analytical_envelope",
        "used_for_timing",
    )
    callback_source = _read_csv_exact(raw_callback_path, callback_columns)
    instrumentation_rows: list[dict[str, object]] = []
    for row in callback_source:
        if row["model_sha256"].lower() != context["model_sha256"]:
            raise FinalizationError(
                "callback equivalence row model SHA does not match target run"
            )
        if (
            row["status"].lower() != "pass"
            or row["committed_token_ids_match"].lower() != "true"
            or row["final_output_checksum_match"].lower() != "true"
            or _evidence_count(
                row["dropped_records"], field="callback dropped_records"
            )
            != 0
        ):
            raise FinalizationError(
                "callback equivalence artifact does not establish exact, "
                "zero-drop instrumentation equivalence"
            )
        common = _common(
            context,
            split="calibration",
            evidence_grade="empirical_capture_backend",
            trace_sha=context["calibration_trace_sha"],
        )
        instrumentation_rows.append(
            {
                **common,
                "sequence_id": row["sequence_id"],
                "committed_token_ids_match": row["committed_token_ids_match"],
                "final_checksum_match": row["final_output_checksum_match"],
                "exact_match_fraction": row["exact_match_fraction"],
                "max_abs_difference": row["max_abs_difference"],
                "max_relative_difference": row["max_relative_difference"],
                "ulp_p50": row["ulp_p50"],
                "ulp_p90": row["ulp_p90"],
                "ulp_p99": row["ulp_p99"],
                "max_ulp": row["maximum_ulp"],
                "queue_stalls": row["queue_stalls"],
                "dropped_records": row["dropped_records"],
                "status": row["status"],
            }
        )

    calibration_rows: list[dict[str, object]] = []
    projection_summaries = summary.get("projection_summaries")
    if not isinstance(projection_summaries, list):
        raise FinalizationError("backend projection summaries are missing")
    for item in projection_summaries:
        if not isinstance(item, Mapping):
            continue
        if item.get("comparison") != "float64_reference_vs_captured_backend":
            continue
        common = _common(
            context,
            split="calibration",
            evidence_grade="empirical_capture_backend",
            trace_sha=context["calibration_trace_sha"],
        )
        calibration_rows.append(
            {
                **common,
                "sequence_id": "ALL_CALIBRATION_SEQUENCES",
                "token_position": -1,
                "layer": -1,
                "projection": item.get("projection", ""),
                "backend_enabled": True,
                "reference_kind": item.get("comparison", ""),
                "exact_match_fraction": item.get("exact_match_fraction", ""),
                "max_abs_difference": item.get("max_abs_difference", ""),
                "max_relative_difference": item.get("max_relative_difference", ""),
                "ulp_p50": item.get("ulp_p50") or "",
                "ulp_p90": item.get("ulp_p90") or "",
                "ulp_p99": item.get("ulp_p99") or "",
                "max_ulp": item.get("max_ulp", ""),
                "observed_backend_difference": item.get(
                    "max_abs_difference", ""
                ),
                "conservative_empirical_envelope": item.get(
                    "max_abs_difference", ""
                ),
                "proven_analytical_envelope": (
                    "not_established_by_empirical_comparison"
                ),
            }
        )

    import_manifest = {
        "schema": "rankbounds-cross-run-backend-import-v1",
        "source_run": str(source_run.resolve()),
        "target_run_id": context["run_id"],
        "model_sha256": context["model_sha256"],
        "calibration_trace_sha256": context["calibration_trace_sha"],
        "allowed_roles": ["callback_backend_calibration_only"],
        "sealing_rows_imported": False,
        "artifacts": imported,
    }
    return calibration_rows, instrumentation_rows, import_manifest


def _soundness_source(
    evidence: dict[str, list[dict[str, object]]],
    check_id: str,
    *,
    scope: str,
    cases: object,
    failures: object,
    worst: object,
    status: object,
    artifact: Path,
    notes: str,
    artifact_sha256: str | None = None,
) -> None:
    normalized_status = str(status).strip().lower()
    failure_count = _evidence_count(failures, field=f"{check_id} failures")
    case_count = _evidence_count(cases, field=f"{check_id} cases")
    if normalized_status == "pass" and failure_count != 0:
        normalized_status = "fail"
    if normalized_status == "pass" and case_count == 0:
        normalized_status = "not_evaluated"
    if normalized_status not in {"pass", "fail", "not_applicable"}:
        normalized_status = "not_evaluated"
    evidence[check_id].append(
        {
            "scope": scope,
            "cases": case_count,
            "failures": failure_count,
            "worst": worst if worst not in (None, "") else "",
            "status": normalized_status,
            "artifact": str(artifact.resolve()),
            "sha256": (
                artifact_sha256
                if artifact_sha256 is not None
                else _sha256(artifact)
            ),
            "notes": notes,
        }
    )


def _load_explicit_soundness(
    path: Path,
    *,
    context: Mapping[str, str],
    evidence: dict[str, list[dict[str, object]]],
) -> None:
    payload = _json(path)
    artifact_sha256 = _sha256(path)
    if payload.get("schema") != "rankbounds-soundness-evidence-v1":
        raise FinalizationError(f"unsupported soundness evidence schema: {path}")
    model_sha = str(payload.get("model_sha256", "")).lower()
    if model_sha and model_sha != context["model_sha256"]:
        raise FinalizationError(f"soundness evidence model SHA mismatch: {path}")
    checks = payload.get("checks")
    if not isinstance(checks, list):
        raise FinalizationError(f"soundness evidence has no checks: {path}")
    for item in checks:
        if not isinstance(item, Mapping):
            raise FinalizationError(f"invalid soundness evidence row: {path}")
        supplied = str(item.get("check_id") or "")
        if supplied in CHECK_NAME_TO_ID:
            supplied = CHECK_NAME_TO_ID[supplied]
        if supplied not in dict(SOUNDNESS_CHECKS):
            raise FinalizationError(
                f"unknown soundness check {supplied!r} in {path}"
            )
        _soundness_source(
            evidence,
            supplied,
            scope=str(item.get("evidence_scope") or payload.get("evidence_scope") or ""),
            cases=item.get("cases", 0),
            failures=item.get("failures", 0),
            worst=item.get("worst_violation", ""),
            status=item.get("status", "not_evaluated"),
            artifact=path,
            notes=str(item.get("notes", "")),
            artifact_sha256=artifact_sha256,
        )


def consolidate_soundness(
    *,
    run_dir: Path,
    context: Mapping[str, str],
    resolved: Mapping[str, Any],
    provenance: Mapping[str, Any],
    summary: Mapping[str, Any],
    study_audits: Sequence[Path],
    unit_t20: Path | None,
    explicit_evidence: Sequence[Path],
    full_rank_check: Path | None,
) -> list[dict[str, object]]:
    """Return exactly sixteen artifact-backed soundness rows."""

    evidence: dict[str, list[dict[str, object]]] = defaultdict(list)

    for path in study_audits:
        artifact_sha256 = _sha256(path)
        rows = _read_csv_exact(path, STUDY_TABLE_SCHEMAS["soundness_audit.csv"])
        for row in rows:
            aliases = _STUDY_AUDIT_ALIASES.get(row["check_name"], ())
            for check_id in aliases:
                _soundness_source(
                    evidence,
                    check_id,
                    scope=row["evidence_grade"],
                    cases=row["checks"],
                    failures=row["failures"],
                    worst="",
                    status=row["status"],
                    artifact=path,
                    notes=(
                        f"{row['projection']} split={row['split']} "
                        f"rank={row['rank']} precision={row['coefficient_precision']}"
                    ),
                    artifact_sha256=artifact_sha256,
                )

    if unit_t20 is not None:
        unit_t20_sha256 = _sha256(unit_t20)
        rows = _read_csv_exact(unit_t20, TABLE_SCHEMAS["T20"].columns)
        for row in rows:
            for check_id in _UNIT_T20_ALIASES.get(row["check"], ()):
                _soundness_source(
                    evidence,
                    check_id,
                    scope=row["projection"],
                    cases=row["cases"],
                    failures=row["failures"],
                    worst=row["worst_violation"],
                    status=row["status"],
                    artifact=unit_t20,
                    notes=row["notes"],
                    artifact_sha256=unit_t20_sha256,
                )

    for path in explicit_evidence:
        _load_explicit_soundness(path, context=context, evidence=evidence)

    if full_rank_check is not None:
        item = _json(full_rank_check)
        full_rank_sha256 = _sha256(full_rank_check)
        if item.get("schema") != "rankbounds-genuine-full-rank-down-check-v1":
            raise FinalizationError("unexpected full-rank check schema")
        if str(item.get("model_sha256", "")).lower() != context["model_sha256"]:
            raise FinalizationError("full-rank check model SHA mismatch")
        cases = _integer(item.get("rows"))
        mappings = (
            ("S02", "reconstruction_failures", cases, ""),
            (
                "S03",
                None,
                1,
                item.get("basis_actual_gram_max_abs_defect", ""),
            ),
            ("S05", "interval_failures", cases, ""),
            (
                "S09",
                None,
                1,
                item.get("exact_materialized_tail_max_abs", ""),
            ),
            ("S10", "sealed_value_failures", cases, ""),
            ("S11", "fallback_failures", cases, ""),
        )
        for check_id, failure_field, check_cases, worst in mappings:
            if check_id == "S09":
                failures = 0 if item.get("full_rank_ideal_tail_zero") else 1
            elif check_id == "S03":
                actual_defect_present = (
                    "basis_actual_gram_max_abs_defect" in item
                )
                tolerance_present = (
                    "basis_orthonormality_tolerance" in item
                )
                actual_defect = _number(
                    item.get("basis_actual_gram_max_abs_defect")
                )
                tolerance = _number(
                    item.get("basis_orthonormality_tolerance")
                )
                failures = (
                    0
                    if (
                        item.get("basis_orthonormality_validated") is True
                        and actual_defect_present
                        and tolerance_present
                        and tolerance > 0.0
                        and actual_defect <= tolerance
                    )
                    else 1
                )
            else:
                failures = _integer(item.get(str(failure_field)))
            _soundness_source(
                evidence,
                check_id,
                scope=str(item.get("evidence_grade", "")),
                cases=check_cases,
                failures=failures,
                worst=worst,
                status="pass" if failures == 0 else "fail",
                artifact=full_rank_check,
                notes=(
                    f"genuine down full-rank subset layer={item.get('layer')} "
                    f"expert={item.get('expert')}"
                ),
                artifact_sha256=full_rank_sha256,
            )

    # Split disjointness is an explicit property of two authenticated target
    # run artifacts.  It is evaluated here rather than assumed.
    split_config = resolved.get("split_config")
    split_sets: list[set[str]] = []
    if isinstance(split_config, Mapping):
        for split in ("train", "validation", "test"):
            values = split_config.get(split)
            if isinstance(values, list):
                split_sets.append({str(value) for value in values})
    disjoint = (
        len(split_sets) == 3
        and all(
            split_sets[left].isdisjoint(split_sets[right])
            for left in range(3)
            for right in range(left + 1, 3)
        )
    )
    provenance_corpus = provenance.get("corpus")
    whole_sequence_declared = bool(
        isinstance(provenance_corpus, Mapping)
        and provenance_corpus.get("whole_sequence_splits")
    )
    resolved_path = run_dir / "resolved_config.json"
    provenance_path = run_dir / "provenance.json"
    if split_sets:
        resolved_sha256 = _sha256(resolved_path)
        provenance_sha256 = _sha256(provenance_path)
        combined_sha = hashlib.sha256(
            (resolved_sha256 + provenance_sha256).encode()
        ).hexdigest()
        # Store the combined digest through a one-record explicit artifact path
        # is unnecessary; both file paths and their individual hashes remain in
        # the final notes.  Use resolved.json as the row's primary artifact.
        _soundness_source(
            evidence,
            "S14",
            scope=context["evidence_grade"],
            cases=sum(len(values) for values in split_sets),
            failures=0 if disjoint and whole_sequence_declared else 1,
            worst="",
            status="pass" if disjoint and whole_sequence_declared else "fail",
            artifact=resolved_path,
            notes=(
                f"pairwise_disjoint={disjoint}; "
                f"whole_sequence_splits={whole_sequence_declared}; "
                f"provenance_sha256={provenance_sha256}; "
                f"combined_sha256={combined_sha}"
            ),
            artifact_sha256=resolved_sha256,
        )

    compact = summary.get("compact_trace")
    calibration = summary.get("calibration_trace")
    trace_valid = bool(
        isinstance(compact, Mapping)
        and compact.get("format") == "rankbounds-qwen-trace-v2"
        and _number(compact.get("finite_fraction")) == 1.0
        and compact.get("layers") == list(range(40))
        and summary.get("all_declared_layers_captured")
        and summary.get("all_selected_experts_per_record_captured")
        and isinstance(calibration, Mapping)
        and calibration.get("format") == "rankbounds-qwen-trace-v2"
        and _number(calibration.get("finite_fraction")) == 1.0
        and calibration.get("layers") == list(range(40))
    )
    summary_path = run_dir / "summary.json"
    if isinstance(compact, Mapping) or isinstance(calibration, Mapping):
        trace_cases = _integer(
            compact.get("records") if isinstance(compact, Mapping) else 0
        ) + _integer(
            calibration.get("records") if isinstance(calibration, Mapping) else 0
        )
        _soundness_source(
            evidence,
            "S15",
            scope=context["evidence_grade"],
            cases=trace_cases,
            failures=0 if trace_valid else 1,
            worst="",
            status="pass" if trace_valid else "fail",
            artifact=summary_path,
            notes=(
                "summary records authenticated TraceDataset validation, finite "
                "dtype/shape/semantic checks, all 40 layers, and all 8 slots"
            ),
        )

    # No tree/path selector was used in a flat-only study.  This is a resolved
    # applicability status, not a mathematical pass.
    row_table = run_dir / "tables" / "row_sealing_by_rank.csv"
    if row_table.exists():
        row_data = _read_csv_exact(
            row_table, STUDY_TABLE_SCHEMAS["row_sealing_by_rank.csv"]
        )
        selectors = {row["selector"] for row in row_data}
        if selectors and selectors <= {"flat_cumulative"}:
            _soundness_source(
                evidence,
                "S04",
                scope=context["evidence_grade"],
                cases=0,
                failures=0,
                worst="",
                status="not_applicable",
                artifact=row_table,
                notes="flat_cumulative was the only selector; no tree path exists",
            )

    rows: list[dict[str, object]] = []
    check_names = dict(SOUNDNESS_CHECKS)
    for check_id, check_name in SOUNDNESS_CHECKS:
        sources = evidence.get(check_id, [])
        if not sources:
            rows.append(
                {
                    "check_id": check_id,
                    "check_name": check_name,
                    "evidence_scope": "",
                    "cases": 0,
                    "failures": 0,
                    "worst_violation": "",
                    "status": "not_evaluated",
                    "evidence_artifacts": "",
                    "evidence_sha256": "",
                    "notes": "No artifact explicitly established this check.",
                }
            )
            continue
        failures = sum(_integer(item["failures"]) for item in sources)
        statuses = {str(item["status"]) for item in sources}
        if failures or "fail" in statuses:
            status = "fail"
        elif statuses == {"not_applicable"}:
            status = "not_applicable"
        elif statuses <= {"pass", "not_applicable"} and "pass" in statuses:
            status = "pass"
        else:
            status = "not_evaluated"
        numeric_worst = [
            _number(item["worst"])
            for item in sources
            if item["worst"] not in ("", None)
        ]
        rows.append(
            {
                "check_id": check_id,
                "check_name": check_names[check_id],
                "evidence_scope": ";".join(
                    sorted({str(item["scope"]) for item in sources if item["scope"]})
                ),
                "cases": sum(_integer(item["cases"]) for item in sources),
                "failures": failures,
                "worst_violation": max(numeric_worst) if numeric_worst else "",
                "status": status,
                "evidence_artifacts": json.dumps(
                    list(
                        dict.fromkeys(
                            str(item["artifact"]) for item in sources
                        )
                    ),
                    separators=(",", ":"),
                ),
                "evidence_sha256": json.dumps(
                    list(
                        dict.fromkeys(
                            str(item["sha256"]) for item in sources
                        )
                    ),
                    separators=(",", ":"),
                ),
                "notes": " | ".join(
                    dict.fromkeys(
                        str(item["notes"])
                        for item in sources
                        if item["notes"]
                    )
                ),
            }
        )
    return rows


def _legacy_t03(study: Mapping[str, list[dict[str, str]]]) -> list[dict[str, object]]:
    rows = []
    for item in study["trace_coverage.csv"]:
        rows.append(
            {
                "split": item["split"],
                "prompt_domain": item["prompt_domain"],
                "sequences": item["sequences"],
                "committed_tokens": item["committed_tokens"],
                "token_layer_records": item["token_layer_records"],
                "expert_occurrences": item["expert_occurrences"],
                "distinct_experts": item["distinct_experts"],
                "expert_coverage_fraction": item["expert_coverage_fraction"],
                "context_min": item["context_min"],
                "context_median": item["context_p50"],
                "context_max": item["context_max"],
                "finite_fraction": item["finite_fraction"],
                "gate_refs_present": "",
                "up_refs_present": "",
                "swiglu_refs_present": "",
                "down_refs_present": "",
                "aggregate_refs_present": "",
            }
        )
    return rows


def _legacy_t04(study: Mapping[str, list[dict[str, str]]]) -> list[dict[str, object]]:
    rows = []
    for item in study["backend_calibration.csv"]:
        rows.append(
            {
                "layer": item["layer"],
                "projection": item["projection"],
                "samples": "",
                "exact_match_fraction": item["exact_match_fraction"],
                "max_ulp": item["max_ulp"],
                "ulp_p50": item["ulp_p50"],
                "ulp_p90": item["ulp_p90"],
                "ulp_p99": item["ulp_p99"],
                "max_abs_error": item["max_abs_difference"],
                "max_rel_error": item["max_relative_difference"],
                "chosen_arithmetic_envelope": item[
                    "conservative_empirical_envelope"
                ],
                "envelope_violations": "",
            }
        )
    return rows


def _legacy_t06(study: Mapping[str, list[dict[str, str]]]) -> list[dict[str, object]]:
    fields = (
        "split",
        "basis_method",
        "selector",
        "codec",
        "projection",
        "rank",
        "coefficient_precision",
    )
    complete = _group(
        study["complete_vector_sealing.csv"],
        (
            "split",
            "basis_method",
            "codec",
            "projection",
            "rank",
            "coefficient_precision",
        ),
    )
    fallback = _group(
        study["fallback_distribution.csv"],
        (
            "split",
            "basis_method",
            "codec",
            "projection",
            "rank",
            "coefficient_precision",
        ),
    )
    rows = []
    for key, values in sorted(_group(study["row_sealing_by_rank.csv"], fields).items()):
        total = sum(_integer(row["rows_evaluated"]) for row in values)
        sealed = sum(_integer(row["rows_sealed"]) for row in values)
        secondary = (
            key[0],
            key[1],
            key[3],
            key[4],
            key[5],
            key[6],
        )
        complete_rows = complete.get(secondary, [])
        fallback_rows = fallback.get(secondary, [])
        rows.append(
            {
                "split": key[0],
                "method": key[1],
                "selector": key[2],
                "codec": key[3],
                "projection_metric": key[4],
                "cumulative_rank": key[5],
                "coefficient_precision": key[6],
                "rows_total": total,
                "rows_sealed": sealed,
                "unresolved_fraction": (total - sealed) / total if total else "",
                "ci95_low": "",
                "ci95_high": "",
                "complete_vector_seal_fraction": _weighted_mean(
                    complete_rows,
                    "complete_vector_seal_fraction",
                    "occurrences",
                ),
                "unresolved_rows_per_occurrence_p50": _mean(
                    _number(row["fallback_rows_p50"]) for row in fallback_rows
                ),
                "unresolved_rows_per_occurrence_p90": _mean(
                    _number(row["fallback_rows_p90"]) for row in fallback_rows
                ),
                "unresolved_rows_per_occurrence_p99": _mean(
                    _number(row["fallback_rows_p99"]) for row in fallback_rows
                ),
            }
        )
    return rows


def _legacy_t07(study: Mapping[str, list[dict[str, str]]]) -> list[dict[str, object]]:
    return [
        {
            "projection_metric": row["projection"],
            "codec": row["codec"],
            "method": row["basis_method"],
            "selector": "flat_cumulative",
            "first_seal_stage": row["first_seal_rank"],
            "rows": row["rows"],
            "fraction_of_rows": row["fraction_of_rows"],
            "cumulative_fraction": row["cumulative_fraction"],
        }
        for row in study["first_seal_waterfall.csv"]
    ]


def _legacy_t08(study: Mapping[str, list[dict[str, str]]]) -> list[dict[str, object]]:
    vectors = study["complete_vector_sealing.csv"]
    keys = ("layer", "rank", "coefficient_precision")
    grouped = _group(vectors, keys)
    joint = _group(study["gate_up_joint_sealing.csv"], keys)
    aggregate = _group(study["down_aggregate_sealing.csv"], keys)
    all_keys = sorted(set(grouped) | set(joint) | set(aggregate))
    rows = []
    for key in all_keys:
        vector_rows = grouped.get(key, [])
        by_projection = _group(vector_rows, ("projection",))
        gate = by_projection.get(("gate",), [])
        up = by_projection.get(("up",), [])
        down = by_projection.get(("down",), [])
        joint_rows = joint.get(key, [])
        aggregate_rows = aggregate.get(key, [])
        occurrences = max(
            [
                sum(_integer(row["occurrences"]) for row in values)
                for values in (gate, up, down, joint_rows, aggregate_rows)
            ]
            or [0]
        )
        rows.append(
            {
                "layer": key[0],
                "cumulative_rank": key[1],
                "coefficient_precision": key[2],
                "gate_vector_seal": _weighted_mean(
                    gate, "complete_vector_seal_fraction", "occurrences"
                ),
                "up_vector_seal": _weighted_mean(
                    up, "complete_vector_seal_fraction", "occurrences"
                ),
                "gate_and_up_seal": _weighted_mean(
                    joint_rows, "both_complete_fraction", "occurrences"
                ),
                "down_expert_vector_seal": _weighted_mean(
                    down, "complete_vector_seal_fraction", "occurrences"
                ),
                "down_aggregate_vector_seal": _weighted_mean(
                    aggregate_rows, "aggregate_complete_fraction", "occurrences"
                ),
                "complete_layer_linear_repair_seal": "",
                "occurrences": occurrences,
            }
        )
    return rows


def _legacy_t09(study: Mapping[str, list[dict[str, str]]]) -> list[dict[str, object]]:
    rows = []
    fields = ("layer", "projection")
    traffic_by_projection_rank = _group(
        study["traffic_pareto.csv"], ("projection", "rank")
    )
    complete_by_layer_projection = _group(
        study["complete_vector_sealing.csv"], ("layer", "projection")
    )
    for key, values in sorted(_group(study["row_sealing_by_rank.csv"], fields).items()):
        rank_values: dict[int, list[dict[str, str]]] = defaultdict(list)
        for value in values:
            rank_values[_integer(value["rank"])].append(value)

        def unresolved(rank: int) -> float | str:
            selected = rank_values.get(rank, [])
            total = sum(_integer(row["rows_evaluated"]) for row in selected)
            unsealed = sum(_integer(row["rows_unresolved"]) for row in selected)
            return unsealed / total if total else ""

        metadata = traffic_by_projection_rank.get((key[1], "16"), [])
        complete = complete_by_layer_projection.get(key, [])
        all_radii = [
            _number(row["radius_ulps_mean"])
            for row in values
            if row["radius_ulps_mean"] != ""
        ]
        rows.append(
            {
                "layer": key[0],
                "projection_metric": key[1],
                "rank4_u": unresolved(4),
                "rank8_u": unresolved(8),
                "rank16_u": unresolved(16),
                "rank32_u": unresolved(32),
                "first_seal_rank_p50": "",
                "first_seal_rank_p90": "",
                "metadata_bytes_per_occurrence": _mean(
                    _number(row["basis_bytes"])
                    + _number(row["coefficient_payload_bytes"])
                    + _number(row["coefficient_scale_bytes"])
                    + _number(row["radius_bytes"])
                    + _number(row["selector_bytes"])
                    + _number(row["mask_bytes"])
                    + _number(row["index_bytes"])
                    + _number(row["header_bytes"])
                    for row in metadata
                ),
                "fallback_bytes_per_occurrence": _mean(
                    _number(row["exact_residual_packed_bytes"]) for row in metadata
                ),
                "total_bytes_per_occurrence": _mean(
                    _number(row["total_repair_bytes"]) for row in metadata
                ),
                "complete_vector_seal_fraction": _weighted_mean(
                    complete, "complete_vector_seal_fraction", "occurrences"
                ),
                "mean_radius_ulps": _mean(all_radii),
                "p90_radius_ulps": _mean(
                    _number(row["radius_ulps_p90"])
                    for row in values
                    if row["radius_ulps_p90"] != ""
                ),
            }
        )
    return rows


def _legacy_t10(study: Mapping[str, list[dict[str, str]]]) -> list[dict[str, object]]:
    sealing = study["row_sealing_by_rank.csv"]
    rank16_totals: dict[tuple[str, str, str], list[int]] = defaultdict(
        lambda: [0, 0]
    )
    for row in sealing:
        if _integer(row["rank"]) != 16:
            continue
        totals = rank16_totals[
            (row["layer"], row["expert"], row["projection"])
        ]
        totals[0] += _integer(row["rows_evaluated"])
        totals[1] += _integer(row["rows_unresolved"])
    rows = []
    for key, values in sorted(
        _group(study["down_expert_sealing.csv"], ("layer", "expert")).items()
    ):
        occurrences = sum(_integer(row["occurrences"]) for row in values)

        def rank16(projection: str) -> float | str:
            total, unresolved = rank16_totals.get(
                (key[0], key[1], projection), (0, 0)
            )
            return unresolved / total if total else ""

        rows.append(
            {
                "layer": key[0],
                "expert": key[1],
                "occurrences": occurrences,
                "routing_share": "",
                "gate_u_rank16": rank16("gate"),
                "up_u_rank16": rank16("up"),
                "down_u_rank16": rank16("down"),
                "first_seal_rank_p50": "",
                "fallback_bytes_per_occurrence": (
                    sum(_number(row["fallback_bytes"]) for row in values)
                    / occurrences
                    if occurrences
                    else ""
                ),
                "hard_case_fraction": "",
            }
        )
    return rows


def _legacy_t11(study: Mapping[str, list[dict[str, str]]]) -> list[dict[str, object]]:
    sealing_index = _group(
        study["row_sealing_by_rank.csv"],
        ("layer", "projection", "rank", "coefficient_precision"),
    )
    rows = []
    for item in study["error_budget.csv"]:
        total = _number(item["total_radius_mean"])
        coeff = _number(item["coefficient_error_mean"])
        tail = _number(item["residual_tail_mean"])
        arithmetic = _number(item["arithmetic_error_mean"])
        matching = sealing_index.get(
            (
                item["layer"],
                item["projection"],
                item["rank"],
                item["coefficient_precision"],
            ),
            [],
        )
        rows.append(
            {
                "projection_metric": item["projection"],
                "layer": item["layer"],
                "cumulative_rank": item["rank"],
                "coefficient_precision": item["coefficient_precision"],
                "rows": item["rows"],
                "coeff_error_radius_mean": coeff,
                "tail_error_radius_mean": tail,
                "arithmetic_error_radius_mean": arithmetic,
                "total_radius_mean": total,
                "coeff_share": coeff / total if total else "",
                "tail_share": tail / total if total else "",
                "arithmetic_share": arithmetic / total if total else "",
                "rounding_clearance_p10": item["rounding_clearance_p10"],
                "rounding_clearance_p50": item["rounding_clearance_p50"],
                "rounding_clearance_p90": item["rounding_clearance_p90"],
                "radius_ulps_p50": _mean(
                    _number(row["radius_ulps_p50"]) for row in matching
                ),
                "radius_ulps_p90": _mean(
                    _number(row["radius_ulps_p90"]) for row in matching
                ),
            }
        )
    return rows


def _legacy_t13(study: Mapping[str, list[dict[str, str]]]) -> list[dict[str, object]]:
    fields = ("basis_method", "layer", "projection", "chosen_action")
    rows = []
    for key, values in sorted(_group(study["oracle_actions.csv"], fields).items()):
        decisions = len(values)
        selected = sum(_number(row["action_cost_bytes"]) for row in values)
        oracle = sum(_number(row["oracle_cost_bytes"]) for row in values)
        regrets = [_number(row["byte_regret"]) for row in values]
        rows.append(
            {
                "selector": key[0],
                "layer": key[1],
                "projection": key[2],
                "decisions": decisions,
                "exact_path_match_fraction": "",
                "top2_path_coverage": "",
                "oracle_bytes": oracle,
                "selected_bytes": selected,
                "byte_regret_fraction": (
                    (selected - oracle) / oracle if oracle else ""
                ),
                "p50_regret_bytes": _quantile(regrets, 0.5),
                "p90_regret_bytes": _quantile(regrets, 0.9),
                "extra_fallback_rows": "",
            }
        )
    return rows


def _legacy_t14(study: Mapping[str, list[dict[str, str]]]) -> list[dict[str, object]]:
    return [
        {
            "projection_metric": row["projection"],
            "cumulative_rank": row["rank"],
            "coefficient_precision": row["coefficient_precision"],
            "occurrences": row["occurrences"],
            "fallback_rows_mean": row["fallback_rows_mean"],
            "fallback_rows_p50": row["fallback_rows_p50"],
            "fallback_rows_p90": row["fallback_rows_p90"],
            "fallback_rows_p99": row["fallback_rows_p99"],
            "fallback_bytes_mean": "",
            "fallback_bytes_p90": row["fallback_bytes_p90"],
            "zero_fallback_occurrence_fraction": (
                1.0 - _number(row["fallback_rows_mean"])
                if _integer(row["rows_per_occurrence"]) == 1
                else ""
            ),
        }
        for row in study["fallback_distribution.csv"]
    ]


def _legacy_t15(study: Mapping[str, list[dict[str, str]]]) -> list[dict[str, object]]:
    rows = []
    for item in study["traffic_pareto.csv"]:
        complete = _number(item["complete_residual_bytes"])
        total = _number(item["total_repair_bytes"])
        logical = _number(item["exact_residual_logical_bytes"])
        page = _number(item["exact_residual_page_rounded_bytes"])
        rows.append(
            {
                "method": item["basis_method"],
                "selector": "flat_cumulative",
                "codec": item["codec"],
                "cumulative_rank": item["rank"],
                "coefficient_precision": item["coefficient_precision"],
                "basis_bytes": item["basis_bytes"],
                "coefficient_bytes": (
                    _number(item["coefficient_payload_bytes"])
                    + _number(item["coefficient_scale_bytes"])
                ),
                "radius_bytes": item["radius_bytes"],
                "preview_bytes": 0,
                "exact_row_bytes": item["exact_residual_packed_bytes"],
                "total_bytes": total,
                "fraction_of_full_residual": total / complete if complete else "",
                "overfetch_factor": page / logical if logical else "",
                "serialized_ms_20gbps": "",
                "serialized_ms_50gbps": "",
                "serialized_ms_60gbps": "",
                "assumed_overlap_ms": "",
                "blocking_ms_20gbps": "",
                "blocking_ms_50gbps": "",
                "blocking_ms_60gbps": "",
            }
        )
    return rows


def _legacy_t16(
    study: Mapping[str, list[dict[str, str]]],
    capture_legacy: Sequence[dict[str, object]],
) -> list[dict[str, object]]:
    rows = list(capture_legacy)
    for item in study["resource_usage.csv"]:
        elapsed = _number(item["elapsed_seconds"])
        seconds_per = _number(item["seconds_per_committed_token"])
        samples = (
            max(1, round(elapsed / seconds_per))
            if elapsed > 0 and seconds_per > 0
            else 1
        )
        rows.append(
            {
                "stage": item["stage"],
                "projection": item["projection"],
                "cumulative_rank": item["rank"],
                "coefficient_precision": item["coefficient_precision"],
                "macs": "",
                "scalar_ops": "",
                "bytes_read_vram": "",
                "bytes_read_host": item["storage_read_bytes"],
                "kernel_or_call_count": "",
                "cpu_ms_measured": elapsed * 1000.0 if elapsed else "",
                "gpu_ms_measured": "",
                "h2d_ms_measured": "",
                "sync_ms_measured": "",
                "samples": samples,
                "timing_status": item["timing_label"],
            }
        )
    return rows


def _legacy_t17(study: Mapping[str, list[dict[str, str]]]) -> list[dict[str, object]]:
    fields = ("rank", "projection", "chosen_action")
    rows = []
    total_decisions = len(study["oracle_actions.csv"])
    for key, values in sorted(_group(study["oracle_actions.csv"], fields).items()):
        action_cost = sum(_number(row["action_cost_bytes"]) for row in values)
        oracle_cost = sum(_number(row["oracle_cost_bytes"]) for row in values)
        rows.append(
            {
                "current_stage": key[0],
                "projection": key[1],
                "candidate_action": key[2],
                "decisions_selected": len(values),
                "selection_fraction": (
                    len(values) / total_decisions if total_decisions else ""
                ),
                "predicted_cost_bytes_equivalent": oracle_cost,
                "actual_cost_bytes_equivalent": action_cost,
                "bytes_saved_vs_exact_rows": "",
                "bytes_saved_vs_next_rank": "",
                "oracle_action_match_fraction": _mean(
                    1.0 if str(row["action_match"]).lower() == "true" else 0.0
                    for row in values
                ),
            }
        )
    return rows


def _legacy_t18(study: Mapping[str, list[dict[str, str]]]) -> list[dict[str, object]]:
    rows = []
    for item in study["memory_footprint.csv"]:
        for location, field in (
            ("system_RAM", "total_ram_bytes"),
            ("eventual_VRAM", "total_eventual_vram_bytes"),
        ):
            value = _integer(item[field])
            rows.append(
                {
                    "location": location,
                    "component": f"{item['residency_scenario']}_scenario_total",
                    "bytes": value,
                    "mib": value / (1024**2),
                    "gib": value / (1024**3),
                    "resident_or_streamed": "scenario_total",
                    "scales_with_layers": "mixed",
                    "scales_with_experts": "mixed",
                    "scales_with_context": "mixed",
                    "notes": (
                        f"fits_12gib={item['fits_12gib']}; "
                        "see study memory_footprint.csv for component breakdown"
                    ),
                }
            )
    return rows


def _legacy_t20(soundness: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    return [
        {
            "check": row["check_name"],
            "projection": "all_applicable",
            "codec": "all_evaluated",
            "method": row["evidence_scope"],
            "rank": "all_evaluated",
            "precision": "all_evaluated",
            "cases": row["cases"],
            "failures": row["failures"],
            "worst_violation": row["worst_violation"],
            "status": row["status"],
            "notes": (
                f"{row['notes']} evidence_sha256={row['evidence_sha256']}"
            ),
        }
        for row in soundness
    ]


def _legacy_t21(study: Mapping[str, list[dict[str, str]]]) -> list[dict[str, object]]:
    return [
        {
            "sample_id": "",
            "sequence_id": row["sequence_id"],
            "token_position": row["token_position"],
            "layer": row["layer"],
            "expert": row["expert"],
            "projection": row["projection"],
            "codec": row["codec"],
            "tree_path": row["selector"],
            "rank": row["rank"],
            "precision": row["coefficient_precision"],
            "activation_norm": "",
            "x_perp_norm": "",
            "rho": "",
            "centre": row["centre"],
            "radius": row["radius"],
            "radius_ulps": "",
            "rounding_clearance": "",
            "coeff_error": row["coefficient_error"],
            "tail_error": row["residual_tail_error"],
            "arithmetic_error": row["arithmetic_error"],
            "selected_fallback_rows": "",
            "fallback_bytes": "",
            "reference_value_summary": (
                f"exact={row['exact_reference']}; "
                f"rounded={row['rounded_reference']}; "
                f"prediction={row['sealed_prediction']}; "
                f"reproduction={row['reproduction_path']}"
            ),
        }
        for row in study["failure_reproductions.csv"]
    ]


def _legacy_t22(study: Mapping[str, list[dict[str, str]]]) -> list[dict[str, object]]:
    domain_index = _group(
        study["domain_generalisation.csv"],
        (
            "split",
            "prompt_domain",
            "projection",
            "rank",
            "coefficient_precision",
        ),
    )
    rows = []
    for item in study["context_strata.csv"]:
        matching = domain_index.get(
            (
                item["split"],
                item["prompt_domain"],
                item["projection"],
                item["rank"],
                item["coefficient_precision"],
            ),
            [],
        )
        rows.append(
            {
                "split": item["split"],
                "prompt_domain": item["prompt_domain"],
                "context_bucket": (
                    f"context={item['context_length_bucket']};"
                    f"position={item['token_position_bucket']}"
                ),
                "routing_frequency_bucket": "",
                "projection_metric": item["projection"],
                "rank": item["rank"],
                "precision": item["coefficient_precision"],
                "unresolved_fraction": item["unresolved_fraction"],
                "complete_vector_seal_fraction": "",
                "total_bytes_per_occurrence": _mean(
                    _number(row["bytes_per_occurrence_mean"]) for row in matching
                ),
                "sequences": sum(_integer(row["sequences"]) for row in matching),
                "occurrences": item["occurrences"],
            }
        )
    return rows


def _legacy_tables(
    study: Mapping[str, list[dict[str, str]]],
    *,
    soundness: Sequence[dict[str, object]],
    capture_legacy: Sequence[dict[str, object]],
) -> tuple[dict[str, list[dict[str, object]]], dict[str, str]]:
    rows: dict[str, list[dict[str, object]]] = {
        "T03": _legacy_t03(study),
        "T04": _legacy_t04(study),
        "T05": [],
        "T06": _legacy_t06(study),
        "T07": _legacy_t07(study),
        "T08": _legacy_t08(study),
        "T09": _legacy_t09(study),
        "T10": _legacy_t10(study),
        "T11": _legacy_t11(study),
        "T12": [],
        "T13": _legacy_t13(study),
        "T14": _legacy_t14(study),
        "T15": _legacy_t15(study),
        "T16": _legacy_t16(study, capture_legacy),
        "T17": _legacy_t17(study),
        "T18": _legacy_t18(study),
        "T19": [],
        "T20": _legacy_t20(soundness),
        "T21": _legacy_t21(study),
        "T22": _legacy_t22(study),
    }
    reasons = {
        "T03": "Mapped from authenticated study trace_coverage.csv; reference-presence fields remain blank when not represented by that source schema.",
        "T04": "Mapped from authenticated empirical backend calibration summaries; empirical maxima are not universal analytical bounds.",
        "T05": "Unavailable: no final basis-energy and orthogonality summary table exposes every T05 field.",
        "T06": "Aggregated from row sealing, complete-vector, and fallback study tables; cluster CIs remain blank because layer-wise intervals cannot be pooled soundly.",
        "T07": "Mapped from first-seal waterfall evidence; the legacy schema omits split, layer, precision, target dtype, and evidence grade.",
        "T08": "Joined from complete-vector, gate/up-joint, and down-aggregate study tables; complete-layer sealing is unavailable.",
        "T09": "Partially derived from per-layer row, traffic, and complete-vector study evidence; unavailable rank/first-seal fields remain blank.",
        "T10": "Partially derived from down-expert and row-sealing evidence; routing share and hard-case fraction remain blank when absent.",
        "T11": "Mapped from error-budget and row-sealing summaries; backend contribution is omitted because T11 has no backend column.",
        "T12": "Not applicable: the completed screen used flat cumulative bases and did not evaluate tree branches.",
        "T13": "Mapped from oracle action regret, not a learned tree selector; path-coverage fields remain blank.",
        "T14": "Mapped from fallback-distribution study evidence; mean fallback bytes are blank because the source reports byte quantiles only.",
        "T15": "Mapped from byte-accurate traffic evidence; PCIe serialization and overlap fields remain blank because no production transport model was measured.",
        "T16": "Includes low-memory capture/evaluation timing; host-read values explicitly remain Windows process-I/O counters, not physical NVMe reads.",
        "T17": "Aggregated from per-occurrence oracle action evidence; absent counterfactual next-rank/exact-row savings remain blank.",
        "T18": "Scenario totals mapped from the component-complete memory footprint study table.",
        "T19": "Unavailable by design: no production throughput projection is made from low-memory NVMe experiment timing.",
        "T20": "Exactly sixteen consolidated checks; pass requires one or more explicit zero-failure artifacts and every artifact SHA is retained.",
        "T21": "Mapped only from recorded soundness failure reproductions; header-only means no failures were recorded.",
        "T22": "Mapped from context and domain generalisation slices; routing-frequency bucket remains blank when not jointly available.",
    }
    return rows, reasons


def finalize_report_tables(
    run_dir: str | Path,
    output_dir: str | Path,
    *,
    backend_source_run: str | Path | None = None,
    capture_resources: Sequence[tuple[str, str | Path]] = (),
    unit_soundness_t20: str | Path | None = None,
    explicit_soundness_evidence: Sequence[str | Path] = (),
    full_rank_check: str | Path | None = None,
    down_aggregate_soundness: str | Path | None = None,
    allow_partial: bool = False,
) -> dict[str, Path]:
    """Stage final tables without modifying the source run."""

    run = Path(run_dir).resolve()
    output = Path(output_dir).resolve()
    context, resolved, provenance, summary, complete = _context(
        run, allow_partial=allow_partial
    )
    source_tables, source_hashes = _read_study_tables(
        run / "tables", efficacy_allowed=complete
    )

    capture_specs = [
        (stage, Path(path).resolve()) for stage, path in capture_resources
    ]
    resource_rows, resource_provenance, capture_legacy = capture_resource_rows(
        capture_specs, context=context
    )
    if resource_rows:
        source_tables["resource_usage.csv"] = [
            *source_tables["resource_usage.csv"],
            *[{name: str(row.get(name, "")) for name in STUDY_TABLE_SCHEMAS[
                "resource_usage.csv"
            ]} for row in resource_rows],
        ]

    import_manifest: dict[str, object] | None = None
    if backend_source_run is not None:
        calibration, instrumentation, import_manifest = import_backend_artifacts(
            Path(backend_source_run).resolve(), output, context=context
        )
        source_tables["backend_calibration.csv"] = [
            {name: str(row.get(name, "")) for name in STUDY_TABLE_SCHEMAS[
                "backend_calibration.csv"
            ]}
            for row in calibration
        ]
        source_tables["instrumentation_equivalence.csv"] = [
            {name: str(row.get(name, "")) for name in STUDY_TABLE_SCHEMAS[
                "instrumentation_equivalence.csv"
            ]}
            for row in instrumentation
        ]

    study_audits: list[Path] = []
    primary_audit = run / "tables" / "soundness_audit.csv"
    if primary_audit.exists():
        study_audits.append(primary_audit)
    if down_aggregate_soundness is not None:
        study_audits.append(Path(down_aggregate_soundness).resolve())
    soundness = consolidate_soundness(
        run_dir=run,
        context=context,
        resolved=resolved,
        provenance=provenance,
        summary=summary,
        study_audits=study_audits,
        unit_t20=(
            Path(unit_soundness_t20).resolve()
            if unit_soundness_t20 is not None
            else None
        ),
        explicit_evidence=[
            Path(path).resolve() for path in explicit_soundness_evidence
        ],
        full_rank_check=(
            Path(full_rank_check).resolve()
            if full_rank_check is not None
            else None
        ),
    )

    emitted: dict[str, Path] = {}
    study_output = output / "study"
    for filename in (
        "backend_calibration.csv",
        "instrumentation_equivalence.csv",
    ):
        rows = source_tables[filename]
        if not rows:
            continue
        # These are required study tables, not merely legacy-report inputs.
        # Emit a canonical copy for downstream report readers as well as the
        # provenance-oriented study copy.  This is especially important for
        # authenticated cross-run callback evidence: leaving the canonical
        # placeholder empty would make a valid run appear scientifically
        # blocked even though the import itself passed every authentication
        # gate above.
        canonical_path = output / filename
        write_study_rows(canonical_path, rows)
        emitted[filename] = canonical_path
        study_path = study_output / filename
        write_study_rows(study_path, rows)
        emitted[f"study/{filename}"] = study_path
    if resource_rows:
        path = study_output / "resource_usage.csv"
        write_study_rows(path, resource_rows)
        emitted["study/resource_usage.csv"] = path
        provenance_path = output / "capture_resource_provenance.csv"
        _atomic_csv(
            provenance_path,
            CAPTURE_RESOURCE_PROVENANCE_COLUMNS,
            resource_provenance,
        )
        emitted["capture_resource_provenance.csv"] = provenance_path

    final_soundness_path = output / "final_soundness_audit.csv"
    _atomic_csv(final_soundness_path, FINAL_SOUNDNESS_COLUMNS, soundness)
    emitted["final_soundness_audit.csv"] = final_soundness_path
    consolidated_study_audit = []
    for row in soundness:
        consolidated_study_audit.append(
            {
                **_common(
                    context,
                    split="all_evidence",
                    rank="all_evaluated",
                    precision="all_evaluated",
                ),
                "sequence_id": "ALL_EVIDENCE",
                "token_position": -1,
                "context_length": -1,
                "layer": -1,
                "expert": -1,
                "projection": "all_applicable",
                "check_name": row["check_name"],
                "checks": row["cases"],
                "failures": row["failures"],
                "status": row["status"],
            }
        )
    consolidated_study_path = study_output / "soundness_audit.csv"
    write_study_rows(consolidated_study_path, consolidated_study_audit)
    emitted["study/soundness_audit.csv"] = consolidated_study_path

    legacy_rows, reasons = _legacy_tables(
        source_tables,
        soundness=soundness,
        capture_legacy=capture_legacy,
    )
    availability: list[dict[str, object]] = []
    for table_id in (f"T{index:02d}" for index in range(3, 23)):
        rows = legacy_rows[table_id]
        path = write_rows_atomic(output, table_id, rows)
        emitted[path.name] = path
        status = (
            "available"
            if rows
            else (
                "not_applicable"
                if table_id == "T12"
                else "unavailable"
            )
        )
        sources = sorted(
            name
            for name, values in source_tables.items()
            if values
        )
        availability.append(
            {
                "table_id": table_id,
                "filename": path.name,
                "status": status,
                "row_count": len(rows),
                "evidence_sources": json.dumps(
                    sources, separators=(",", ":")
                ),
                "reason": reasons[table_id],
            }
        )
    availability_path = output / "legacy_table_availability.csv"
    _atomic_csv(
        availability_path, LEGACY_AVAILABILITY_COLUMNS, availability
    )
    emitted["legacy_table_availability.csv"] = availability_path

    if import_manifest is not None:
        import_path = output / "cross_run_backend_import.json"
        _atomic_json(import_path, import_manifest)
        emitted["cross_run_backend_import.json"] = import_path

    finalization_manifest = {
        "schema": "rankbounds-final-report-tables-v1",
        "run_id": context["run_id"],
        "source_run": str(run),
        "source_run_complete": complete,
        "efficacy_tables_allowed": complete,
        "model_sha256": context["model_sha256"],
        "trace_manifest_sha256": context["trace_sha"],
        "source_study_table_sha256": source_hashes,
        "backend_cross_run_imported": import_manifest is not None,
        "backend_sealing_rows_imported": False,
        "physical_nvme_bytes_measured_by_capture_resources": False,
        "soundness_checks": {
            "total": len(soundness),
            "pass": sum(row["status"] == "pass" for row in soundness),
            "fail": sum(row["status"] == "fail" for row in soundness),
            "not_evaluated": sum(
                row["status"] == "not_evaluated" for row in soundness
            ),
            "not_applicable": sum(
                row["status"] == "not_applicable" for row in soundness
            ),
        },
        "outputs": {},
    }
    manifest_path = output / "finalization_manifest.json"
    # The manifest does not hash itself.
    finalization_manifest["outputs"] = {
        name: {
            "path": str(path.resolve()),
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for name, path in sorted(emitted.items())
    }
    _atomic_json(manifest_path, finalization_manifest)
    emitted["finalization_manifest.json"] = manifest_path
    return emitted


def _capture_argument(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(
            "capture resource must be STAGE=MANIFEST_OR_CAPTURE_SET"
        )
    stage, raw_path = value.split("=", 1)
    if not stage or not raw_path:
        raise argparse.ArgumentTypeError(
            "capture resource must be STAGE=MANIFEST_OR_CAPTURE_SET"
        )
    return stage, Path(raw_path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Stage authenticated final soundness, capture-resource, and "
            "legacy T03-T22 report tables"
        )
    )
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--backend-source-run", type=Path)
    parser.add_argument(
        "--capture-resource",
        action="append",
        default=[],
        type=_capture_argument,
        metavar="STAGE=PATH",
    )
    parser.add_argument("--unit-soundness-t20", type=Path)
    parser.add_argument(
        "--soundness-evidence", action="append", default=[], type=Path
    )
    parser.add_argument("--full-rank-check", type=Path)
    parser.add_argument("--down-aggregate-soundness", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args(argv)
    emitted = finalize_report_tables(
        args.run_dir,
        args.output_dir,
        backend_source_run=args.backend_source_run,
        capture_resources=args.capture_resource,
        unit_soundness_t20=args.unit_soundness_t20,
        explicit_soundness_evidence=args.soundness_evidence,
        full_rank_check=args.full_rank_check,
        down_aggregate_soundness=args.down_aggregate_soundness,
        allow_partial=args.allow_partial,
    )
    print(
        json.dumps(
            {name: str(path) for name, path in sorted(emitted.items())},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "CAPTURE_RESOURCE_PROVENANCE_COLUMNS",
    "FINAL_SOUNDNESS_COLUMNS",
    "FinalizationError",
    "LEGACY_AVAILABILITY_COLUMNS",
    "SOUNDNESS_CHECKS",
    "capture_resource_rows",
    "consolidate_soundness",
    "finalize_report_tables",
    "import_backend_artifacts",
    "main",
]
