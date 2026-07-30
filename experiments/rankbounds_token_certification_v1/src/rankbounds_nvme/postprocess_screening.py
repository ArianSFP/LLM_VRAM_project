"""Honest post-processing for completed NVMe screening checkpoints.

The pilot intentionally writes immutable, nested JSON checkpoints while work is
in progress.  This module is a separate, restartable consumer of those files.
It reads only entries recorded under a checkpoint manifest's ``completed``
mapping, verifies their hashes, and writes evidence tables without modifying
the source JSON.

Physical NVMe traffic is not present in the checkpoints.  The available I/O
measurements are Windows process-transfer counters and are labelled as such in
``resource_usage.csv``.  ``nvme_io.csv`` therefore contains declared fallback
traffic but leaves observed physical-I/O fields blank.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
import csv
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from .statistics import sequence_cluster_bootstrap
from .study_tables import COMMON_KEYS, STUDY_TABLE_SCHEMAS, write_study_rows


BOOTSTRAP_REPLICATES = 2_000
CI_CONFIDENCE = 0.95
PARTIAL_DIAGNOSTIC_GRADE = "diagnostic_partial_non_efficacy"
CONFIG_FIELDS = (
    "split",
    "codec",
    "basis_method",
    "rank",
    "coefficient_precision",
    "target_dtype",
)
OUTPUT_TABLES = (
    "row_sealing_by_rank.csv",
    "complete_vector_sealing.csv",
    "fallback_distribution.csv",
    "error_budget.csv",
    "traffic_pareto.csv",
    "basis_comparison.csv",
    "precision_comparison.csv",
    "layer_rank_requirements.csv",
    "hard_layers.csv",
    "hard_experts.csv",
    "domain_generalisation.csv",
    "expert_balanced_results.csv",
    "resource_usage.csv",
    "nvme_io.csv",
    "soundness_audit.csv",
    "failure_reproductions.csv",
    "resume_manifest.csv",
)
AVAILABILITY_COLUMNS = COMMON_KEYS + (
    "artifact",
    "status",
    "reason",
    "source",
)


class PostprocessError(ValueError):
    """Raised when completed evidence is missing, inconsistent, or corrupt."""


@dataclass(slots=True)
class _Context:
    run_dir: Path
    resolved: dict[str, Any]
    provenance: dict[str, Any]
    run_id: str
    model_sha256: str
    trace_sha256: str
    evidence_grade: str
    target_dtype: str
    seed: int
    sequence_splits: dict[str, str]
    partial_diagnostic: bool = False
    ci_cache: dict[
        tuple[tuple[str, float, float], ...], tuple[float, float]
    ] = field(default_factory=dict)


@dataclass(slots=True)
class _CompletedGroup:
    split: str
    codec: str
    checkpoint_path: Path
    checkpoint_key: str
    result_path: Path
    result_relative_path: str
    result_sha256: str
    entry: dict[str, Any]
    payload: dict[str, Any]
    observations: list[dict[str, Any]] = field(default_factory=list)


def _load_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise PostprocessError(f"required JSON file is absent: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise PostprocessError(f"cannot read JSON object: {path}") from exc
    if not isinstance(value, dict):
        raise PostprocessError(f"JSON root must be an object: {path}")
    return value


def _mapping(value: object, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise PostprocessError(f"{name} must be a JSON object")
    return value


def _sequence(value: object, *, name: str) -> Sequence[Any]:
    if not isinstance(value, list):
        raise PostprocessError(f"{name} must be a JSON array")
    return value


def _string(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PostprocessError(f"{name} must be a non-empty string")
    return value


def _integer(value: object, *, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PostprocessError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise PostprocessError(f"{name} must be at least {minimum}")
    return value


def _number(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PostprocessError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise PostprocessError(f"{name} must be finite")
    return result


def _optional_number(value: object) -> float | str:
    if value is None or value == "":
        return ""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return ""
    result = float(value)
    return result if math.isfinite(result) else ""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _context(run_dir: str | Path) -> _Context:
    root = Path(run_dir).resolve()
    if not root.is_dir():
        raise PostprocessError(f"run directory is absent: {root}")
    resolved = _load_json_object(root / "resolved_config.json")
    provenance = _load_json_object(root / "provenance.json")

    run_id = _string(resolved.get("run_id"), name="resolved_config.run_id")
    model = _mapping(provenance.get("model"), name="provenance.model")
    traces = _mapping(provenance.get("traces"), name="provenance.traces")
    model_sha256 = _string(
        model.get("sha256"), name="provenance.model.sha256"
    )
    trace_sha256 = _string(
        traces.get("compact_manifest_sha256"),
        name="provenance.traces.compact_manifest_sha256",
    )
    evidence_grade = _string(
        provenance.get("evidence_grade"), name="provenance.evidence_grade"
    )
    target_dtype = _string(
        resolved.get("target_dtype"), name="resolved_config.target_dtype"
    )
    seed = _integer(resolved.get("seed"), name="resolved_config.seed")

    expected_model = resolved.get("expected_model_sha256")
    if expected_model is not None and expected_model != model_sha256:
        raise PostprocessError(
            "resolved config and provenance disagree on model SHA-256"
        )
    resolved_evidence = resolved.get("evidence_grade")
    if resolved_evidence is not None and resolved_evidence != evidence_grade:
        raise PostprocessError(
            "resolved config and provenance disagree on evidence grade"
        )

    sequence_splits: dict[str, str] = {}
    split_config = _mapping(
        resolved.get("split_config", {}), name="resolved_config.split_config"
    )
    for split, identifiers in split_config.items():
        if split not in {"train", "validation", "test"}:
            continue
        for identifier in _sequence(
            identifiers, name=f"resolved_config.split_config.{split}"
        ):
            sequence_id = _string(
                identifier,
                name=f"resolved_config.split_config.{split} sequence",
            )
            prior = sequence_splits.setdefault(sequence_id, str(split))
            if prior != split:
                raise PostprocessError(
                    f"sequence {sequence_id!r} occurs in multiple splits"
                )

    return _Context(
        run_dir=root,
        resolved=resolved,
        provenance=provenance,
        run_id=run_id,
        model_sha256=model_sha256,
        trace_sha256=trace_sha256,
        evidence_grade=evidence_grade,
        target_dtype=target_dtype,
        seed=seed,
        sequence_splits=sequence_splits,
    )


def _require_finalized_summary(
    run_dir: Path,
    *,
    allow_partial: bool,
) -> bool:
    summary_path = run_dir / "summary.json"
    try:
        summary = _load_json_object(summary_path)
    except PostprocessError:
        if not allow_partial:
            raise
        return False
    finalized = (
        summary.get("complete") is True
        and summary.get("validation_complete") is True
        and summary.get(
            "test_finalized_after_validation_selection"
        )
        is True
    )
    if not finalized and not allow_partial:
        raise PostprocessError(
            "refusing to emit efficacy tables before summary.json records "
            "complete=true, validation_complete=true, and "
            "test_finalized_after_validation_selection=true; use "
            "--allow-partial only for explicitly non-efficacy diagnostics"
        )
    return finalized


def _checkpoint_identity(path: Path) -> tuple[str, str] | None:
    stem = path.stem
    if stem.startswith("validation_"):
        codec = stem.removeprefix("validation_")
        return ("validation", codec) if codec else None
    if stem.startswith("test_selected_"):
        codec = stem.removeprefix("test_selected_")
        return ("test", codec) if codec else None
    if stem.startswith("test_"):
        codec = stem.removeprefix("test_").removeprefix("selected_")
        return ("test", codec) if codec else None
    return None


def _completed_groups(context: _Context) -> list[_CompletedGroup]:
    checkpoint_root = (context.run_dir / "checkpoints").resolve()
    if not checkpoint_root.is_dir():
        raise PostprocessError(f"checkpoint directory is absent: {checkpoint_root}")
    manifests: list[tuple[Path, str, str]] = []
    for path in sorted(checkpoint_root.glob("*.json")):
        identity = _checkpoint_identity(path)
        if identity is not None:
            manifests.append((path, *identity))
    if not manifests:
        raise PostprocessError("no validation/test checkpoint manifests found")

    groups: list[_CompletedGroup] = []
    for manifest_path, split, codec in manifests:
        manifest = _load_json_object(manifest_path)
        completed = _mapping(
            manifest.get("completed"), name=f"{manifest_path.name}.completed"
        )
        for checkpoint_key, raw_entry in sorted(completed.items()):
            entry = dict(
                _mapping(
                    raw_entry,
                    name=f"{manifest_path.name}.completed[{checkpoint_key!r}]",
                )
            )
            raw_relative = _string(
                entry.get("result_path"),
                name=f"{manifest_path.name}.{checkpoint_key}.result_path",
            )
            relative = Path(raw_relative.replace("\\", "/"))
            if relative.is_absolute() or ".." in relative.parts:
                raise PostprocessError(
                    f"unsafe checkpoint result path: {raw_relative!r}"
                )
            result_path = (checkpoint_root / relative).resolve()
            try:
                result_path.relative_to(checkpoint_root)
            except ValueError as exc:
                raise PostprocessError(
                    f"checkpoint result escapes run directory: {raw_relative!r}"
                ) from exc
            if not result_path.is_file():
                raise PostprocessError(
                    f"completed checkpoint result is absent: {result_path}"
                )
            actual_sha256 = _sha256_file(result_path)
            declared_sha256 = entry.get("sha256")
            if declared_sha256 is not None:
                declared = _string(
                    declared_sha256,
                    name=f"{manifest_path.name}.{checkpoint_key}.sha256",
                ).lower()
                if actual_sha256 != declared:
                    raise PostprocessError(
                        f"checkpoint result SHA-256 mismatch: {result_path}"
                    )
            groups.append(
                _CompletedGroup(
                    split=split,
                    codec=codec,
                    checkpoint_path=manifest_path,
                    checkpoint_key=str(checkpoint_key),
                    result_path=result_path,
                    result_relative_path=result_path.relative_to(
                        context.run_dir
                    ).as_posix(),
                    result_sha256=actual_sha256,
                    entry=entry,
                    # Defer the potentially large nested result read so only
                    # one group payload is resident while normalising.
                    payload={},
                )
            )
    if not groups:
        raise PostprocessError("checkpoint manifests contain no completed groups")
    return groups


def _component_bytes(metadata: Mapping[str, Any], name: str) -> int:
    components = _sequence(
        metadata.get("components"), name="configuration.metadata.components"
    )
    for raw_component in components:
        component = _mapping(
            raw_component, name="configuration.metadata component"
        )
        if component.get("name") == name:
            return _integer(
                component.get("payload_bytes", 0),
                name=f"metadata component {name}.payload_bytes",
                minimum=0,
            )
    return 0


def _stat(configuration: Mapping[str, Any], name: str, field_name: str) -> float | str:
    raw = configuration.get(name)
    if not isinstance(raw, Mapping):
        return ""
    return _optional_number(raw.get(field_name))


def _normalise_groups(
    context: _Context, groups: Sequence[_CompletedGroup]
) -> list[dict[str, Any]]:
    observations: list[dict[str, Any]] = []
    for completed in groups:
        payload = _load_json_object(completed.result_path)
        group = _mapping(
            payload.get("group"),
            name=f"{completed.result_path}.group",
        )
        for field_name in ("layer", "expert", "projection"):
            if (
                field_name in completed.entry
                and completed.entry[field_name] != group.get(field_name)
            ):
                raise PostprocessError(
                    "checkpoint manifest/group mismatch for "
                    f"{completed.result_path}"
                )
        layer = _integer(group.get("layer"), name="group.layer", minimum=0)
        expert = _integer(group.get("expert"), name="group.expert", minimum=0)
        projection = _string(
            group.get("projection"), name="group.projection"
        )
        occurrences = _sequence(
            payload.get("occurrences"),
            name=f"{completed.result_path}.occurrences",
        )
        declared_count = payload.get("occurrence_count")
        if declared_count is not None and int(declared_count) != len(occurrences):
            raise PostprocessError(
                f"occurrence count mismatch in {completed.result_path}"
            )

        for occurrence_index, raw_occurrence in enumerate(occurrences):
            occurrence = _mapping(
                raw_occurrence,
                name=f"{completed.result_path}.occurrences[{occurrence_index}]",
            )
            sequence_id = _string(
                occurrence.get("sequence_id"), name="occurrence.sequence_id"
            )
            expected_split = context.sequence_splits.get(sequence_id)
            if expected_split is not None and expected_split != completed.split:
                raise PostprocessError(
                    f"sequence {sequence_id!r} appears in {completed.split} "
                    f"checkpoint but is assigned to {expected_split}"
                )
            prompt_domain = _string(
                occurrence.get("prompt_domain"),
                name="occurrence.prompt_domain",
            )
            token_position = _integer(
                occurrence.get("token_position"),
                name="occurrence.token_position",
                minimum=0,
            )
            context_length = _integer(
                occurrence.get("context_length"),
                name="occurrence.context_length",
                minimum=0,
            )
            routing_weight = _number(
                occurrence.get("routing_weight", 0.0),
                name="occurrence.routing_weight",
            )
            rank_results = _mapping(
                occurrence.get("rank_results"),
                name="occurrence.rank_results",
            )
            configurations = _sequence(
                rank_results.get("configurations"),
                name="occurrence.rank_results.configurations",
            )
            for raw_configuration in configurations:
                item = _mapping(
                    raw_configuration, name="rank-result configuration"
                )
                rows = _integer(item.get("rows"), name="rows", minimum=0)
                unresolved = _integer(
                    item.get("rows_unresolved"),
                    name="rows_unresolved",
                    minimum=0,
                )
                sealed = _integer(
                    item.get("rows_sealed"),
                    name="rows_sealed",
                    minimum=0,
                )
                if unresolved > rows or sealed > rows or unresolved + sealed != rows:
                    raise PostprocessError(
                        "configuration row counts are inconsistent"
                    )
                metadata = _mapping(
                    item.get("metadata"), name="configuration.metadata"
                )
                fallback = _mapping(
                    item.get("fallback"), name="configuration.fallback"
                )
                complete = _mapping(
                    item.get("complete_residual"),
                    name="configuration.complete_residual",
                )
                basis_method = _string(
                    item.get("basis_method"), name="configuration.basis_method"
                )
                rank = _integer(
                    item.get("rank"), name="configuration.rank", minimum=0
                )
                precision = _integer(
                    item.get("coefficient_precision"),
                    name="configuration.coefficient_precision",
                    minimum=1,
                )
                target = _string(
                    item.get("target_dtype"),
                    name="configuration.target_dtype",
                )
                total_repair = _integer(
                    item.get("total_repair_bytes"),
                    name="configuration.total_repair_bytes",
                    minimum=0,
                )
                observation: dict[str, Any] = {
                    "split": completed.split,
                    "codec": completed.codec,
                    "basis_method": basis_method,
                    "rank": rank,
                    "coefficient_precision": precision,
                    "target_dtype": target,
                    "sequence_id": sequence_id,
                    "sample_id": str(occurrence.get("sample_id", "")),
                    "token_position": token_position,
                    "context_length": context_length,
                    "prompt_domain": prompt_domain,
                    "layer": layer,
                    "expert": expert,
                    "projection": projection,
                    "routing_weight": routing_weight,
                    "selector": str(item.get("selector", "")),
                    "rows": rows,
                    "rows_sealed": sealed,
                    "rows_unresolved": unresolved,
                    "complete_vector_sealed": bool(
                        item.get("complete_vector_sealed", False)
                    ),
                    "interval_failures": int(
                        item.get("interval_failures", 0)
                    ),
                    "sealed_failures": int(item.get("sealed_failures", 0)),
                    "fallback_failures": int(
                        item.get("fallback_failures", 0)
                    ),
                    "tail_monotonicity_failures": int(
                        item.get("tail_monotonicity_failures", 0)
                    ),
                    "reconstruction_failures": int(
                        item.get("reconstruction_failures", 0)
                    ),
                    "soundness_failures": int(
                        item.get("soundness_failures", 0)
                    ),
                    "metadata_bytes": _integer(
                        metadata.get("total_encoded_bytes"),
                        name="metadata.total_encoded_bytes",
                        minimum=0,
                    ),
                    "basis_bytes": _component_bytes(metadata, "basis"),
                    "coefficient_payload_bytes": _component_bytes(
                        metadata, "coefficients"
                    ),
                    "coefficient_scale_bytes": _component_bytes(
                        metadata, "coefficient_row_scales"
                    ),
                    "radius_bytes": _component_bytes(metadata, "row_radii"),
                    "selector_bytes": _component_bytes(metadata, "selector"),
                    "mask_bytes": _component_bytes(metadata, "row_mask"),
                    "index_bytes": _component_bytes(metadata, "row_indices"),
                    "header_bytes": _component_bytes(metadata, "header"),
                    "alignment_bytes": int(
                        metadata.get("inter_component_padding_bytes", 0)
                    )
                    + int(fallback.get("alignment_padding_bytes", 0)),
                    "padding_bytes": int(
                        metadata.get("final_padding_bytes", 0)
                    ),
                    "fallback_rows": int(fallback.get("row_count", unresolved)),
                    "fallback_logical_bytes": int(
                        fallback.get("logical_packed_bytes", 0)
                    ),
                    "fallback_packed_bytes": int(
                        fallback.get("actual_packed_payload_bytes", 0)
                    ),
                    "fallback_contiguous_span_bytes": int(
                        fallback.get("contiguous_span_bytes", 0)
                    ),
                    "fallback_page_rounded_bytes": int(
                        fallback.get("page_rounded_bytes", 0)
                    ),
                    "fallback_bytes": int(
                        fallback.get("requested_aligned_bytes", 0)
                    ),
                    "complete_residual_bytes": int(
                        complete.get("requested_aligned_bytes", 0)
                    ),
                    "total_repair_bytes": total_repair,
                    "radius_mean": _stat(item, "radius_ulps", "mean"),
                    "radius_p50": _stat(item, "radius_ulps", "p50"),
                    "radius_p90": _stat(item, "radius_ulps", "p90"),
                    "radius_p95": _stat(item, "radius_ulps", "p95"),
                    "radius_p99": _stat(item, "radius_ulps", "p99"),
                    "radius_max": _stat(item, "radius_ulps", "maximum"),
                    "clearance_mean": _stat(
                        item, "rounding_clearance", "mean"
                    ),
                    "clearance_p10": _stat(
                        item, "rounding_clearance", "p10"
                    ),
                    "clearance_p50": _stat(
                        item, "rounding_clearance", "p50"
                    ),
                    "clearance_p90": _stat(
                        item, "rounding_clearance", "p90"
                    ),
                    "clearance_min": _stat(
                        item, "rounding_clearance", "minimum"
                    ),
                    "rho_mean": _stat(item, "rho", "mean"),
                    "rho_p50": _stat(item, "rho", "p50"),
                    "rho_p90": _stat(item, "rho", "p90"),
                    "rho_p99": _stat(item, "rho", "p99"),
                    "x_perp_norm": _number(
                        item.get("x_perp_norm", 0.0), name="x_perp_norm"
                    ),
                    "coefficient_error_mean": _number(
                        item.get("coefficient_error_mean", 0.0),
                        name="coefficient_error_mean",
                    ),
                    "residual_tail_mean": _number(
                        item.get("residual_tail_mean", 0.0),
                        name="residual_tail_mean",
                    ),
                    "arithmetic_error_mean": _number(
                        item.get("arithmetic_error_mean", 0.0),
                        name="arithmetic_error_mean",
                    ),
                    "backend_error_mean": _number(
                        item.get("backend_error_mean", 0.0),
                        name="backend_error_mean",
                    ),
                    "failures": list(item.get("failures", [])),
                    "result_relative_path": completed.result_relative_path,
                    "checkpoint_key": completed.checkpoint_key,
                }
                observations.append(observation)
                completed.observations.append(observation)
        # Keep only the small structures needed for resource/resume tables.
        # The input JSON object and its nested row-index encoding are never
        # modified on disk.
        completed.payload = {
            "group": dict(group),
            "occurrence_count": len(occurrences),
            "resource_usage": payload.get("resource_usage"),
        }
    if not observations:
        raise PostprocessError("completed groups contain no configurations")
    return observations


def _common(
    context: _Context,
    *,
    split: str,
    codec: str,
    basis_method: str,
    rank: int,
    coefficient_precision: int,
    target_dtype: str,
) -> dict[str, object]:
    return {
        "run_id": context.run_id,
        "model_sha256": context.model_sha256,
        "trace_manifest_sha256": context.trace_sha256,
        "split": split,
        "evidence_grade": context.evidence_grade,
        "codec": codec,
        "basis_method": basis_method,
        "rank": rank,
        "coefficient_precision": coefficient_precision,
        "target_dtype": target_dtype,
    }


def _common_for_record(
    context: _Context, record: Mapping[str, Any]
) -> dict[str, object]:
    return _common(
        context,
        split=str(record["split"]),
        codec=str(record["codec"]),
        basis_method=str(record["basis_method"]),
        rank=int(record["rank"]),
        coefficient_precision=int(record["coefficient_precision"]),
        target_dtype=str(record["target_dtype"]),
    )


def _grouped(
    records: Iterable[dict[str, Any]], fields: Sequence[str]
) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    result: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        result[tuple(record[field] for field in fields)].append(record)
    return result


def _weighted(
    records: Sequence[Mapping[str, Any]],
    field_name: str,
    *,
    weight_name: str = "rows",
) -> float | str:
    numerator = 0.0
    denominator = 0.0
    for record in records:
        value = record.get(field_name)
        if value == "" or value is None:
            continue
        weight = float(record.get(weight_name, 1))
        numeric = float(value)
        if math.isfinite(numeric) and math.isfinite(weight) and weight >= 0:
            numerator += numeric * weight
            denominator += weight
    return numerator / denominator if denominator > 0 else ""


def _single_occurrence_summary(
    records: Sequence[Mapping[str, Any]], field_name: str
) -> float | str:
    """Return a stored quantile only when it is already the pooled quantile.

    Means and extrema can be combined from occurrence summaries, but quantiles
    cannot.  Leaving multi-occurrence quantiles blank is preferable to
    presenting an average of quantiles as a pooled percentile.
    """

    if len(records) != 1:
        return ""
    value = records[0].get(field_name)
    return "" if value in (None, "") else float(value)


def _percentiles(values: Iterable[float | int]) -> dict[str, float | str]:
    numeric = np.asarray(list(values), dtype=np.float64)
    if numeric.size == 0:
        return {
            "mean": "",
            "p50": "",
            "p90": "",
            "p95": "",
            "p99": "",
            "maximum": "",
        }
    p50, p90, p95, p99 = np.percentile(numeric, (50, 90, 95, 99))
    return {
        "mean": float(np.mean(numeric)),
        "p50": float(p50),
        "p90": float(p90),
        "p95": float(p95),
        "p99": float(p99),
        "maximum": float(np.max(numeric)),
    }


def _ratio_ci(
    context: _Context,
    records: Sequence[Mapping[str, Any]],
    *,
    numerator_name: str,
    denominator_name: str,
) -> tuple[float, float]:
    clustered: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for record in records:
        sequence_id = str(record["sequence_id"])
        clustered[sequence_id][0] += float(record[numerator_name])
        clustered[sequence_id][1] += float(record[denominator_name])
    signature = tuple(
        (sequence_id, values[0], values[1])
        for sequence_id, values in sorted(clustered.items())
    )
    cached = context.ci_cache.get(signature)
    if cached is not None:
        return cached
    rows = [
        {
            "sequence_id": sequence_id,
            "numerator": numerator,
            "denominator": denominator,
        }
        for sequence_id, numerator, denominator in signature
    ]
    ci = sequence_cluster_bootstrap(
        rows,
        numerator_col="numerator",
        denominator_col="denominator",
        replicates=BOOTSTRAP_REPLICATES,
        seed=context.seed,
        confidence=CI_CONFIDENCE,
    )
    result = (ci.low, ci.high)
    context.ci_cache[signature] = result
    return result


def _config_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(record[field] for field in CONFIG_FIELDS)


def _common_from_config(
    context: _Context, config: Sequence[Any]
) -> dict[str, object]:
    split, codec, basis, rank, precision, target = config
    return _common(
        context,
        split=str(split),
        codec=str(codec),
        basis_method=str(basis),
        rank=int(rank),
        coefficient_precision=int(precision),
        target_dtype=str(target),
    )


def _row_sealing_rows(
    context: _Context, observations: Sequence[dict[str, Any]]
) -> list[dict[str, object]]:
    fields = CONFIG_FIELDS + (
        "prompt_domain",
        "layer",
        "expert",
        "projection",
        "selector",
    )
    rows: list[dict[str, object]] = []
    for key, records in sorted(_grouped(observations, fields).items()):
        config = key[: len(CONFIG_FIELDS)]
        domain, layer, expert, projection, selector = key[len(CONFIG_FIELDS) :]
        evaluated = sum(int(record["rows"]) for record in records)
        sealed = sum(int(record["rows_sealed"]) for record in records)
        unresolved = sum(int(record["rows_unresolved"]) for record in records)
        ci_low, ci_high = _ratio_ci(
            context,
            records,
            numerator_name="rows_unresolved",
            denominator_name="rows",
        )
        x_perp = _percentiles(
            float(record["x_perp_norm"]) for record in records
        )
        row = _common_from_config(context, config)
        row.update(
            {
                "prompt_domain": domain,
                "layer": layer,
                "expert": expert,
                "projection": projection,
                "selector": selector,
                "rows_evaluated": evaluated,
                "rows_sealed": sealed,
                "rows_unresolved": unresolved,
                "unresolved_fraction": (
                    unresolved / evaluated if evaluated else 0.0
                ),
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "radius_ulps_mean": _weighted(records, "radius_mean"),
                "radius_ulps_p50": _single_occurrence_summary(
                    records, "radius_p50"
                ),
                "radius_ulps_p90": _single_occurrence_summary(
                    records, "radius_p90"
                ),
                "radius_ulps_p95": _single_occurrence_summary(
                    records, "radius_p95"
                ),
                "radius_ulps_p99": _single_occurrence_summary(
                    records, "radius_p99"
                ),
                "radius_ulps_max": max(
                    (
                        float(record["radius_max"])
                        for record in records
                        if record["radius_max"] != ""
                    ),
                    default="",
                ),
                "clearance_mean": _weighted(records, "clearance_mean"),
                "clearance_p10": _single_occurrence_summary(
                    records, "clearance_p10"
                ),
                "clearance_p50": _single_occurrence_summary(
                    records, "clearance_p50"
                ),
                "clearance_p90": _single_occurrence_summary(
                    records, "clearance_p90"
                ),
                "clearance_min": min(
                    (
                        float(record["clearance_min"])
                        for record in records
                        if record["clearance_min"] != ""
                    ),
                    default="",
                ),
                "rho_mean": _weighted(records, "rho_mean"),
                "rho_p50": _single_occurrence_summary(records, "rho_p50"),
                "rho_p90": _single_occurrence_summary(records, "rho_p90"),
                "rho_p99": _single_occurrence_summary(records, "rho_p99"),
                "x_perp_mean": x_perp["mean"],
                "x_perp_p50": x_perp["p50"],
                "x_perp_p90": x_perp["p90"],
                "x_perp_p99": x_perp["p99"],
                "coefficient_error_mean": _weighted(
                    records, "coefficient_error_mean"
                ),
                "residual_tail_mean": _weighted(
                    records, "residual_tail_mean"
                ),
                "arithmetic_error_mean": _weighted(
                    records, "arithmetic_error_mean"
                ),
                "backend_error_mean": _weighted(
                    records, "backend_error_mean"
                ),
            }
        )
        rows.append(row)
    return rows


def _first_complete_rank(
    observations: Sequence[dict[str, Any]],
) -> dict[tuple[Any, ...], int | str]:
    scope_fields = (
        "split",
        "codec",
        "basis_method",
        "coefficient_precision",
        "target_dtype",
        "prompt_domain",
        "layer",
        "projection",
    )
    result: dict[tuple[Any, ...], int | str] = {}
    for scope, records in _grouped(observations, scope_fields).items():
        by_rank = _grouped(records, ("rank",))
        first: int | str = ">max_rank"
        for (rank,), rank_records in sorted(by_rank.items()):
            if rank_records and all(
                bool(record["complete_vector_sealed"])
                and int(record["fallback_rows"]) == 0
                for record in rank_records
            ):
                first = int(rank)
                break
        result[scope] = first
    return result


def _complete_vector_rows(
    context: _Context, observations: Sequence[dict[str, Any]]
) -> list[dict[str, object]]:
    first_ranks = _first_complete_rank(observations)
    fields = CONFIG_FIELDS + (
        "prompt_domain",
        "layer",
        "projection",
    )
    rows: list[dict[str, object]] = []
    for key, records in sorted(_grouped(observations, fields).items()):
        config = key[: len(CONFIG_FIELDS)]
        domain, layer, projection = key[len(CONFIG_FIELDS) :]
        unresolved = [int(record["rows_unresolved"]) for record in records]
        summary = _percentiles(unresolved)
        complete_count = sum(
            bool(record["complete_vector_sealed"]) for record in records
        )
        zero_fallback = sum(
            int(record["fallback_rows"]) == 0 for record in records
        )
        scope = (
            config[0],
            config[1],
            config[2],
            config[4],
            config[5],
            domain,
            layer,
            projection,
        )
        row = _common_from_config(context, config)
        row.update(
            {
                "prompt_domain": domain,
                "layer": layer,
                "projection": projection,
                "occurrences": len(records),
                "zero_fallback_fraction": (
                    zero_fallback / len(records) if records else 0.0
                ),
                "complete_vector_seal_fraction": (
                    complete_count / len(records) if records else 0.0
                ),
                "first_complete_rank": first_ranks[scope],
                "unresolved_rows_mean": summary["mean"],
                "unresolved_rows_p50": summary["p50"],
                "unresolved_rows_p90": summary["p90"],
                "unresolved_rows_p95": summary["p95"],
                "unresolved_rows_p99": summary["p99"],
                "unresolved_rows_max": summary["maximum"],
                "metadata_bytes": sum(
                    int(record["metadata_bytes"]) for record in records
                ),
                "fallback_bytes": sum(
                    int(record["fallback_bytes"]) for record in records
                ),
                "total_repair_bytes": sum(
                    int(record["total_repair_bytes"]) for record in records
                ),
                # No deployable residency experiment is present in the group
                # checkpoints, so a deployment gap would be invented.
                "ideal_deployable_metadata_gap": "",
            }
        )
        rows.append(row)
    return rows


def _fallback_rows(
    context: _Context, observations: Sequence[dict[str, Any]]
) -> list[dict[str, object]]:
    fields = CONFIG_FIELDS + ("prompt_domain", "projection")
    rows: list[dict[str, object]] = []
    for key, records in sorted(_grouped(observations, fields).items()):
        config = key[: len(CONFIG_FIELDS)]
        domain, projection = key[len(CONFIG_FIELDS) :]
        fallback_counts = _percentiles(
            int(record["fallback_rows"]) for record in records
        )
        fallback_bytes = _percentiles(
            int(record["fallback_bytes"]) for record in records
        )
        row = _common_from_config(context, config)
        row.update(
            {
                "prompt_domain": domain,
                "projection": projection,
                "occurrences": len(records),
                "rows_per_occurrence": (
                    sum(int(record["rows"]) for record in records)
                    / len(records)
                    if records
                    else 0.0
                ),
                "fallback_rows_mean": fallback_counts["mean"],
                "fallback_rows_p50": fallback_counts["p50"],
                "fallback_rows_p90": fallback_counts["p90"],
                "fallback_rows_p95": fallback_counts["p95"],
                "fallback_rows_p99": fallback_counts["p99"],
                "fallback_rows_max": fallback_counts["maximum"],
                "fallback_bytes_p50": fallback_bytes["p50"],
                "fallback_bytes_p90": fallback_bytes["p90"],
                "fallback_bytes_p95": fallback_bytes["p95"],
                "fallback_bytes_p99": fallback_bytes["p99"],
                "fallback_bytes_max": fallback_bytes["maximum"],
            }
        )
        rows.append(row)
    return rows


def _error_budget_rows(
    context: _Context, observations: Sequence[dict[str, Any]]
) -> list[dict[str, object]]:
    fields = CONFIG_FIELDS + ("prompt_domain", "layer", "projection")
    rows: list[dict[str, object]] = []
    for key, records in sorted(_grouped(observations, fields).items()):
        config = key[: len(CONFIG_FIELDS)]
        domain, layer, projection = key[len(CONFIG_FIELDS) :]
        coefficient = _weighted(records, "coefficient_error_mean")
        residual = _weighted(records, "residual_tail_mean")
        arithmetic = _weighted(records, "arithmetic_error_mean")
        backend = _weighted(records, "backend_error_mean")
        numeric_parts = (coefficient, residual, arithmetic, backend)
        total_radius: float | str = (
            sum(float(value) for value in numeric_parts)
            if all(value != "" for value in numeric_parts)
            else ""
        )
        row = _common_from_config(context, config)
        row.update(
            {
                "prompt_domain": domain,
                "layer": layer,
                "projection": projection,
                "rows": sum(int(record["rows"]) for record in records),
                "coefficient_error_mean": coefficient,
                "residual_tail_mean": residual,
                "arithmetic_error_mean": arithmetic,
                "backend_error_mean": backend,
                "total_radius_mean": total_radius,
                "rounding_clearance_p10": _single_occurrence_summary(
                    records, "clearance_p10"
                ),
                "rounding_clearance_p50": _single_occurrence_summary(
                    records, "clearance_p50"
                ),
                "rounding_clearance_p90": _single_occurrence_summary(
                    records, "clearance_p90"
                ),
            }
        )
        rows.append(row)
    return rows


def _candidate_aggregate(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, object]:
    total_rows = sum(int(record["rows"]) for record in records)
    unresolved = sum(int(record["rows_unresolved"]) for record in records)
    total_repair = sum(int(record["total_repair_bytes"]) for record in records)
    complete = sum(
        int(record["complete_residual_bytes"]) for record in records
    )
    return {
        "occurrences": len(records),
        "rows_unresolved": unresolved,
        "sealed_fraction": (
            1.0 - unresolved / total_rows if total_rows else 0.0
        ),
        "basis_bytes": sum(int(record["basis_bytes"]) for record in records),
        "coefficient_payload_bytes": sum(
            int(record["coefficient_payload_bytes"]) for record in records
        ),
        "coefficient_scale_bytes": sum(
            int(record["coefficient_scale_bytes"]) for record in records
        ),
        "radius_bytes": sum(int(record["radius_bytes"]) for record in records),
        "selector_bytes": sum(
            int(record["selector_bytes"]) for record in records
        ),
        "mask_bytes": sum(int(record["mask_bytes"]) for record in records),
        "index_bytes": sum(int(record["index_bytes"]) for record in records),
        "header_bytes": sum(int(record["header_bytes"]) for record in records),
        "alignment_bytes": sum(
            int(record["alignment_bytes"]) for record in records
        ),
        "padding_bytes": sum(
            int(record["padding_bytes"]) for record in records
        ),
        "exact_residual_logical_bytes": sum(
            int(record["fallback_logical_bytes"]) for record in records
        ),
        "exact_residual_packed_bytes": sum(
            int(record["fallback_packed_bytes"]) for record in records
        ),
        "exact_residual_contiguous_span_bytes": sum(
            int(record["fallback_contiguous_span_bytes"])
            for record in records
        ),
        "exact_residual_page_rounded_bytes": sum(
            int(record["fallback_page_rounded_bytes"]) for record in records
        ),
        "total_repair_bytes": total_repair,
        "complete_residual_bytes": complete,
        "byte_reduction_fraction": (
            1.0 - total_repair / complete if complete else 0.0
        ),
    }


def _traffic_rows(
    context: _Context, observations: Sequence[dict[str, Any]]
) -> list[dict[str, object]]:
    candidates: list[dict[str, object]] = []
    for config, records in sorted(
        _grouped(observations, CONFIG_FIELDS).items()
    ):
        aggregate = _candidate_aggregate(records)
        aggregate.pop("rows_unresolved")
        row = _common_from_config(context, config)
        row.update(
            {
                "prompt_domain": "all",
                "projection": "all_routed_projections",
                "residency_scenario": "all_metadata_streamed_cold",
                **aggregate,
                "pareto_optimal": True,
            }
        )
        candidates.append(row)

    for candidate in candidates:
        candidate["pareto_optimal"] = not any(
            other is not candidate
            and other["split"] == candidate["split"]
            and float(other["sealed_fraction"])
            >= float(candidate["sealed_fraction"])
            and int(other["total_repair_bytes"])
            <= int(candidate["total_repair_bytes"])
            and (
                float(other["sealed_fraction"])
                > float(candidate["sealed_fraction"])
                or int(other["total_repair_bytes"])
                < int(candidate["total_repair_bytes"])
            )
            for other in candidates
        )
    return candidates


def _basis_comparison_rows(
    context: _Context, observations: Sequence[dict[str, Any]]
) -> list[dict[str, object]]:
    fields = CONFIG_FIELDS + ("prompt_domain", "projection")
    rows: list[dict[str, object]] = []
    for key, records in sorted(_grouped(observations, fields).items()):
        config = key[: len(CONFIG_FIELDS)]
        domain, projection = key[len(CONFIG_FIELDS) :]
        aggregate = _candidate_aggregate(records)
        row = _common_from_config(context, config)
        row.update(
            {
                "prompt_domain": domain,
                "projection": projection,
                "occurrences": aggregate["occurrences"],
                "rows_unresolved": aggregate["rows_unresolved"],
                "total_repair_bytes": aggregate["total_repair_bytes"],
                "complete_residual_bytes": aggregate[
                    "complete_residual_bytes"
                ],
                "byte_reduction_fraction": aggregate[
                    "byte_reduction_fraction"
                ],
            }
        )
        rows.append(row)
    return rows


def _precision_comparison_rows(
    context: _Context, observations: Sequence[dict[str, Any]]
) -> list[dict[str, object]]:
    fields = CONFIG_FIELDS + ("prompt_domain", "projection")
    rows: list[dict[str, object]] = []
    for key, records in sorted(_grouped(observations, fields).items()):
        config = key[: len(CONFIG_FIELDS)]
        domain, projection = key[len(CONFIG_FIELDS) :]
        row = _common_from_config(context, config)
        row.update(
            {
                "prompt_domain": domain,
                "projection": projection,
                "occurrences": len(records),
                "rows_unresolved": sum(
                    int(record["rows_unresolved"]) for record in records
                ),
                "coefficient_payload_bytes": sum(
                    int(record["coefficient_payload_bytes"])
                    for record in records
                ),
                "coefficient_scale_bytes": sum(
                    int(record["coefficient_scale_bytes"])
                    for record in records
                ),
                "coefficient_error_mean": _weighted(
                    records, "coefficient_error_mean"
                ),
                "total_repair_bytes": sum(
                    int(record["total_repair_bytes"]) for record in records
                ),
            }
        )
        rows.append(row)
    return rows


def _layer_rank_rows(
    context: _Context, observations: Sequence[dict[str, Any]]
) -> list[dict[str, object]]:
    scope_fields = (
        "split",
        "codec",
        "basis_method",
        "coefficient_precision",
        "target_dtype",
        "prompt_domain",
        "layer",
        "projection",
    )
    rows: list[dict[str, object]] = []
    for scope, records in sorted(_grouped(observations, scope_fields).items()):
        (
            split,
            codec,
            basis,
            precision,
            target,
            domain,
            layer,
            projection,
        ) = scope
        by_rank = _grouped(records, ("rank",))
        ranked: list[tuple[int, float, list[dict[str, Any]]]] = []
        for (rank,), rank_records in sorted(by_rank.items()):
            total = sum(int(record["rows"]) for record in rank_records)
            sealed = sum(
                int(record["rows_sealed"]) for record in rank_records
            )
            ranked.append(
                (int(rank), sealed / total if total else 0.0, rank_records)
            )
        max_rank, _, max_records = ranked[-1]
        requirements: list[int | str] = []
        for threshold in (0.90, 0.99, 0.999):
            hit = next(
                (rank for rank, fraction, _ in ranked if fraction >= threshold),
                None,
            )
            requirements.append(">max_rank" if hit is None else hit)
        ci_low, ci_high = _ratio_ci(
            context,
            max_records,
            numerator_name="rows_sealed",
            denominator_name="rows",
        )
        row = _common(
            context,
            split=str(split),
            codec=str(codec),
            basis_method=str(basis),
            rank=max_rank,
            coefficient_precision=int(precision),
            target_dtype=str(target),
        )
        row.update(
            {
                "prompt_domain": domain,
                "layer": layer,
                "projection": projection,
                "rows_evaluated": sum(
                    int(record["rows"]) for record in max_records
                ),
                "rank_for_90_percent": requirements[0],
                "rank_for_99_percent": requirements[1],
                "rank_for_99_9_percent": requirements[2],
                "ci95_low": ci_low,
                "ci95_high": ci_high,
            }
        )
        rows.append(row)
    return rows


def _hard_layer_rows(
    context: _Context, observations: Sequence[dict[str, Any]]
) -> list[dict[str, object]]:
    aggregated: list[tuple[tuple[Any, ...], int, int]] = []
    fields = CONFIG_FIELDS + ("projection", "layer")
    for key, records in _grouped(observations, fields).items():
        aggregated.append(
            (
                key,
                len(records),
                sum(int(record["fallback_bytes"]) for record in records),
            )
        )
    strata: dict[tuple[Any, ...], list[tuple[tuple[Any, ...], int, int]]] = (
        defaultdict(list)
    )
    for item in aggregated:
        key = item[0]
        strata[key[: len(CONFIG_FIELDS)] + (key[-2],)].append(item)

    rows: list[dict[str, object]] = []
    for _, items in sorted(strata.items()):
        ordered = sorted(items, key=lambda item: (-item[2], item[0][-1]))
        total = sum(item[2] for item in ordered)
        cumulative = 0
        for difficulty_rank, (key, occurrences, fallback) in enumerate(
            ordered, start=1
        ):
            cumulative += fallback
            config = key[: len(CONFIG_FIELDS)]
            projection, layer = key[len(CONFIG_FIELDS) :]
            row = _common_from_config(context, config)
            row.update(
                {
                    "projection": projection,
                    "layer": layer,
                    "occurrences": occurrences,
                    "fallback_bytes": fallback,
                    "fallback_fraction": fallback / total if total else 0.0,
                    "cumulative_fallback_fraction": (
                        cumulative / total if total else 0.0
                    ),
                    "difficulty_rank": difficulty_rank,
                }
            )
            rows.append(row)
    return rows


def _routing_frequency_bucket(occurrences: int) -> str:
    if occurrences <= 1:
        return "single_occurrence"
    if occurrences <= 4:
        return "2_to_4_occurrences"
    return "5_plus_occurrences"


def _hard_expert_rows(
    context: _Context, observations: Sequence[dict[str, Any]]
) -> list[dict[str, object]]:
    aggregated: list[tuple[tuple[Any, ...], int, int]] = []
    fields = CONFIG_FIELDS + ("projection", "layer", "expert")
    for key, records in _grouped(observations, fields).items():
        aggregated.append(
            (
                key,
                len(records),
                sum(int(record["fallback_bytes"]) for record in records),
            )
        )
    strata: dict[tuple[Any, ...], list[tuple[tuple[Any, ...], int, int]]] = (
        defaultdict(list)
    )
    for item in aggregated:
        key = item[0]
        strata[key[: len(CONFIG_FIELDS)] + (key[-3],)].append(item)

    rows: list[dict[str, object]] = []
    for _, items in sorted(strata.items()):
        ordered = sorted(
            items, key=lambda item: (-item[2], item[0][-2], item[0][-1])
        )
        total = sum(item[2] for item in ordered)
        cumulative = 0
        for difficulty_rank, (key, occurrences, fallback) in enumerate(
            ordered, start=1
        ):
            cumulative += fallback
            config = key[: len(CONFIG_FIELDS)]
            projection, layer, expert = key[len(CONFIG_FIELDS) :]
            row = _common_from_config(context, config)
            row.update(
                {
                    "projection": projection,
                    "layer": layer,
                    "expert": expert,
                    "occurrences": occurrences,
                    "routing_frequency_bucket": _routing_frequency_bucket(
                        occurrences
                    ),
                    "fallback_bytes": fallback,
                    "fallback_fraction": fallback / total if total else 0.0,
                    "cumulative_fallback_fraction": (
                        cumulative / total if total else 0.0
                    ),
                    "difficulty_rank": difficulty_rank,
                }
            )
            rows.append(row)
    return rows


def _domain_generalisation_rows(
    context: _Context, observations: Sequence[dict[str, Any]]
) -> list[dict[str, object]]:
    fields = CONFIG_FIELDS + ("prompt_domain", "projection")
    rows: list[dict[str, object]] = []
    for key, records in sorted(_grouped(observations, fields).items()):
        config = key[: len(CONFIG_FIELDS)]
        domain, projection = key[len(CONFIG_FIELDS) :]
        evaluated = sum(int(record["rows"]) for record in records)
        unresolved = sum(int(record["rows_unresolved"]) for record in records)
        ci_low, ci_high = _ratio_ci(
            context,
            records,
            numerator_name="rows_unresolved",
            denominator_name="rows",
        )
        tokens = {
            (str(record["sequence_id"]), int(record["token_position"]))
            for record in records
        }
        total_bytes = sum(
            int(record["total_repair_bytes"]) for record in records
        )
        row = _common_from_config(context, config)
        row.update(
            {
                "prompt_domain": domain,
                "projection": projection,
                "sequences": len(
                    {str(record["sequence_id"]) for record in records}
                ),
                "occurrences": len(records),
                "unresolved_fraction": (
                    unresolved / evaluated if evaluated else 0.0
                ),
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "bytes_per_occurrence_mean": (
                    total_bytes / len(records) if records else 0.0
                ),
                "bytes_per_token_mean": (
                    total_bytes / len(tokens) if tokens else 0.0
                ),
            }
        )
        rows.append(row)
    return rows


def _expert_balanced_rows(
    context: _Context, observations: Sequence[dict[str, Any]]
) -> list[dict[str, object]]:
    fields = CONFIG_FIELDS + ("projection",)
    rows: list[dict[str, object]] = []
    for key, records in sorted(_grouped(observations, fields).items()):
        config = key[: len(CONFIG_FIELDS)]
        (projection,) = key[len(CONFIG_FIELDS) :]
        experts = _grouped(records, ("layer", "expert"))
        expert_unresolved: list[float] = []
        expert_bytes: list[float] = []
        for expert_records in experts.values():
            evaluated = sum(
                int(record["rows"]) for record in expert_records
            )
            unresolved = sum(
                int(record["rows_unresolved"]) for record in expert_records
            )
            total_bytes = sum(
                int(record["total_repair_bytes"])
                for record in expert_records
            )
            if evaluated:
                expert_unresolved.append(unresolved / evaluated)
            if expert_records:
                expert_bytes.append(total_bytes / len(expert_records))
        total_rows = sum(int(record["rows"]) for record in records)
        total_unresolved = sum(
            int(record["rows_unresolved"]) for record in records
        )
        total_bytes = sum(
            int(record["total_repair_bytes"]) for record in records
        )
        row = _common_from_config(context, config)
        row.update(
            {
                "projection": projection,
                "experts_observed": len(experts),
                "occurrence_weighted_unresolved_fraction": (
                    total_unresolved / total_rows if total_rows else 0.0
                ),
                "expert_balanced_unresolved_fraction": (
                    float(np.mean(expert_unresolved))
                    if expert_unresolved
                    else 0.0
                ),
                "occurrence_weighted_bytes_per_occurrence": (
                    total_bytes / len(records) if records else 0.0
                ),
                "expert_balanced_bytes_per_occurrence": (
                    float(np.mean(expert_bytes)) if expert_bytes else 0.0
                ),
            }
        )
        rows.append(row)
    return rows


def _group_common(
    context: _Context, group: _CompletedGroup
) -> dict[str, object]:
    configs = sorted({_config_key(record) for record in group.observations})
    if len(configs) == 1:
        return _common_from_config(context, configs[0])
    return _common(
        context,
        split=group.split,
        codec=group.codec,
        basis_method="multiple_validation_candidates",
        rank=-1,
        coefficient_precision=-1,
        target_dtype=context.target_dtype,
    )


def _group_coordinates(
    group: _CompletedGroup,
) -> tuple[str, int, int, int]:
    coordinates = {
        (
            str(record["sequence_id"]),
            int(record["token_position"]),
            int(record["context_length"]),
        )
        for record in group.observations
    }
    token_count = len(
        {
            (sequence_id, token_position)
            for sequence_id, token_position, _ in coordinates
        }
    )
    if len(coordinates) == 1:
        sequence_id, token_position, context_length = next(iter(coordinates))
        return sequence_id, token_position, context_length, token_count
    return "ALL_IN_GROUP", -1, -1, token_count


def _resource_rows(
    context: _Context, groups: Sequence[_CompletedGroup]
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for group in groups:
        raw_usage = group.payload.get("resource_usage")
        if not isinstance(raw_usage, Mapping):
            continue
        usage = _mapping(raw_usage, name="group.resource_usage")
        after = _mapping(
            usage.get("after", {}), name="group.resource_usage.after"
        )
        delta = _mapping(
            usage.get("delta", {}), name="group.resource_usage.delta"
        )
        group_key = _mapping(group.payload.get("group"), name="group")
        sequence_id, token_position, _, token_count = _group_coordinates(group)
        elapsed = _optional_number(delta.get("elapsed_seconds"))
        common = _group_common(context, group)
        common.update(
            {
                "stage": f"{group.split}_group_evaluation",
                "sequence_id": sequence_id,
                "token_position": token_position,
                "layer": group_key.get("layer", ""),
                "projection": group_key.get("projection", ""),
                "expert": group_key.get("expert", ""),
                "working_set_peak_bytes": after.get(
                    "peak_working_set_bytes", ""
                ),
                "committed_virtual_bytes": after.get(
                    "committed_virtual_bytes", ""
                ),
                "system_available_bytes": after.get(
                    "system_available_bytes", ""
                ),
                "page_faults": delta.get("page_faults", ""),
                # These are process-transfer counters, not physical NVMe
                # measurements.  The evidence-availability table records the
                # scope explicitly.
                "storage_read_bytes": delta.get(
                    "process_io_read_bytes", ""
                ),
                "storage_write_bytes": delta.get(
                    "process_io_write_bytes", ""
                ),
                "trace_bytes": "",
                "elapsed_seconds": elapsed,
                "seconds_per_committed_token": (
                    float(elapsed) / token_count
                    if elapsed != "" and token_count
                    else ""
                ),
                "timing_label": usage.get(
                    "timing_label", "low_memory_nvme_experiment_timing"
                ),
            }
        )
        rows.append(common)
    return rows


def _nvme_rows(
    context: _Context, groups: Sequence[_CompletedGroup]
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for group in groups:
        group_key = _mapping(group.payload.get("group"), name="group")
        by_config = _grouped(group.observations, CONFIG_FIELDS)
        raw_usage = group.payload.get("resource_usage")
        usage = raw_usage if isinstance(raw_usage, Mapping) else {}
        delta = usage.get("delta", {}) if isinstance(usage, Mapping) else {}
        unique_config = len(by_config) == 1
        for config, records in sorted(by_config.items()):
            sequence_ids = {
                str(record["sequence_id"]) for record in records
            }
            token_coordinates = {
                (str(record["sequence_id"]), int(record["token_position"]))
                for record in records
            }
            sequence_id = (
                next(iter(sequence_ids))
                if len(sequence_ids) == 1
                else "ALL_IN_GROUP"
            )
            token_position = (
                next(iter(token_coordinates))[1]
                if len(token_coordinates) == 1
                else -1
            )
            row = _common_from_config(context, config)
            row.update(
                {
                    "stage": f"{group.split}_declared_fallback_accounting",
                    "sequence_id": sequence_id,
                    "token_position": token_position,
                    "layer": group_key.get("layer", ""),
                    "projection": group_key.get("projection", ""),
                    "expert": group_key.get("expert", ""),
                    "logical_requested_bytes": sum(
                        int(record["fallback_logical_bytes"])
                        for record in records
                    ),
                    "contiguous_span_bytes": sum(
                        int(record["fallback_contiguous_span_bytes"])
                        for record in records
                    ),
                    "page_rounded_bytes": sum(
                        int(record["fallback_page_rounded_bytes"])
                        for record in records
                    ),
                    # No physical NVMe instrumentation was captured.
                    "observed_read_bytes": "",
                    "observed_write_bytes": "",
                    "page_faults": (
                        delta.get("page_faults", "")
                        if unique_config and isinstance(delta, Mapping)
                        else ""
                    ),
                    "elapsed_seconds": (
                        delta.get("elapsed_seconds", "")
                        if unique_config and isinstance(delta, Mapping)
                        else ""
                    ),
                }
            )
            rows.append(row)
    return rows


def _soundness_rows(
    context: _Context, groups: Sequence[_CompletedGroup]
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    checks = (
        ("cauchy_schwarz_interval", "interval_failures"),
        ("sealed_value_matches_reference", "sealed_failures"),
        ("exact_row_fallback_matches_reference", "fallback_failures"),
        ("tail_radius_monotonic", "tail_monotonicity_failures"),
        ("q8_w0_residual_reconstruction", "reconstruction_failures"),
    )
    for group in groups:
        group_key = _mapping(group.payload.get("group"), name="group")
        for config, records in sorted(
            _grouped(group.observations, CONFIG_FIELDS).items()
        ):
            evaluated = sum(int(record["rows"]) for record in records)
            for check_name, count_name in checks:
                failures = sum(int(record[count_name]) for record in records)
                row = _common_from_config(context, config)
                row.update(
                    {
                        "sequence_id": "ALL_IN_GROUP",
                        "token_position": -1,
                        "context_length": -1,
                        "layer": group_key.get("layer", ""),
                        "expert": group_key.get("expert", ""),
                        "projection": group_key.get("projection", ""),
                        "check_name": check_name,
                        "checks": evaluated,
                        "failures": failures,
                        "status": "pass" if failures == 0 else "fail",
                    }
                )
                rows.append(row)
    return rows


def _failure_rows(
    context: _Context, observations: Sequence[dict[str, Any]]
) -> list[dict[str, object]]:
    columns = (
        "sequence_id",
        "token_position",
        "context_length",
        "layer",
        "expert",
        "projection",
        "selector",
        "row_index",
        "w0_hash",
        "residual_hash",
        "activation_hash",
        "centre",
        "radius",
        "lower_endpoint",
        "upper_endpoint",
        "exact_reference",
        "rounded_reference",
        "sealed_prediction",
        "coefficient_error",
        "residual_tail_error",
        "arithmetic_error",
        "backend_error",
    )
    rows: list[dict[str, object]] = []
    for record in observations:
        failures = record.get("failures", [])
        if not isinstance(failures, list):
            raise PostprocessError("configuration.failures must be a JSON array")
        for raw_failure in failures:
            failure = _mapping(
                raw_failure, name="configuration failure record"
            )
            row = _common_for_record(context, record)
            for name in columns:
                default: object = record.get(name, "")
                row[name] = failure.get(name, default)
            check_name = str(failure.get("check_name", "unknown_check"))
            row["reproduction_path"] = (
                f"{record['result_relative_path']};check={check_name}"
            )
            rows.append(row)
    return rows


def _resume_rows(
    context: _Context, groups: Sequence[_CompletedGroup]
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for group in groups:
        group_key = _mapping(group.payload.get("group"), name="group")
        resource = group.payload.get("resource_usage", {})
        after = (
            resource.get("after", {})
            if isinstance(resource, Mapping)
            else {}
        )
        row = _group_common(context, group)
        row.update(
            {
                "layer": group_key.get("layer", ""),
                "projection": group_key.get("projection", ""),
                "expert": group_key.get("expert", ""),
                "checkpoint_key": group.checkpoint_key,
                "status": "complete",
                "started_utc": group.entry.get("started_utc", ""),
                "completed_utc": group.entry.get("completed_utc", ""),
                "result_sha256": group.result_sha256,
                "peak_memory_bytes": (
                    after.get("peak_working_set_bytes", "")
                    if isinstance(after, Mapping)
                    else ""
                ),
                "attempts": group.entry.get("attempts", 1),
            }
        )
        rows.append(row)
    return rows


def _availability_common(context: _Context) -> dict[str, object]:
    return _common(
        context,
        split="all",
        codec="not_applicable",
        basis_method="not_applicable",
        rank=-1,
        coefficient_precision=-1,
        target_dtype=context.target_dtype,
    )


def _availability_rows(
    context: _Context,
    table_rows: Mapping[str, Sequence[Mapping[str, object]]],
    groups: Sequence[_CompletedGroup],
) -> list[dict[str, object]]:
    sources = ";".join(
        sorted(
            {
                group.checkpoint_path.relative_to(context.run_dir).as_posix()
                for group in groups
            }
        )
    )
    rows: list[dict[str, object]] = []
    for table_name in OUTPUT_TABLES:
        evidence_rows = table_rows[table_name]
        status = "available" if evidence_rows else "available_zero_events"
        reason = f"{len(evidence_rows)} rows derived from completed checkpoints"
        if table_name == "failure_reproductions.csv" and not evidence_rows:
            reason = "soundness audit contains no recorded failure events"
        if table_name == "nvme_io.csv":
            status = "partial"
            reason = (
                "declared logical/contiguous/page-rounded fallback traffic is "
                "available; observed physical NVMe bytes are not measured"
            )
        elif table_name == "resource_usage.csv":
            status = "available_with_scope_limit"
            reason = (
                "resource snapshots and OS process-transfer counters are "
                "available; counters are not physical NVMe measurements"
            )
        elif table_name == "complete_vector_sealing.csv":
            status = "available_with_scope_limit"
            reason = (
                "complete-vector and fallback accounting are available; "
                "ideal_deployable_metadata_gap is unmeasured and left blank"
            )
        elif table_name in {
            "row_sealing_by_rank.csv",
            "error_budget.csv",
        }:
            status = "available_with_scope_limit"
            reason = (
                "counts, means, and extrema are available; pooled quantiles "
                "are left blank when only multiple per-occurrence quantile "
                "summaries, not row-level samples, are stored"
            )
        elif table_name == "layer_rank_requirements.csv":
            reason = (
                f"{len(evidence_rows)} rows; ci95 is the whole-sequence "
                "clustered interval for sealed fraction at the highest "
                "evaluated rank"
            )
        row = _availability_common(context)
        row.update(
            {
                "artifact": table_name,
                "status": status,
                "reason": reason,
                "source": sources,
            }
        )
        rows.append(row)

    gaps = (
        (
            "gate_up_joint_sealing.csv",
            "unavailable",
            "no joint gate/up occurrence result is stored; separate projection "
            "counts are not substituted for a joint event",
        ),
        (
            "down_aggregate_sealing.csv",
            "unavailable",
            "group checkpoints contain per-expert down projections, not the "
            "routed down aggregate",
        ),
        (
            "first_seal_waterfall.csv",
            "unavailable",
            "checkpoints store per-occurrence counts but no lossless per-row "
            "first-seal identity across ranks",
        ),
        (
            "observed_physical_nvme_bytes",
            "unavailable",
            "only OS process-transfer counters were captured; they are not "
            "asserted to be physical NVMe or PCIe traffic",
        ),
        (
            "residency_scenarios_beyond_all_metadata_streamed_cold",
            "unavailable",
            "no warm/cache/resident deployment measurement is present",
        ),
        (
            "plots",
            "unavailable",
            "this postprocessor emits evidence tables only and does not create "
            "plots for unavailable or incomplete measurements",
        ),
        (
            "clustered_confidence_intervals",
            "available",
            f"{BOOTSTRAP_REPLICATES} replicates resample whole sequence IDs "
            f"from per-occurrence counts with seed {context.seed}",
        ),
        (
            "row_index_encodings",
            "available",
            "checkpoint accounting is accepted without expanding either "
            "legacy row_indices lists or lossless half_open_ranges row_ranges",
        ),
    )
    for artifact, status, reason in gaps:
        row = _availability_common(context)
        row.update(
            {
                "artifact": artifact,
                "status": status,
                "reason": reason,
                "source": sources,
            }
        )
        rows.append(row)
    if context.partial_diagnostic:
        for row in rows:
            row["status"] = PARTIAL_DIAGNOSTIC_GRADE
            row["reason"] = (
                f"{row['reason']}; source run was not finalized and this "
                "artifact is diagnostics-only, not efficacy evidence"
            )
    return rows


def _write_availability(
    path: Path, rows: Sequence[Mapping[str, object]]
) -> None:
    expected = set(AVAILABILITY_COLUMNS)
    for index, row in enumerate(rows):
        if set(row) != expected:
            raise PostprocessError(
                f"availability row {index} has wrong columns"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=AVAILABILITY_COLUMNS, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _validate_rows(
    table_rows: Mapping[str, Sequence[Mapping[str, object]]],
) -> None:
    for table_name, rows in table_rows.items():
        expected = set(STUDY_TABLE_SCHEMAS[table_name])
        for index, row in enumerate(rows):
            if set(row) != expected:
                raise PostprocessError(
                    f"{table_name} row {index} columns differ: "
                    f"missing={sorted(expected - set(row))}, "
                    f"extra={sorted(set(row) - expected)}"
                )


def postprocess_run(
    run_dir: str | Path,
    *,
    allow_partial: bool = False,
) -> dict[str, Path]:
    """Post-process completed validation/test checkpoints beneath ``run_dir``.

    The return value maps every emitted CSV filename to its absolute path.
    Source JSON is opened read-only and is never rewritten.
    """

    root = Path(run_dir).resolve()
    finalized = _require_finalized_summary(
        root, allow_partial=allow_partial
    )
    context = _context(root)
    if not finalized:
        context.evidence_grade = PARTIAL_DIAGNOSTIC_GRADE
        context.partial_diagnostic = True
    groups = _completed_groups(context)
    observations = _normalise_groups(context, groups)
    table_rows: dict[str, list[dict[str, object]]] = {
        "row_sealing_by_rank.csv": _row_sealing_rows(
            context, observations
        ),
        "complete_vector_sealing.csv": _complete_vector_rows(
            context, observations
        ),
        "fallback_distribution.csv": _fallback_rows(
            context, observations
        ),
        "error_budget.csv": _error_budget_rows(context, observations),
        "traffic_pareto.csv": _traffic_rows(context, observations),
        "basis_comparison.csv": _basis_comparison_rows(
            context, observations
        ),
        "precision_comparison.csv": _precision_comparison_rows(
            context, observations
        ),
        "layer_rank_requirements.csv": _layer_rank_rows(
            context, observations
        ),
        "hard_layers.csv": _hard_layer_rows(context, observations),
        "hard_experts.csv": _hard_expert_rows(context, observations),
        "domain_generalisation.csv": _domain_generalisation_rows(
            context, observations
        ),
        "expert_balanced_results.csv": _expert_balanced_rows(
            context, observations
        ),
        "resource_usage.csv": _resource_rows(context, groups),
        "nvme_io.csv": _nvme_rows(context, groups),
        "soundness_audit.csv": _soundness_rows(context, groups),
        "failure_reproductions.csv": _failure_rows(
            context, observations
        ),
        "resume_manifest.csv": _resume_rows(context, groups),
    }
    _validate_rows(table_rows)

    tables_dir = context.run_dir / "tables"
    emitted: dict[str, Path] = {}
    for table_name in OUTPUT_TABLES:
        path = tables_dir / table_name
        write_study_rows(path, table_rows[table_name])
        emitted[table_name] = path.resolve()

    availability = _availability_rows(context, table_rows, groups)
    availability_path = tables_dir / "evidence_availability.csv"
    _write_availability(availability_path, availability)
    emitted[availability_path.name] = availability_path.resolve()
    return emitted


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point for ``python -m ...postprocess_screening``."""

    parser = argparse.ArgumentParser(
        description="Post-process completed NVMe screening checkpoints"
    )
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help=(
            "emit diagnostics-only tables from an unfinished run and label "
            "every row diagnostic_partial_non_efficacy"
        ),
    )
    args = parser.parse_args(argv)
    emitted = postprocess_run(
        args.run_dir, allow_partial=args.allow_partial
    )
    for name, path in emitted.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through main().
    raise SystemExit(main())


__all__ = [
    "AVAILABILITY_COLUMNS",
    "BOOTSTRAP_REPLICATES",
    "OUTPUT_TABLES",
    "PARTIAL_DIAGNOSTIC_GRADE",
    "PostprocessError",
    "main",
    "postprocess_run",
]
