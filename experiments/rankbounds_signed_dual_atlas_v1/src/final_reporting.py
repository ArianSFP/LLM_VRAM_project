"""Fail-closed aggregation for the signed-dual-atlas experiment.

This module never reads trace payloads or model tensors.  It consumes only
completed run artifacts already present below ``WORK_DIR/runs``.  Missing
scientific stages are represented by explicit ``NOT_RUN``/``BLOCKED`` rows;
no numeric measurement is imputed.

The output is deliberately rerunnable: late completed runs (for example the
K=8 pilot or the vocabulary-tree pilot) are discovered on the next invocation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from reporting import (
    DEFAULT_BOOTSTRAP_REPLICATES,
    DEFAULT_BOOTSTRAP_SEED,
    PlotMetadata,
    PlotSeries,
    arithmetic_mean,
    clustered_sequence_bootstrap,
    median_statistic,
    render_svg_plot,
)


MODEL_SHA256 = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)
TRACE_MANIFEST_SHA256 = (
    "f154c1ff0f640d6e57559cb1445bd75b7b386d1ccfc24b562b97dac9be2400d0"
)
SOURCE_BRANCH = "agent/rankbounds-affine-certificate-v1"
SOURCE_COMMIT = "34ae6a40dc324236ec9b97fc7a7a88c9338aa351"

IDENTITY_COLUMNS = (
    "run_id",
    "model_sha",
    "trace_sha",
    "split",
    "sequence",
    "token_position",
    "route_signature",
    "candidate",
    "competitor_or_vocabulary_node",
    "expert",
    "evidence_grade",
    "representation",
    "precision_stage",
    "block_size",
    "codebook",
    "atlas_cell",
    "tree_depth",
    "static_database_bytes",
    "runtime_bytes",
    "containment_status",
)

DISCLOSURE_COLUMNS = (
    "record_status",
    "claim_scope",
    "full_vocabulary_status",
    "test_opened_status",
    "source_artifact",
    "reason",
)


@dataclass(frozen=True)
class TableSpec:
    filename: str
    source_names: tuple[str, ...]
    absent_status: str
    absent_reason: str
    evidence_grade: str = "not_applicable"
    representation: str = "not_available"
    claim_scope: str = "none"


REQUIRED_TABLES = (
    TableSpec(
        "baseline_reproduction.csv",
        ("baseline_reproduction.csv", "baseline_metrics.csv"),
        "BLOCKED",
        "Baseline reproduction artifact was not found.",
        "provenance",
        "baseline_recomputation",
    ),
    TableSpec(
        "rmsnorm_cancellation_audit.csv",
        ("rmsnorm_cancellation_audit.csv",),
        "BLOCKED",
        "Continuous folded-head audit was not found.",
        "GRADE_B_nominal_continuous_oracle",
        "continuous_folded_head",
    ),
    TableSpec(
        "output_bias_audit.csv",
        ("output_bias_audit.csv",),
        "BLOCKED",
        "Output-bias audit was not found.",
        "model_graph_audit",
        "output_bias_detection",
    ),
    TableSpec(
        "dual_row_inventory.csv",
        ("dual_row_inventory.csv",),
        "NOT_RUN",
        "No completed genuine dual-row database inventory was found.",
        "GRADE_B_incomplete_vocabulary",
        "signed_dual_rows",
    ),
    TableSpec(
        "dual_row_reference_audit.csv",
        ("dual_row_reference_audit.csv",),
        "NOT_RUN",
        "No completed dual-row high-precision audit was found.",
        "GRADE_B_arithmetic_audit",
        "exact_interval_dual",
    ),
    TableSpec(
        "direct_difference_audit.csv",
        ("direct_difference_audit.csv",),
        "NOT_RUN",
        "No direct-D versus separate-T comparison was found.",
        "GRADE_B_incomplete_vocabulary",
        "direct_D_vs_separate_T",
    ),
    TableSpec(
        "progressive_dual_precision.csv",
        ("progressive_dual_precision.csv",),
        "NOT_RUN",
        "No genuine progressive dual-precision result was found.",
        "GRADE_B_incomplete_vocabulary",
        "progressive_direct_D",
    ),
    TableSpec(
        "dual_precision_first_clear.csv",
        ("dual_precision_first_clear.csv",),
        "NOT_RUN",
        "No first-clear result was found.",
        "GRADE_B_incomplete_vocabulary",
        "progressive_direct_D",
    ),
    TableSpec(
        "dual_storage_projection.csv",
        ("dual_storage_projection.csv",),
        "NOT_RUN",
        "No explicit dual-storage projection was found.",
        "not_empirical_static_projection",
        "storage_projection",
    ),
    TableSpec(
        "activation_codebook_results.csv",
        ("activation_codebook_results.csv",),
        "NOT_RUN",
        "No genuine train-only activation-codebook study was found.",
        "GRADE_B_nominal_activation_geometry",
        "residual_product_vq",
    ),
    TableSpec(
        "activation_residual_results.csv",
        ("activation_residual_results.csv",),
        "NOT_RUN",
        "No activation residual-containment results were found.",
        "GRADE_B_nominal_activation_geometry",
        "residual_product_vq",
    ),
    TableSpec(
        "scalar_lookup_results.csv",
        ("scalar_lookup_results.csv",),
        "NOT_RUN",
        "No completed genuine scalar lookup table study was found.",
        "GRADE_B_incomplete_vocabulary",
        "dual_codeword_scalar_lookup",
    ),
    TableSpec(
        "residual_vq_progression.csv",
        ("residual_vq_progression.csv",),
        "NOT_RUN",
        "No residual-VQ progression result was found.",
        "GRADE_B_nominal_activation_geometry",
        "residual_product_vq",
    ),
    TableSpec(
        "proof_atlas_cells.csv",
        ("proof_atlas_cells.csv",),
        "NOT_RUN",
        "No completed train-only proof-atlas cell build was found.",
        "GRADE_B_incomplete_vocabulary",
        "proof_atlas",
    ),
    TableSpec(
        "proof_atlas_results.csv",
        ("proof_atlas_results.csv",),
        "NOT_RUN",
        "No completed genuine validation proof-atlas result was found.",
        "GRADE_B_incomplete_vocabulary",
        "proof_atlas",
    ),
    TableSpec(
        "proof_atlas_failures.csv",
        ("proof_atlas_failures.csv",),
        "NOT_RUN",
        "No completed proof-atlas failure log was found.",
        "GRADE_B_incomplete_vocabulary",
        "proof_atlas",
    ),
    TableSpec(
        "vocabulary_tree_nodes.csv",
        ("vocabulary_tree_nodes.csv",),
        "NOT_RUN",
        "No completed full-vocabulary tree node build was found.",
        "GRADE_B_incomplete_vocabulary",
        "vocabulary_tree",
    ),
    TableSpec(
        "vocabulary_tree_results.csv",
        ("vocabulary_tree_results.csv",),
        "BLOCKED",
        "No completed full-vocabulary elimination result was found.",
        "GRADE_B_incomplete_vocabulary",
        "vocabulary_tree",
    ),
    TableSpec(
        "vocabulary_tree_page_reads.csv",
        ("vocabulary_tree_page_reads.csv",),
        "NOT_RUN",
        "No measured vocabulary-tree page-read result was found.",
        "GRADE_B_incomplete_vocabulary",
        "vocabulary_tree",
    ),
    TableSpec(
        "surviving_competitors.csv",
        ("surviving_competitors.csv",),
        "NOT_RUN",
        "No vocabulary-tree survivor log was found.",
        "GRADE_B_incomplete_vocabulary",
        "vocabulary_tree",
    ),
    TableSpec(
        "signed_block_tree.csv",
        ("signed_block_tree.csv",),
        "NOT_RUN",
        "Signed block refinement has controlled tests only; no genuine run.",
        "GRADE_B_incomplete_vocabulary",
        "signed_block_refinement",
    ),
    TableSpec(
        "action_policy.csv",
        ("action_policy.csv",),
        "NOT_RUN",
        "No genuine validation action-policy run was found.",
        "GRADE_B_incomplete_vocabulary",
        "action_policy",
    ),
    TableSpec(
        "oracle_action_regret.csv",
        ("oracle_action_regret.csv",),
        "NOT_RUN",
        "No genuine oracle action-regret measurement was found.",
        "GRADE_B_diagnostic",
        "oracle_action_policy",
    ),
    TableSpec(
        "exact_dual_fallback.csv",
        ("exact_dual_fallback.csv",),
        "NOT_RUN",
        "Exact dual fallback has controlled tests only; no genuine fallback log.",
        "GRADE_B_incomplete_vocabulary",
        "exact_dual_fallback",
    ),
    TableSpec(
        "expert_weight_fallback.csv",
        ("expert_weight_fallback.csv",),
        "NOT_RUN",
        "No genuine expert-weight fallback log was found.",
        "GRADE_B_incomplete_vocabulary",
        "expert_weight_fallback",
    ),
    TableSpec(
        "repair_cascade.csv",
        ("repair_cascade.csv",),
        "NOT_RUN",
        "No completed combined genuine repair-cascade run was found.",
        "GRADE_B_incomplete_vocabulary",
        "repair_cascade",
    ),
    TableSpec(
        "dynamic_q8_code_stability.csv",
        ("dynamic_q8_code_stability.csv",),
        "NOT_RUN",
        "Only controlled arithmetic tests exist; genuine Grade-C study not run.",
        "not_Grade_C",
        "dynamic_Q8_code_stability",
    ),
    TableSpec(
        "dynamic_q8_branching.csv",
        ("dynamic_q8_branching.csv",),
        "NOT_RUN",
        "No genuine dynamic-Q8 branching study was run.",
        "not_Grade_C",
        "dynamic_Q8_branching",
    ),
    TableSpec(
        "authoritative_head_results.csv",
        ("authoritative_head_results.csv",),
        "BLOCKED",
        "Grade-C work is not justified without a strong Grade-B2 validation result.",
        "not_Grade_C",
        "authoritative_dynamic_Q8_head",
    ),
    TableSpec(
        "mtp_proof_prefetch.csv",
        ("mtp_proof_prefetch.csv",),
        "NOT_RUN",
        "No suitable genuine MTP proof-page trace study was completed.",
        "not_applicable",
        "mtp_prefetch",
    ),
    TableSpec(
        "storage_accounting.csv",
        ("storage_accounting.csv",),
        "NOT_RUN",
        "No complete storage-accounting projection was found.",
        "not_empirical_static_projection",
        "storage_accounting",
    ),
    TableSpec(
        "database_build_cost.csv",
        ("database_build_cost.csv",),
        "NOT_RUN",
        "No database construction-cost projection was found.",
        "not_empirical_static_projection",
        "database_build_cost",
    ),
    TableSpec(
        "resource_usage.csv",
        ("resource_usage.csv",),
        "NOT_RUN",
        "No dedicated resource sampler was active; summary timings are not a resource trace.",
        "measurement_status",
        "resource_usage",
    ),
    TableSpec(
        "nvme_io.csv",
        ("nvme_io.csv",),
        "NOT_RUN",
        "Observed physical NVMe I/O was not instrumented.",
        "measurement_status",
        "nvme_io",
    ),
    TableSpec(
        "confidence_intervals.csv",
        ("confidence_intervals.csv",),
        "NOT_RUN",
        "No eligible genuine validation metric was available for clustering.",
        "screening_interval",
        "whole_sequence_cluster_bootstrap",
    ),
    TableSpec(
        "validation_selection.csv",
        ("validation_selection.csv",),
        "BLOCKED",
        "No complete-vocabulary validation operating point passed all gates.",
        "selection_audit",
        "validation_gate",
    ),
    TableSpec(
        "frozen_operating_point.csv",
        ("frozen_operating_point.csv",),
        "NOT_RUN",
        "No operating point was frozen; test remains closed.",
        "selection_audit",
        "operating_point_freeze",
    ),
    TableSpec(
        "test_results.csv",
        ("test_results.csv",),
        "NOT_RUN",
        "New-method test payloads remain closed because the validation gate did not pass.",
        "not_applicable",
        "closed_test",
    ),
    TableSpec(
        "soundness_audit.csv",
        ("soundness_audit.csv",),
        "NOT_RUN",
        "No consolidated soundness audit was found.",
        "soundness_audit",
        "cross_run_soundness",
    ),
    TableSpec(
        "failure_reproductions.csv",
        ("failure_reproductions.csv",),
        "NOT_RUN",
        "No genuine containment or false-certificate failure reproduction exists.",
        "failure_audit",
        "failure_reproduction",
    ),
)


REQUIRED_PLOTS = (
    "continuous_folded_head_agreement.svg",
    "exact_dual_margin_versus_authoritative_margin.svg",
    "direct_D_versus_separate_T_error.svg",
    "certification_rate_versus_dual_precision.svg",
    "runtime_bytes_versus_dual_precision.svg",
    "first_certifying_dual_precision_histogram.svg",
    "residual_radius_versus_precision.svg",
    "certification_versus_codebook_depth.svg",
    "activation_residual_versus_codebook_stage.svg",
    "scalar_lookup_bytes_versus_clearance.svg",
    "proof_atlas_coverage_versus_atlas_size.svg",
    "proof_atlas_cell_radius_distribution.svg",
    "immediate_atlas_certification_rate.svg",
    "vocabulary_nodes_visited_distribution.svg",
    "full_vocabulary_pages_per_token.svg",
    "surviving_competitors_by_tree_level.svg",
    "signed_blocks_refined_versus_clearance.svg",
    "adaptive_action_sequence_distribution.svg",
    "exact_dual_fallback_rate.svg",
    "expert_weight_fallback_rate.svg",
    "cascade_stage_waterfall.svg",
    "continuous_versus_authoritative_dynamic_q8_results.svg",
    "dynamic_q8_ambiguous_block_count.svg",
    "storage_size_versus_runtime_pages.svg",
    "certification_rate_versus_runtime_bytes.svg",
    "certificate_latency_versus_cpu_exact_verification.svg",
    "traffic_pareto_frontier.svg",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _atomic_temporary_path(path: Path) -> Path:
    """Return a short deterministic sibling path for atomic replacement.

    Keeping the temporary filename independent of the (potentially long)
    destination name avoids crossing the legacy Windows 260-character path
    limit while retaining same-directory ``os.replace`` semantics.
    """

    name_hash = hashlib.sha256(path.name.encode("utf-8")).hexdigest()[:16]
    return path.parent / f".tmp-{name_hash}"


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _atomic_temporary_path(path)
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, path)


def _write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _atomic_temporary_path(path)
    temporary.write_text(value, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return [{str(key): "" if value is None else str(value) for key, value in row.items()} for row in reader]


_VALIDATION_METADATA_CACHE: dict[
    str, dict[tuple[str, int], dict[str, str]]
] = {}


def _validation_token_metadata(
    work_dir: Path,
) -> dict[tuple[str, int], dict[str, str]]:
    """Return canonical genuine validation identity fields.

    Static vocabulary-tree page/survivor tables key rows by ``token_key`` but
    intentionally avoid duplicating route and trace fields.  Consolidated
    deliverables must still identify those fields, so join them from the
    authenticated combined-cascade token table.
    """

    cache_key = str(work_dir)
    cached = _VALIDATION_METADATA_CACHE.get(cache_key)
    if cached is not None:
        return cached
    path = (
        work_dir
        / "runs"
        / "combined_cascade"
        / "tables"
        / "repair_cascade.csv"
    )
    metadata: dict[tuple[str, int], dict[str, str]] = {}
    if path.is_file():
        for row in _read_csv(path):
            if row.get("split") != "validation":
                continue
            try:
                key = (str(row["sequence"]), int(row["token_position"]))
            except (KeyError, TypeError, ValueError):
                continue
            metadata[key] = {
                "trace_sha": str(row.get("trace_sha", TRACE_MANIFEST_SHA256)),
                "route_signature": str(
                    row.get("route_signature", "not_available")
                ),
                "candidate": str(row.get("candidate", "-1")),
            }
    _VALIDATION_METADATA_CACHE[cache_key] = metadata
    return metadata


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write headerless empty CSV: {path}")
    fields: list[str] = list(IDENTITY_COLUMNS + DISCLOSURE_COLUMNS)
    extra = sorted({str(key) for row in rows for key in row} - set(fields))
    fields.extend(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _atomic_temporary_path(path)
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
    os.replace(temporary, path)


def _first(row: Mapping[str, Any], names: Sequence[str], default: str) -> str:
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip() != "":
            return str(value)
    return default


def _normalise_row(
    row: Mapping[str, Any],
    *,
    spec: TableSpec,
    source: Path,
    work_dir: Path,
) -> dict[str, Any]:
    raw = {str(key): value for key, value in row.items()}
    relative = source.relative_to(work_dir).as_posix()
    source_run = source.parents[1].name if source.parent.name == "tables" else "unknown"
    token_key = str(raw.get("token_key", "")).strip()
    token_parts = token_key.split("/") if token_key else []
    token_key_valid = (
        len(token_parts) == 3
        and token_parts[0] in {"train", "validation", "test"}
    )
    raw_split = _first(raw, ("split",), "")
    raw_sequence = _first(raw, ("sequence", "sequence_id"), "")
    raw_position = _first(raw, ("token_position",), "")
    if token_key_valid:
        if raw_split in {"", "aggregate"}:
            raw_split = token_parts[0]
        if raw_sequence in {"", "aggregate"}:
            raw_sequence = token_parts[1]
        if raw_position in {"", "-1"}:
            raw_position = str(int(token_parts[2]))
    joined_metadata: Mapping[str, str] = {}
    if raw_split == "validation" and raw_sequence and raw_position:
        try:
            joined_metadata = _validation_token_metadata(work_dir).get(
                (raw_sequence, int(raw_position)), {}
            )
        except ValueError:
            joined_metadata = {}
    default_static_bytes = (
        "48529408" if source_run == "vocabulary_tree" else "not_measured"
    )
    runtime_default = "not_measured"
    logical_pages = _first(
        raw, ("logical_pages_4k", "total_logical_pages_4k"), ""
    )
    if logical_pages:
        try:
            runtime_default = str(int(logical_pages) * 4096)
        except ValueError:
            runtime_default = "not_measured"
    if (
        source_run == "vocabulary_tree"
        and source.name == "surviving_competitors.csv"
    ):
        runtime_default = "accounted_in_parent_token_tree_page_total"
    default_containment = "not_evaluated"
    if source_run == "vocabulary_tree":
        if source.name == "surviving_competitors.csv":
            default_containment = "contained_survivor_upper_bound"
        elif source.name == "vocabulary_tree_results.csv":
            default_containment = "contained_but_unresolved"
        else:
            default_containment = "authenticated_tree_metadata"
    containment = _first(
        raw,
        ("containment_status", "containment_result", "status"),
        default_containment,
    )
    source_status = _first(raw, ("record_status", "status"), "MEASURED")
    if "projection" in spec.evidence_grade.lower():
        source_status = _first(raw, ("record_status", "status"), "PROJECTION")
    result: dict[str, Any] = {
        # The source directory is the canonical run identity.  Several
        # historical pilot tables used the generic value ``dual_pilot`` in
        # every file, which would otherwise collapse smoke/K8/K128 runs.
        "run_id": source_run,
        "model_sha": _first(raw, ("model_sha", "model_sha256"), MODEL_SHA256),
        "trace_sha": _first(
            raw,
            ("trace_sha", "trace_payload_sha256", "trace_manifest_sha256"),
            str(joined_metadata.get("trace_sha", TRACE_MANIFEST_SHA256)),
        ),
        "split": raw_split or "aggregate",
        "sequence": raw_sequence or "aggregate",
        "token_position": raw_position or "-1",
        "route_signature": _first(
            raw,
            ("route_signature", "selected_experts"),
            str(joined_metadata.get("route_signature", "not_applicable")),
        ),
        "candidate": _first(
            raw,
            (
                "candidate",
                "candidate_id",
                "full_rmsnorm_head_argmax",
                "folded_head_argmax",
            ),
            str(joined_metadata.get("candidate", "-1")),
        ),
        "competitor_or_vocabulary_node": _first(
            raw,
            (
                "competitor_or_vocabulary_node",
                "competitor_or_node",
                "competitor",
                "node_id",
                "leaf_node_id",
            ),
            "not_applicable",
        ),
        "expert": _first(raw, ("expert",), "not_applicable"),
        "evidence_grade": _first(
            raw, ("evidence_grade",), spec.evidence_grade
        ),
        "representation": _first(
            raw, ("representation",), spec.representation
        ),
        "precision_stage": _first(
            raw, ("precision_stage", "precision"), "not_applicable"
        ),
        "block_size": _first(raw, ("block_size",), "not_applicable"),
        "codebook": _first(raw, ("codebook",), "not_applicable"),
        "atlas_cell": _first(raw, ("atlas_cell",), "not_applicable"),
        "tree_depth": _first(raw, ("tree_depth", "depth", "level"), "-1"),
        "static_database_bytes": _first(
            raw,
            ("static_database_bytes", "database_static_bytes"),
            default_static_bytes,
        ),
        "runtime_bytes": _first(
            raw, ("runtime_bytes", "logical_bytes"), runtime_default
        ),
        "containment_status": containment,
        "record_status": source_status,
        "claim_scope": _first(raw, ("claim_scope",), spec.claim_scope),
        "full_vocabulary_status": _first(
            raw,
            (
                "full_vocabulary_status",
                "full_vocabulary_elimination_status",
            ),
            "not_established",
        ),
        "test_opened_status": _first(
            raw,
            ("test_opened_status", "test_opened", "test_shard_opened"),
            "false",
        ),
        "source_artifact": relative,
        "reason": _first(raw, ("reason",), ""),
    }
    declared_run_id = _first(raw, ("run_id",), source_run)
    if declared_run_id != source_run:
        result["source_declared_run_id"] = declared_run_id
    for key, value in raw.items():
        if key not in result:
            result[key] = value
    return result


def _placeholder(spec: TableSpec) -> dict[str, Any]:
    return {
        "run_id": "final_report",
        "model_sha": MODEL_SHA256,
        "trace_sha": TRACE_MANIFEST_SHA256,
        "split": "not_evaluated",
        "sequence": "not_evaluated",
        "token_position": "-1",
        "route_signature": "not_applicable",
        "candidate": "-1",
        "competitor_or_vocabulary_node": "not_applicable",
        "expert": "not_applicable",
        "evidence_grade": spec.evidence_grade,
        "representation": spec.representation,
        "precision_stage": "not_applicable",
        "block_size": "not_applicable",
        "codebook": "not_applicable",
        "atlas_cell": "not_applicable",
        "tree_depth": "-1",
        "static_database_bytes": "not_measured",
        "runtime_bytes": "not_measured",
        "containment_status": "not_evaluated",
        "record_status": spec.absent_status,
        "claim_scope": spec.claim_scope,
        "full_vocabulary_status": "not_established",
        "test_opened_status": "false",
        "source_artifact": "none",
        "reason": spec.absent_reason,
    }


def _source_tables(work_dir: Path, spec: TableSpec, run_id: str) -> list[Path]:
    run_root = work_dir / "runs"
    candidates: list[Path] = []
    for name in spec.source_names:
        for path in run_root.glob(f"*/tables/{name}"):
            source_run = path.parents[1]
            if source_run.name == run_id:
                continue
            summary_path = source_run / "summary.json"
            if not path.is_file() or not summary_path.is_file():
                continue
            try:
                summary = _json(summary_path)
            except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
                continue
            status = str(summary.get("status", "")).strip().lower()
            if status in {"", "in_progress", "running", "not_available"}:
                continue
            opened = _bool(
                summary.get(
                    "new_method_test_opened",
                    summary.get("test_opened", False),
                )
            )
            if opened is True:
                raise RuntimeError(
                    f"refusing source table from a run claiming test opened: "
                    f"{source_run.name}"
                )
            candidates.append(path)
    return sorted(set(candidates), key=lambda path: path.as_posix().lower())


def _aggregate_required_tables(
    work_dir: Path, run_dir: Path, run_id: str
) -> dict[str, dict[str, Any]]:
    statuses: dict[str, dict[str, Any]] = {}
    for spec in REQUIRED_TABLES:
        sources = _source_tables(work_dir, spec, run_id)
        rows: list[dict[str, Any]] = []
        errors: list[str] = []
        for source in sources:
            try:
                raw_rows = _read_csv(source)
            except (OSError, UnicodeError, csv.Error, ValueError) as error:
                errors.append(
                    f"{source.relative_to(work_dir).as_posix()}: "
                    f"{error.__class__.__name__}"
                )
                continue
            rows.extend(
                _normalise_row(
                    row, spec=spec, source=source, work_dir=work_dir
                )
                for row in raw_rows
            )
        if not rows:
            row = _placeholder(spec)
            if errors:
                row["record_status"] = "BLOCKED"
                row["reason"] = (
                    "Existing source table could not be parsed: " + "; ".join(errors)
                )
            rows = [row]
        output = run_dir / "tables" / spec.filename
        _write_csv(output, rows)
        measured = sum(
            str(row.get("record_status", "")).upper()
            not in {"NOT_RUN", "BLOCKED", "NOT_MEASURED"}
            for row in rows
        )
        statuses[spec.filename] = {
            "rows": len(rows),
            "source_files": [
                path.relative_to(work_dir).as_posix() for path in sources
            ],
            "parse_errors": errors,
            "status": (
                "AVAILABLE"
                if measured > 0
                else str(rows[0].get("record_status", spec.absent_status)).upper()
            ),
            "sha256": _sha256(output),
        }
    return statuses


def _bool(value: Any) -> bool | None:
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "pass", "passed"}:
        return True
    if text in {"false", "0", "no", "fail", "failed"}:
        return False
    return None


def _float(value: Any) -> float | None:
    try:
        result = float(str(value))
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _load_output_table(run_dir: Path, name: str) -> list[dict[str, str]]:
    path = run_dir / "tables" / name
    if not path.is_file():
        return []
    return _read_csv(path)


def _canonical_ci_row(
    *,
    metric: str,
    status: str,
    reason: str,
    point: Any = "",
    lower: Any = "",
    upper: Any = "",
    sequences: Any = "",
    observations: Any = "",
    statistic: str = "",
    evidence_grade: str = "screening_interval",
    split: str = "validation",
    source: str = "none",
) -> dict[str, Any]:
    spec = next(item for item in REQUIRED_TABLES if item.filename == "confidence_intervals.csv")
    row = _placeholder(spec)
    row.update(
        {
            "record_status": status,
            "reason": reason,
            "metric": metric,
            "point_estimate": point,
            "lower_95": lower,
            "upper_95": upper,
            "confidence": 0.95 if point != "" else "",
            "replicates": DEFAULT_BOOTSTRAP_REPLICATES if point != "" else "",
            "seed": DEFAULT_BOOTSTRAP_SEED if point != "" else "",
            "sequence_count": sequences,
            "observation_count": observations,
            "statistic": statistic,
            "method": (
                "whole_sequence_cluster_bootstrap_percentile"
                if point != ""
                else "not_computed"
            ),
            "evidence_grade": evidence_grade,
            "split": split,
            "source_artifact": source,
        }
    )
    return row


def _build_confidence_intervals(work_dir: Path, run_dir: Path) -> dict[str, Any]:
    """Generate only intervals supported by genuine validation rows."""

    rows: list[dict[str, Any]] = []
    folded = work_dir / "runs" / "folded_head" / "tables" / "rmsnorm_cancellation_audit.csv"
    if folded.is_file():
        records = [
            row for row in _read_csv(folded) if row.get("split") == "validation"
        ]
        values: list[float] = []
        sequence_ids: list[str] = []
        for row in records:
            left = row.get("high2_centered_shadow_argmax")
            right = row.get("full_rmsnorm_head_argmax")
            if left not in {None, ""} and right not in {None, ""}:
                values.append(float(left == right))
                sequence_ids.append(str(row.get("sequence_id", "unknown")))
        if values:
            ci = clustered_sequence_bootstrap(
                values,
                sequence_ids,
                metric="candidate_agreement_shadow_vs_continuous",
                statistic=arithmetic_mean,
                statistic_name="mean_rate",
            )
            rows.append(
                _canonical_ci_row(
                    metric=ci.metric,
                    status="MEASURED",
                    reason=(
                        "Grade-A-style candidate agreement diagnostic; not a "
                        "token certificate."
                    ),
                    point=ci.point_estimate,
                    lower=ci.lower_95,
                    upper=ci.upper_95,
                    sequences=ci.sequence_count,
                    observations=ci.observation_count,
                    statistic=ci.statistic_name,
                    evidence_grade="GRADE_A_empirical_shadow_agreement",
                    source=folded.relative_to(work_dir).as_posix(),
                )
            )

    # Use exactly one selected 32-token operating-point table.  Aggregating
    # every pilot table would duplicate tokens across smoke, K=2, K=8, and
    # one-token K=128 runs and would invalidate sequence-clustered intervals.
    cascade_path = (
        work_dir
        / "runs"
        / "combined_cascade"
        / "tables"
        / "repair_cascade.csv"
    )
    cascade_records = (
        [
            row
            for row in _read_csv(cascade_path)
            if row.get("split") == "validation"
        ]
        if cascade_path.is_file()
        else []
    )
    cascade_specs = (
        (
            "top_two_continuous_clearance",
            "top2_continuous_clear",
            arithmetic_mean,
            "mean_rate",
            "GRADE_B_contained_incomplete_vocabulary",
            "Top-two continuous clearance; the vocabulary remains unresolved.",
        ),
        (
            "full_vocabulary_continuous_certification",
            "tree_full_vocabulary_certificate",
            arithmetic_mean,
            "mean_rate",
            "GRADE_B_contained_full_vocab_search_incomplete",
            "Full-vocabulary Grade-B2 certificate indicator from the sound tree search.",
        ),
        (
            "exact_dual_fallback",
            "exact_D_fallback",
            arithmetic_mean,
            "mean_rate",
            "GRADE_B_contained_incomplete_vocabulary",
            "Exact-D call rate in the selected fail-closed validation cascade.",
        ),
        (
            "expert_weight_fallback",
            "expert_weight_fallback_required",
            arithmetic_mean,
            "mean_rate",
            "GRADE_B_contained_incomplete_vocabulary",
            "Required expert-weight fallback rate; the fallback was not executed.",
        ),
        (
            "bytes_per_token",
            "runtime_bytes",
            median_statistic,
            "median",
            "measurement_status",
            "Logical proof payload in the selected full-vocabulary cascade.",
        ),
        (
            "pages_per_token",
            "logical_pages_4k",
            median_statistic,
            "median",
            "measurement_status",
            "Logical 4-KiB pages in the selected full-vocabulary cascade.",
        ),
        (
            "first_certifying_stage",
            "precision_stage",
            median_statistic,
            "median",
            "GRADE_B_contained_incomplete_vocabulary",
            "Conditional first-clearing direct-D bit stage; unresolved candidate rows are omitted.",
        ),
    )
    for (
        metric,
        field,
        statistic,
        statistic_name,
        grade,
        reason,
    ) in cascade_specs:
        observations: list[float] = []
        sequences: list[str] = []
        for row in cascade_records:
            boolean = _bool(row.get(field))
            value = float(boolean) if boolean is not None else _float(row.get(field))
            if value is None:
                continue
            observations.append(value)
            sequences.append(str(row.get("sequence", "unknown")))
        if observations:
            ci = clustered_sequence_bootstrap(
                observations,
                sequences,
                metric=metric,
                statistic=statistic,
                statistic_name=statistic_name,
            )
            ci_row = _canonical_ci_row(
                metric=metric,
                status="MEASURED",
                reason=reason,
                point=ci.point_estimate,
                lower=ci.lower_95,
                upper=ci.upper_95,
                sequences=ci.sequence_count,
                observations=ci.observation_count,
                statistic=ci.statistic_name,
                evidence_grade=grade,
                source=cascade_path.relative_to(work_dir).as_posix(),
            )
            if metric == "full_vocabulary_continuous_certification":
                ci_row["full_vocabulary_status"] = (
                    "sound_search_completed_zero_certificates"
                )
            rows.append(ci_row)
        else:
            rows.append(
                _canonical_ci_row(
                    metric=metric,
                    status="BLOCKED",
                    reason="Selected combined-cascade validation rows were unavailable.",
                )
            )

    atlas_path = (
        work_dir
        / "runs"
        / "proof_atlas"
        / "tables"
        / "proof_atlas_results.csv"
    )
    atlas_records = (
        [
            row
            for row in _read_csv(atlas_path)
            if row.get("split") == "validation"
        ]
        if atlas_path.is_file()
        else []
    )
    atlas_values: list[float] = []
    atlas_sequences: list[str] = []
    for row in atlas_records:
        value = _bool(row.get("retrieval_hit"))
        if value is None:
            continue
        atlas_values.append(float(value))
        atlas_sequences.append(str(row.get("sequence", "unknown")))
    if atlas_values:
        ci = clustered_sequence_bootstrap(
            atlas_values,
            atlas_sequences,
            metric="atlas_hit_rate",
            statistic=arithmetic_mean,
            statistic_name="mean_rate",
        )
        rows.append(
            _canonical_ci_row(
                metric=ci.metric,
                status="MEASURED_INCOMPLETE_VOCABULARY",
                reason=(
                    "Exact-route train-only atlas retrieval hit rate; every "
                    "wrong proposal was rejected fail-closed."
                ),
                point=ci.point_estimate,
                lower=ci.lower_95,
                upper=ci.upper_95,
                sequences=ci.sequence_count,
                observations=ci.observation_count,
                statistic=ci.statistic_name,
                evidence_grade="GRADE_B_contained_topk_atlas_incomplete_vocabulary",
                source=atlas_path.relative_to(work_dir).as_posix(),
            )
        )
    else:
        rows.append(
            _canonical_ci_row(
                metric="atlas_hit_rate",
                status="NOT_RUN",
                reason="No genuine validation proof-atlas rows were available.",
            )
        )

    path = run_dir / "tables" / "confidence_intervals.csv"
    _write_csv(path, rows)
    return {
        "rows": len(rows),
        "status": (
            "AVAILABLE"
            if any(str(row["record_status"]).startswith("MEASURED") for row in rows)
            else "BLOCKED"
        ),
        "sha256": _sha256(path),
    }


def _build_soundness_audit(work_dir: Path, run_dir: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    spec = next(item for item in REQUIRED_TABLES if item.filename == "soundness_audit.csv")
    for summary_path in sorted(
        (work_dir / "runs").glob("*/summary.json"),
        key=lambda path: path.as_posix().lower(),
    ):
        if summary_path.parents[0].name == run_dir.name:
            continue
        try:
            summary = _json(summary_path)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
            continue
        soundness = summary.get("soundness")
        failures: dict[str, Any] = {}
        if isinstance(soundness, dict):
            for key, value in soundness.items():
                if "failure" in str(key).lower() and isinstance(
                    value, (int, float)
                ):
                    failures[str(key)] = value
        for key in (
            "containment_failures",
            "containment_failure_count",
            "false_certificates",
            "false_certificate_count",
        ):
            value = summary.get(key)
            if isinstance(value, (int, float)):
                failures[key] = value
        if not failures:
            continue
        for metric, value in sorted(failures.items()):
            row = _placeholder(spec)
            row.update(
                {
                    "run_id": str(summary.get("run_id", summary_path.parent.name)),
                    "record_status": "MEASURED",
                    "containment_status": (
                        "pass_zero_failures" if float(value) == 0.0 else "FAILURE"
                    ),
                    "metric": metric,
                    "failure_count": value,
                    "source_artifact": summary_path.relative_to(work_dir).as_posix(),
                    "reason": "Reported by the completed run summary.",
                    "evidence_grade": str(
                        summary.get("evidence_grade", "soundness_audit")
                    ),
                    "claim_scope": str(
                        summary.get("claim_scope", summary.get("certificate_scope", "run_scope_only"))
                    ),
                    "test_opened_status": str(
                        summary.get(
                            "new_method_test_opened",
                            summary.get("test_opened", False),
                        )
                    ).lower(),
                }
            )
            rows.append(row)
    if not rows:
        rows = [_placeholder(spec)]
    path = run_dir / "tables" / "soundness_audit.csv"
    _write_csv(path, rows)
    return {
        "rows": len(rows),
        "status": (
            "AVAILABLE"
            if any(row["record_status"] == "MEASURED" for row in rows)
            else "NOT_RUN"
        ),
        "sha256": _sha256(path),
    }


def _status_svg(
    *,
    title: str,
    status: str,
    reason: str,
    metadata: PlotMetadata,
) -> str:
    width, height = 960, 560
    lines = metadata.visible_lines()
    output = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}" role="img">'
        ),
        f"<title>{escape(title)}</title>",
        "<style>"
        "text{font-family:Segoe UI,Arial,sans-serif;fill:#17212b}"
        ".meta{font-size:12px}.status{font-size:30px;font-weight:700}"
        ".reason{font-size:15px}"
        "</style>",
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        (
            f'<text x="{width / 2}" y="46" text-anchor="middle" '
            f'font-size="20" font-weight="700">{escape(title)}</text>'
        ),
        f"<metadata>{escape(' | '.join(lines))}</metadata>",
        (
            f'<rect x="80" y="90" width="800" height="120" rx="8" '
            f'fill="#f3f5f7" stroke="#6b7785"/>'
        ),
        (
            f'<text class="status" x="{width / 2}" y="140" '
            f'text-anchor="middle">{escape(status)}</text>'
        ),
        (
            f'<text class="reason" x="{width / 2}" y="180" '
            f'text-anchor="middle">{escape(reason)}</text>'
        ),
    ]
    for index, line in enumerate(lines):
        output.append(
            f'<text class="meta" x="90" y="{260 + 28 * index}">'
            f"{escape(line)}</text>"
        )
    output.append("</svg>")
    return "\n".join(output) + "\n"


def _default_metadata(
    *,
    split: str = "not_evaluated",
    grade: str = "not_applicable",
    count: int = 0,
    candidate: str = "not_evaluated",
    representation: str = "not_available",
    precision: str = "not_applicable",
    full_vocab: str = "not_established",
) -> PlotMetadata:
    return PlotMetadata(
        split=split,
        evidence_grade=grade,
        sample_count=count,
        candidate_source=candidate,
        representation=representation,
        precision=precision,
        full_vocabulary_status=full_vocab,
        static_storage_assumption="unconstrained static NVMe; runtime traffic primary",
        test_opened_status="closed",
    )


def _actual_plot(
    run_dir: Path, filename: str
) -> tuple[str, str] | None:
    """Return ``(svg, scientific_status)`` when genuine rows support a plot."""

    if filename == "continuous_folded_head_agreement.svg":
        rows = [
            row
            for row in _load_output_table(run_dir, "rmsnorm_cancellation_audit.csv")
            if str(row.get("record_status", "")).upper()
            not in {"NOT_RUN", "BLOCKED"}
        ]
        values = [
            1.0
            if _bool(row.get("argmax_match")) is True
            else 0.0
            for row in rows
            if _bool(row.get("argmax_match")) is not None
        ]
        if values:
            svg = render_svg_plot(
                title="Continuous folded-head argmax agreement",
                x_label="genuine train/validation token index",
                y_label="argmax match (1=yes)",
                series=(
                    PlotSeries(
                        "full RMSNorm head vs folded head",
                        np.arange(len(values), dtype=np.float64),
                        np.asarray(values, dtype=np.float64),
                    ),
                ),
                metadata=_default_metadata(
                    split="train+validation",
                    grade="GRADE_B nominal continuous oracle",
                    count=len(values),
                    candidate="continuous full-vocabulary argmax",
                    representation="g_j^T h folded head",
                    precision="binary64 diagnostic",
                    full_vocab="nominal full-vocabulary scan; not Grade B2",
                ),
            )
            return svg, "MEASURED"

    if filename == "direct_D_versus_separate_T_error.svg":
        rows = [
            row
            for row in _load_output_table(run_dir, "direct_difference_audit.csv")
            if str(row.get("record_status", "")).upper()
            not in {"NOT_RUN", "BLOCKED"}
            and "runs/dual_pilot_k8/" in str(row.get("source_artifact", ""))
        ]
        values = [
            value
            for row in rows
            if (value := _float(row.get("direct_to_separate_4bit_radius_ratio")))
            is not None
        ]
        if values:
            svg = render_svg_plot(
                title="Direct-D versus separately encoded T radius",
                x_label="expert/pair audit row",
                y_label="direct-D / separate-T 4-bit radius",
                series=(
                    PlotSeries(
                        "contained radius ratio",
                        np.arange(len(values), dtype=np.float64),
                        np.asarray(values),
                        mode="points",
                    ),
                ),
                metadata=_default_metadata(
                    split="train+validation pilot rows",
                    grade="GRADE_B contained pairs; incomplete vocabulary",
                    count=len(values),
                    candidate="shadow rank-0",
                    representation="direct D versus separate T",
                    precision="4 bits",
                    full_vocab="not covered",
                ),
            )
            return svg, "MEASURED_INCOMPLETE_VOCABULARY"

    progressive = [
        row
        for row in _load_output_table(run_dir, "progressive_dual_precision.csv")
        if str(row.get("record_status", "")).upper()
        not in {"NOT_RUN", "BLOCKED"}
        and "runs/dual_pilot_k8/" in str(row.get("source_artifact", ""))
    ]
    if filename in {
        "certification_rate_versus_dual_precision.svg",
        "runtime_bytes_versus_dual_precision.svg",
        "residual_radius_versus_precision.svg",
        "certification_rate_versus_runtime_bytes.svg",
    } and progressive:
        grouped: dict[float, list[dict[str, str]]] = {}
        for row in progressive:
            precision = _float(row.get("precision_stage"))
            if precision is not None:
                grouped.setdefault(precision, []).append(row)
        x = np.asarray(sorted(grouped), dtype=np.float64)
        if x.size:
            if filename == "certification_rate_versus_dual_precision.svg":
                y = np.asarray(
                    [
                        np.mean(
                            [
                                float(_bool(row.get("pair_clear")) is True)
                                for row in grouped[value]
                            ]
                        )
                        for value in x
                    ]
                )
                title, xlabel, ylabel = (
                    "Top-K pair clearance versus dual precision",
                    "dual precision bits",
                    "contained pair-clear rate",
                )
            elif filename == "runtime_bytes_versus_dual_precision.svg":
                y = np.asarray(
                    [
                        np.median(
                            [
                                parsed
                                for row in grouped[value]
                                if (parsed := _float(row.get("runtime_bytes")))
                                is not None
                            ]
                        )
                        for value in x
                    ]
                )
                title, xlabel, ylabel = (
                    "Runtime logical bytes versus dual precision",
                    "dual precision bits",
                    "median logical bytes per pair row",
                )
            elif filename == "residual_radius_versus_precision.svg":
                y = np.asarray(
                    [
                        np.median(
                            [
                                parsed
                                for row in grouped[value]
                                if (parsed := _float(row.get("stage_radius")))
                                is not None
                            ]
                        )
                        for value in x
                    ]
                )
                title, xlabel, ylabel = (
                    "Certified residual radius versus dual precision",
                    "dual precision bits",
                    "median certified pair radius",
                )
            else:
                pairs = [
                    (
                        _float(row.get("runtime_bytes")),
                        float(_bool(row.get("pair_clear")) is True),
                    )
                    for row in progressive
                ]
                pairs = [(a, b) for a, b in pairs if a is not None]
                if not pairs:
                    return None
                x = np.asarray([pair[0] for pair in pairs], dtype=np.float64)
                y = np.asarray([pair[1] for pair in pairs], dtype=np.float64)
                title, xlabel, ylabel = (
                    "Top-K pair clearance versus runtime bytes",
                    "logical runtime bytes",
                    "pair clear (1=yes)",
                )
            if np.all(np.isfinite(y)):
                return (
                    render_svg_plot(
                        title=title,
                        x_label=xlabel,
                        y_label=ylabel,
                        series=(PlotSeries("contained top-K pairs", x, y),),
                        metadata=_default_metadata(
                            split="available train+validation pilot rows",
                            grade="GRADE_B contained pairs; incomplete vocabulary",
                            count=len(progressive),
                            candidate="shadow rank-0",
                            representation="nested power-of-two direct D",
                            precision="4,6,8,10,12,16,24,32 bits",
                            full_vocab="not covered",
                        ),
                    ),
                    "MEASURED_INCOMPLETE_VOCABULARY",
                )

    if filename == "first_certifying_dual_precision_histogram.svg":
        rows = [
            row
            for row in _load_output_table(run_dir, "dual_precision_first_clear.csv")
            if str(row.get("record_status", "")).upper()
            not in {"NOT_RUN", "BLOCKED"}
            and "runs/dual_pilot_k8/" in str(row.get("source_artifact", ""))
        ]
        stages = [
            value
            for row in rows
            if (value := _float(row.get("precision_stage"))) is not None
        ]
        if stages:
            counts = Counter(stages)
            x = np.asarray(sorted(counts), dtype=np.float64)
            y = np.asarray([counts[value] for value in x], dtype=np.float64)
            return (
                render_svg_plot(
                    title="First-clearing dual precision histogram",
                    x_label="first dual precision bits",
                    y_label="token count",
                    series=(PlotSeries("top-K first clear", x, y, mode="points"),),
                    metadata=_default_metadata(
                        split="available train+validation pilot rows",
                        grade="GRADE_B contained pairs; incomplete vocabulary",
                        count=len(stages),
                        candidate="shadow rank-0",
                        representation="nested direct D",
                        precision="first successful stage",
                        full_vocab="not covered",
                    ),
                ),
                "MEASURED_INCOMPLETE_VOCABULARY",
            )

    if filename == "activation_residual_versus_codebook_stage.svg":
        rows = [
            row
            for row in _load_output_table(run_dir, "residual_vq_progression.csv")
            if str(row.get("record_status", "")).upper()
            not in {"NOT_RUN", "BLOCKED"}
        ]
        grouped: dict[float, list[float]] = {}
        for row in rows:
            stage = _float(row.get("rvq_depth"))
            residual = _float(row.get("median_residual_l2_upper"))
            if stage is not None and residual is not None:
                grouped.setdefault(stage, []).append(residual)
        if grouped:
            x = np.asarray(sorted(grouped), dtype=np.float64)
            y = np.asarray([np.median(grouped[value]) for value in x])
            return (
                render_svg_plot(
                    title="Activation residual versus codebook stage",
                    x_label="residual-VQ stages",
                    y_label="median contained residual L2 upper bound",
                    series=(PlotSeries("all trained codebooks", x, y),),
                    metadata=_default_metadata(
                        split="validation",
                        grade="GRADE_B nominal activation geometry",
                        count=len(rows),
                        candidate="not used",
                        representation="train-only residual product VQ",
                        precision="binary64 codewords plus interval residual",
                        full_vocab="no token proof evaluated",
                    ),
                ),
                "MEASURED_RECONSTRUCTION_ONLY",
            )

    scalar_rows = [
        row
        for row in _load_output_table(run_dir, "scalar_lookup_results.csv")
        if row.get("split") == "validation"
        and str(row.get("record_status", "")).upper()
        not in {"NOT_RUN", "BLOCKED"}
    ]
    if filename in {
        "certification_versus_codebook_depth.svg",
        "scalar_lookup_bytes_versus_clearance.svg",
    } and scalar_rows:
        grouped_scalar: dict[tuple[str, float], list[dict[str, str]]] = {}
        for row in scalar_rows:
            depth = _float(row.get("precision_stage"))
            codebook = str(row.get("codebook", "unknown"))
            if depth is not None:
                grouped_scalar.setdefault((codebook, depth), []).append(row)
        series: list[PlotSeries] = []
        if filename == "certification_versus_codebook_depth.svg":
            for codebook in sorted({key[0] for key in grouped_scalar}):
                depths = sorted(
                    depth
                    for candidate, depth in grouped_scalar
                    if candidate == codebook
                )
                rates = [
                    np.mean(
                        [
                            float(_bool(row.get("pair_clear")) is True)
                            for row in grouped_scalar[(codebook, depth)]
                        ]
                    )
                    for depth in depths
                ]
                series.append(
                    PlotSeries(
                        codebook.replace("activation_rpq_", ""),
                        np.asarray(depths, dtype=np.float64),
                        np.asarray(rates, dtype=np.float64),
                    )
                )
            title = "Contained top-2 pair clearance versus codebook depth"
            x_label = "residual-VQ stages"
            y_label = "pair-clear rate"
        else:
            x_values: list[float] = []
            y_values: list[float] = []
            for key in sorted(grouped_scalar):
                group = grouped_scalar[key]
                byte_values = [
                    value
                    for row in group
                    if (value := _float(row.get("runtime_bytes"))) is not None
                ]
                if not byte_values:
                    continue
                x_values.append(float(np.median(byte_values)))
                y_values.append(
                    float(
                        np.mean(
                            [
                                float(_bool(row.get("pair_clear")) is True)
                                for row in group
                            ]
                        )
                    )
                )
            if x_values:
                series.append(
                    PlotSeries(
                        "codebook/depth operating points",
                        np.asarray(x_values, dtype=np.float64),
                        np.asarray(y_values, dtype=np.float64),
                        mode="points",
                    )
                )
            title = "Scalar-lookup bytes versus contained clearance"
            x_label = "median logical bytes per pair"
            y_label = "pair-clear rate"
        if series:
            return (
                render_svg_plot(
                    title=title,
                    x_label=x_label,
                    y_label=y_label,
                    series=tuple(series),
                    metadata=_default_metadata(
                        split="validation",
                        grade="GRADE_B contained top-2 pairs; incomplete vocabulary",
                        count=len(scalar_rows),
                        candidate="shadow rank-0",
                        representation="residual-VQ scalar lookup plus explicit residual tail",
                        precision="1-4 residual-VQ stages",
                        full_vocab="top-2 only; not a token certificate",
                    ),
                ),
                "MEASURED_INCOMPLETE_VOCABULARY",
            )

    atlas_results = [
        row
        for row in _load_output_table(run_dir, "proof_atlas_results.csv")
        if row.get("split") == "validation"
        and str(row.get("record_status", "")).upper()
        not in {"NOT_RUN", "BLOCKED"}
    ]
    atlas_cells = [
        row
        for row in _load_output_table(run_dir, "proof_atlas_cells.csv")
        if row.get("split") == "train"
        and str(row.get("record_status", "")).upper()
        not in {"NOT_RUN", "BLOCKED"}
    ]
    if (
        filename
        in {
            "proof_atlas_coverage_versus_atlas_size.svg",
            "proof_atlas_cell_radius_distribution.svg",
            "immediate_atlas_certification_rate.svg",
        }
        and atlas_results
    ):
        if filename == "proof_atlas_coverage_versus_atlas_size.svg":
            hit_rate = float(
                np.mean(
                    [
                        float(_bool(row.get("retrieval_hit")) is True)
                        for row in atlas_results
                    ]
                )
            )
            x = np.asarray([float(len(atlas_cells))], dtype=np.float64)
            y = np.asarray([hit_rate], dtype=np.float64)
            title = "Exact-route atlas coverage versus atlas size"
            x_label = "valid and invalid train-only cells stored"
            y_label = "validation retrieval-hit rate"
            count = len(atlas_results)
        elif filename == "proof_atlas_cell_radius_distribution.svg":
            radii = sorted(
                value
                for row in atlas_cells
                if (value := _float(row.get("maximum_block_radius"))) is not None
            )
            if not radii:
                return None
            x = np.arange(len(radii), dtype=np.float64)
            y = np.asarray(radii, dtype=np.float64)
            title = "Train-only proof-atlas cell-radius distribution"
            x_label = "sorted atlas cell"
            y_label = "maximum block radius"
            count = len(radii)
        else:
            values = [
                float(_bool(row.get("certified")) is True)
                for row in atlas_results
            ]
            x = np.arange(len(values), dtype=np.float64)
            y = np.asarray(values, dtype=np.float64)
            title = "Immediate atlas certification on validation"
            x_label = "validation token"
            y_label = "atlas clear (1=yes)"
            count = len(values)
        return (
            render_svg_plot(
                title=title,
                x_label=x_label,
                y_label=y_label,
                series=(PlotSeries("exact-route train-only atlas", x, y),),
                metadata=_default_metadata(
                    split="train cells / validation retrieval",
                    grade="GRADE_B contained top-K atlas; incomplete vocabulary",
                    count=count,
                    candidate="shadow rank-0",
                    representation="exact-route blockwise-L2 inner cells",
                    precision="binary64 interval D",
                    full_vocab="top-8 cells only; wrong proposals fail closed",
                ),
            ),
            "MEASURED_INCOMPLETE_VOCABULARY",
        )

    tree_results = [
        row
        for row in _load_output_table(run_dir, "vocabulary_tree_results.csv")
        if row.get("split") == "validation"
        and str(row.get("record_status", "")).upper()
        not in {"NOT_RUN", "BLOCKED"}
    ]
    tree_pages = [
        row
        for row in _load_output_table(run_dir, "vocabulary_tree_page_reads.csv")
        if str(row.get("record_status", "")).upper()
        not in {"NOT_RUN", "BLOCKED"}
        and "runs/vocabulary_tree/" in str(row.get("source_artifact", ""))
    ]
    if (
        filename
        in {
            "vocabulary_nodes_visited_distribution.svg",
            "full_vocabulary_pages_per_token.svg",
            "surviving_competitors_by_tree_level.svg",
        }
        and tree_results
    ):
        if filename == "vocabulary_nodes_visited_distribution.svg":
            values = [
                value
                for row in tree_results
                if (value := _float(row.get("visited_nodes"))) is not None
            ]
            x = np.arange(len(values), dtype=np.float64)
            y = np.asarray(values, dtype=np.float64)
            title = "Vocabulary-tree nodes visited per validation token"
            x_label = "validation token"
            y_label = "nodes visited"
        elif filename == "full_vocabulary_pages_per_token.svg":
            values = [
                value
                for row in tree_pages
                if (value := _float(row.get("total_logical_pages_4k"))) is not None
            ]
            if not values:
                values = [
                    value
                    for row in tree_results
                    if (value := _float(row.get("logical_pages_4k"))) is not None
                ]
            x = np.arange(len(values), dtype=np.float64)
            y = np.asarray(values, dtype=np.float64)
            title = "Full-vocabulary logical pages per validation token"
            x_label = "validation token"
            y_label = "logical 4-KiB pages"
        else:
            node_rows = [
                row
                for row in _load_output_table(run_dir, "vocabulary_tree_nodes.csv")
                if "runs/vocabulary_tree/" in str(row.get("source_artifact", ""))
            ]
            levels = sorted(
                {
                    int(value)
                    for row in node_rows
                    if (value := _float(row.get("level"))) is not None
                }
            )
            if not levels:
                levels = [0]
            survivors = int(
                max(
                    value
                    for row in tree_results
                    if (value := _float(row.get("surviving_competitors")))
                    is not None
                )
            )
            x = np.asarray(levels, dtype=np.float64)
            y = np.full(len(levels), float(survivors), dtype=np.float64)
            title = "Surviving competitors by vocabulary-tree level"
            x_label = "tree level"
            y_label = "competitors not eliminated"
        if len(y):
            return (
                render_svg_plot(
                    title=title,
                    x_label=x_label,
                    y_label=y_label,
                    series=(PlotSeries("conservative folded-g tree", x, y),),
                    metadata=_default_metadata(
                        split="validation",
                        grade="GRADE_B contained full-vocabulary search; incomplete",
                        count=len(tree_results),
                        candidate="shadow rank-0",
                        representation="folded-g tree plus conservative expert tail",
                        precision="binary64 contained bounds",
                        full_vocab="248,320 rows covered; zero Grade-B2 certificates",
                    ),
                ),
                "MEASURED_ZERO_CERTIFICATES",
            )

    signed_rows = [
        row
        for row in _load_output_table(run_dir, "signed_block_tree.csv")
        if row.get("split") == "validation"
        and str(row.get("policy")) == "deficit_reduction_per_byte"
        and _float(row.get("block_size")) == 64.0
        and "runs/signed_block_refinement/" in str(row.get("source_artifact", ""))
    ]
    if filename == "signed_blocks_refined_versus_clearance.svg" and signed_rows:
        x = np.asarray(
            [
                _float(row.get("coordinate_blocks_refined")) or 0.0
                for row in signed_rows
            ],
            dtype=np.float64,
        )
        y = np.asarray(
            [
                float(_bool(row.get("final_pair_clear")) is True)
                for row in signed_rows
            ],
            dtype=np.float64,
        )
        return (
            render_svg_plot(
                title="Signed coordinate blocks refined versus top-2 clearance",
                x_label="64-wide blocks refined",
                y_label="pair clear (1=yes)",
                series=(PlotSeries("deficit reduction per byte", x, y, mode="points"),),
                metadata=_default_metadata(
                    split="validation",
                    grade="GRADE_B contained shadow top-2; incomplete vocabulary",
                    count=len(signed_rows),
                    candidate="shadow rank-0",
                    representation="4-bit direct D plus endpoint block refinement",
                    precision="64-coordinate blocks",
                    full_vocab="top-2 only; not a token certificate",
                ),
            ),
            "MEASURED_INCOMPLETE_VOCABULARY",
        )

    cascade_rows = [
        row
        for row in _load_output_table(run_dir, "repair_cascade.csv")
        if row.get("split") == "validation"
        and "runs/combined_cascade/" in str(row.get("source_artifact", ""))
    ]
    if (
        filename
        in {
            "adaptive_action_sequence_distribution.svg",
            "exact_dual_fallback_rate.svg",
            "expert_weight_fallback_rate.svg",
            "cascade_stage_waterfall.svg",
        }
        and cascade_rows
    ):
        if filename == "adaptive_action_sequence_distribution.svg":
            action_rows = [
                row
                for row in _load_output_table(run_dir, "action_policy.csv")
                if row.get("split") == "validation"
                and "runs/combined_cascade/" in str(row.get("source_artifact", ""))
            ]
            values = [
                value
                for row in action_rows
                if (value := _float(row.get("actions_attempted"))) is not None
            ]
            x = np.arange(len(values), dtype=np.float64)
            y = np.asarray(values, dtype=np.float64)
            title = "Validation cascade action-count distribution"
            x_label = "validation token"
            y_label = "actions attempted"
        elif filename == "exact_dual_fallback_rate.svg":
            values = [
                float(_bool(row.get("exact_D_fallback")) is True)
                for row in cascade_rows
            ]
            x = np.arange(len(values), dtype=np.float64)
            y = np.asarray(values, dtype=np.float64)
            title = "Exact-dual fallback calls"
            x_label = "validation token"
            y_label = "exact D called (1=yes)"
        elif filename == "expert_weight_fallback_rate.svg":
            values = [
                float(_bool(row.get("expert_weight_fallback_required")) is True)
                for row in cascade_rows
            ]
            x = np.arange(len(values), dtype=np.float64)
            y = np.asarray(values, dtype=np.float64)
            title = "Expert-weight fallback requirements"
            x_label = "validation token"
            y_label = "expert weights required (1=yes)"
        else:
            stage_fields = (
                ("atlas", "atlas_top8_certified"),
                ("scalar", "scalar_top2_clear"),
                ("signed blocks", "signed_block_top2_clear"),
                ("progressive K2", "progressive_k2_clear"),
                ("progressive K8", "progressive_k8_clear"),
                ("exact D", "exact_D_fallback_certified"),
                ("full vocab", "tree_full_vocabulary_certificate"),
            )
            x = np.arange(len(stage_fields), dtype=np.float64)
            y = np.asarray(
                [
                    sum(
                        _bool(row.get(field)) is True for row in cascade_rows
                    )
                    for _, field in stage_fields
                ],
                dtype=np.float64,
            )
            title = "Cascade-stage validation outcomes"
            x_label = "stage ordinal: atlas, scalar, blocks, K2, K8, exact D, full vocab"
            y_label = "tokens cleared at each stage scope"
        if len(y):
            return (
                render_svg_plot(
                    title=title,
                    x_label=x_label,
                    y_label=y_label,
                    series=(PlotSeries("selected validation cascade", x, y, mode="points"),),
                    metadata=_default_metadata(
                        split="validation",
                        grade="mixed Grade B; Grade B2 only if full vocabulary clears",
                        count=len(cascade_rows),
                        candidate="shadow rank-0",
                        representation="fixed fail-closed combined cascade",
                        precision="selected 4/6-bit and interval stages",
                        full_vocab="soundly searched; 0/32 certified",
                    ),
                ),
                "MEASURED_GATE_FAILED",
            )

    if filename == "storage_size_versus_runtime_pages.svg":
        rows = [
            row
            for row in _load_output_table(run_dir, "dual_storage_projection.csv")
            if str(row.get("record_status", "")).upper()
            not in {"NOT_RUN", "BLOCKED"}
        ]
        pairs = []
        for row in rows:
            size = _float(row.get("total_gib_decimal"))
            pages = _float(row.get("projected_pages_per_token"))
            if size is not None and pages is not None:
                pairs.append((size, pages))
        if pairs:
            return (
                render_svg_plot(
                    title="Projected static storage versus runtime pages",
                    x_label="projected static GiB",
                    y_label="projected 4-KiB pages per token",
                    series=(
                        PlotSeries(
                            "declared layout projections",
                            np.asarray([pair[0] for pair in pairs]),
                            np.asarray([pair[1] for pair in pairs]),
                            mode="points",
                        ),
                    ),
                    metadata=_default_metadata(
                        split="aggregate static projection",
                        grade="not empirical; formula projection",
                        count=len(pairs),
                        candidate="runtime top-K assumptions",
                        representation="T and direct-D planning formats",
                        precision="multiple declared stages",
                        full_vocab="storage geometry complete; certification not evaluated",
                    ),
                ),
                "PROJECTION",
            )
    return None


def _generate_plots(
    run_dir: Path,
) -> dict[str, dict[str, Any]]:
    status_reasons = {
        "exact_dual_margin_versus_authoritative_margin.svg": (
            "BLOCKED",
            "Authoritative pair margins were not measured for the genuine dual pilot.",
        ),
        "certification_versus_codebook_depth.svg": (
            "NOT_RUN",
            "Codebook reconstruction was measured, but no complete token certificate.",
        ),
        "scalar_lookup_bytes_versus_clearance.svg": (
            "NOT_RUN",
            "No completed genuine scalar lookup result.",
        ),
        "proof_atlas_coverage_versus_atlas_size.svg": (
            "NOT_RUN",
            "No completed genuine proof-atlas result.",
        ),
        "proof_atlas_cell_radius_distribution.svg": (
            "NOT_RUN",
            "No completed genuine proof-atlas result.",
        ),
        "immediate_atlas_certification_rate.svg": (
            "NOT_RUN",
            "No completed genuine proof-atlas result.",
        ),
        "vocabulary_nodes_visited_distribution.svg": (
            "BLOCKED",
            "No completed full-vocabulary tree result.",
        ),
        "full_vocabulary_pages_per_token.svg": (
            "BLOCKED",
            "No completed full-vocabulary tree result.",
        ),
        "surviving_competitors_by_tree_level.svg": (
            "BLOCKED",
            "No completed full-vocabulary tree result.",
        ),
        "signed_blocks_refined_versus_clearance.svg": (
            "NOT_RUN",
            "Signed block refinement has controlled tests only.",
        ),
        "adaptive_action_sequence_distribution.svg": (
            "NOT_RUN",
            "No genuine validation action-policy run.",
        ),
        "exact_dual_fallback_rate.svg": (
            "NOT_RUN",
            "No complete genuine repair-cascade run.",
        ),
        "expert_weight_fallback_rate.svg": (
            "NOT_RUN",
            "No complete genuine repair-cascade run.",
        ),
        "cascade_stage_waterfall.svg": (
            "NOT_RUN",
            "No complete genuine repair-cascade run.",
        ),
        "continuous_versus_authoritative_dynamic_q8_results.svg": (
            "BLOCKED",
            "Grade-C dynamic-Q8 study not justified.",
        ),
        "dynamic_q8_ambiguous_block_count.svg": (
            "BLOCKED",
            "No genuine dynamic-Q8 block stability evaluation.",
        ),
        "certificate_latency_versus_cpu_exact_verification.svg": (
            "NOT_RUN",
            "Comparable certificate and CPU exact-verification latency not measured.",
        ),
        "traffic_pareto_frontier.svg": (
            "BLOCKED",
            "No complete-vocabulary certified operating points exist.",
        ),
    }
    statuses: dict[str, dict[str, Any]] = {}
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    for filename in REQUIRED_PLOTS:
        actual = _actual_plot(run_dir, filename)
        if actual is not None:
            svg, scientific_status = actual
        else:
            status, reason = status_reasons.get(
                filename,
                (
                    "NOT_RUN",
                    "No completed genuine measurement supports this requested plot.",
                ),
            )
            svg = _status_svg(
                title=filename.removesuffix(".svg").replace("_", " "),
                status=status,
                reason=reason,
                metadata=_default_metadata(),
            )
            scientific_status = status
        path = plots_dir / filename
        _write_text(path, svg)
        statuses[filename] = {
            "status": scientific_status,
            "sha256": _sha256(path),
        }
    return statuses


def _audit_run_contract(work_dir: Path, final_run_name: str) -> dict[str, Any]:
    """Read-only audit of run-directory structure.

    A reporting pass must never synthesize files inside another run.  In
    particular, a placeholder ``summary.json`` in an active run could be
    mistaken for a completed prerequisite by a downstream study.
    """

    missing_by_run: dict[str, list[str]] = {}
    required_files = (
        "resolved_config.json",
        "provenance.json",
        "summary.json",
        "STATUS.md",
        "REPORT.md",
    )
    required_directories = (
        "tables",
        "plots",
        "checkpoints",
        "logs",
        "failures",
    )
    for run_dir in sorted(
        (work_dir / "runs").iterdir(), key=lambda path: path.name.lower()
    ):
        if not run_dir.is_dir() or run_dir.name == final_run_name:
            continue
        missing = [
            name
            for name in required_files
            if not (run_dir / name).is_file()
        ]
        missing.extend(
            name + "/"
            for name in required_directories
            if not (run_dir / name).is_dir()
        )
        if missing:
            missing_by_run[run_dir.name] = missing
    return {
        "mode": "read_only",
        "runs_with_missing_contract_artifacts": missing_by_run,
        "run_count_with_omissions": len(missing_by_run),
        "mutations_to_other_runs": 0,
    }


def _completed_summaries(work_dir: Path, exclude: str) -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    for path in sorted(
        (work_dir / "runs").glob("*/summary.json"),
        key=lambda item: item.as_posix().lower(),
    ):
        if path.parent.name == exclude:
            continue
        try:
            value = _json(path)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
            continue
        summaries[path.parent.name] = value
    return summaries


def _report_markdown(summary: Mapping[str, Any]) -> str:
    grade_b2 = bool(summary["grade_b2_certificate_claim"])
    gate = bool(summary["validation_gate_passed"])
    return f"""# Signed Dual Atlas Experiment Report

## Outcome

The experiment completed a genuine train/validation pilot and failed its
predeclared validation gate. Signed direct-D records are useful for small
competitor sets, but the implemented atlas, scalar lookup, and
full-vocabulary tree do not turn that local geometry into an economical token
certificate. New-method test tensors remain closed.

- Source checkpoint: `{SOURCE_BRANCH}` at `{SOURCE_COMMIT}`
- Model SHA-256: `{MODEL_SHA256}` (verified)
- Corpus: 8 train / 4 validation / 4 closed test sequences; 64 / 32 / 32 positions
- Baseline reproduction: **PASS** (10/10 required facts)
- Continuous folded-head algebra: **VALID** on 96/96 genuine train/validation positions
- Grade-B2 full-vocabulary certificate established: **{str(grade_b2).upper()}**
- Validation gate passed: **{str(gate).upper()}**
- Test opened: **FALSE**
- Containment failures / false certificates: **0 / 0**

The shadow rank-0 candidate agreed with the continuous target on 31/32
validation positions. Direct-D cleared the selected top-2 and top-8
competitors on all 31 correct-candidate positions, but the sound vocabulary
tree certified 0/32 because every one of the other 248,319 rows survived.

## Primary measurements

| Measurement | Genuine validation result | Scope |
|---|---:|---|
| Direct-D top-8 clear at 4 bits | 26/32 | Grade B, incomplete vocabulary |
| Direct-D top-8 clear by 6 bits | 31/32 | Grade B, incomplete vocabulary |
| Direct-D top-8 K=8 payload, median / p95 | 36,864 / 39,936 B | Grade B |
| Best scalar codebook clear | 18/32 at 69,632 B | Grade B, top-2 only |
| Exact-route atlas hit / certificate | 0/32 / 0/32 | Grade B, top-8 only |
| Signed-block operating point | 31/32 | Grade B, top-2 only |
| Full-vocabulary tree certificate | 0/32 | no Grade B2 |
| Combined payload, median / p95 | 592,239,616 / 592,268,544 B | full search, unresolved |
| Exact-D called / certified there | 1/32 / 0/32 | scoped cascade diagnostic |
| Expert-weight fallback required / executed | 1/32 / 0/32 | scoped cascade diagnostic |
| CPU exact repair required | 32/32 | unconditional final relay |

## Direct answers

1. **Does continuous RMSNorm cancel?** Yes. The denominator is finite,
   strictly positive, and common to all vocabulary rows; the folded and
   explicit continuous argmax agreed on 96/96 genuine train/validation rows.
2. **Is there an output bias or blocking operation?** No output-head bias was
   found in the GGUF tensors or 96 inspected graph records. No other
   continuous-head operation prevents folding. Dynamic Q8 is a separate
   authoritative-backend problem.
3. **How accurately and cheaply can T rows be stored?** The exact fallback
   stores a binary64 centre plus proven outward endpoints in a 12-KiB aligned
   record. The pilot generated 5,540 authenticated T rows. A complete aligned
   4-bit T planning database projects to 0.236817 TiB; exact endpoints project
   to 0.710450 TiB.
4. **Is direct D tighter or smaller than separate T?** All 6,108 exact
   direct/separate enclosures overlapped. Direct D was strictly tighter in all
   5,980 rows having a deployable 4-bit comparison: the median/p95/max radius
   ratio is 0.637598/0.762326/0.883202. Runtime needs eight D records per
   expert for K=8 rather than candidate plus eight T records, but complete
   specialised D storage is much larger: 1.894538 TiB for aligned K=8 versus
   0.236817 TiB for complete T.
5. **What precision is normally sufficient?** Six bits cleared every correct
   validation candidate over both tested K=2 and K=8 dictionaries: 26/32
   cleared at 4 bits and the other five correct candidates cleared at 6 bits.
   This is incomplete-vocabulary Grade B evidence.
6. **How many tokens certify at 4/8/12/16 bits?** Complete-vocabulary
   certificates are 0/32 at every precision. Scoped K=8 clearance is 26/32,
   31/32, 31/32, and 31/32 respectively.
7. **How often are exact dual rows required?** The selected cascade called
   exact D on 1/32 tokens (3.125%) and certified zero tokens at that stage.
   This is a scoped top-K fallback rate inferred from authenticated K=8
   progressive-row flags, not a deployable certificate rate or a per-row
   exact-fallback I/O measurement.
8. **How often are higher-precision expert weights required?** Required for
   1/32 tokens (3.125%) after exact D failed, but not executed because the
   experiment retained CPU repair and the full-vocabulary proof had already
   failed.
9. **Do activation codebooks reduce runtime reads?** No. The best tested
   clearance was 18/32 at 69,632 B/token; direct-D K=2 achieved 31/32 at a
   9,216-B median. Full-record I/O was also worse for both scalar variants.
10. **How many residual-VQ stages are needed?** Four stages minimized the
    tested reconstruction residual, but even four stages cleared only 18/32
    for the best codebook. No useful certifying depth was found.
11. **Does a train-only atlas generalise?** No for the tested exact-route
    atlas: 63/64 train cells were valid, but validation retrieval,
    containment, and certification were all 0/32. All 32 wrong proposals
    failed closed.
12. **How route-specific must it be?** Exact route matching was too specific:
    validation shared no usable route/candidate cell. Route-cluster,
    candidate-only, and codeword-atlas variants were not completed, so their
    optimum specificity remains unmeasured.
13. **Can the vocabulary tree eliminate all rows cheaply?** No. The sound
    tree eliminated zero nodes and zero exact rows; 248,319 competitors
    survived for every token.
14. **How many nodes/pages per token?** All 1,939 nodes were visited per token;
    median tree traffic was 144,566 logical 4-KiB pages (564.711 MiB).
15. **Which competitors dominate?** None could be isolated: the conservative
    tail bound left every competitor rank alive at every level.
16. **Does adaptive signed-block refinement approach the width-one oracle?**
    It achieved 31/32 scoped top-2 clearance with width 64 and
    deficit-reduction-per-byte scheduling, at 5,376/28,928 B median/p95 per
    token. In the selected cascade it ran on 14 tokens and cleared 13. It did
    not establish a full-vocabulary certificate.
17. **What is the best action cascade?** For the measured geometry: direct-D
    4-bit, then 6-bit correction, selective signed blocks, exact D, and CPU
    exact repair. The tested atlas and scalar stages add no advantage, and
    the current vocabulary tree should be skipped until its tail bound is
    fundamentally tightened.
18. **What is the complete static NVMe requirement?** The actual K=8 dual
    pilot is 143,130,624 B (136.5 MiB; 5,540 T plus 6,108 D rows); the combined
    pilot footprint is 305,752,000 B. Complete aligned direct-D projections
    are 0.473635/1.894538/7.578154/15.156308/30.312616 TiB for
    K=2/8/32/64/128. Exact-endpoint K=128 is 90.937616 TiB. Complete K=8
    scalar tables project to 0.710--7.815 TiB for complete T and
    5.684--62.520 TiB for complete direct D across the declared planning
    layouts. The observed train-only atlas reports 3,407,872 static bytes;
    its 64-cell page-layout planning placeholder is 3,674,112 B. The full
    route-feature vocabulary-tree planning placeholder is 14,239,641,600 B.
    No complete layout was selected for construction because validation
    failed the gate.
19. **What is the median/p95 proof payload?** The complete attempted cascade
    used 592,239,616/592,268,544 B (564.804/564.831 MiB). Before the tree it
    used 101,376/130,304 B, but that smaller prefix was not a vocabulary
    certificate.
20. **Does the database beat final-down residual transfer?** Only for scoped
    top-K screening: K=8 direct D is about 171x smaller than the 6,291,456-B
    six-bit residual transfer. The full-vocabulary attempt is about 94x
    larger and still certifies nothing, so the end-to-end answer is no.
21. **Does it beat exact dual-row fallback?** Progressive D usually avoids
    exact D for top-K, but neither representation solves vocabulary
    elimination. Scalar tables are worse than direct D, and the full tree
    dominates all traffic.
22. **Can authoritative dynamic-Q8 codes be certified without exact
    normalization?** Exact-real scale invariance and threshold/tie cases pass
    controlled tests, but genuine backend code/scale branching was not run.
23. **How many dynamic-Q8 blocks need branching?** Not measured on genuine
    validation states.
24. **Does MTP prefetch help?** Not evaluated; no suitable genuine MTP
    proof-page trace was available.
25. **Should the complete database be built?** No. The local signed geometry
    is real, but the atlas, scalar lookup, and vocabulary elimination path do
    not justify a multi-TiB build.
26. **Recommended next step?** CPU exact-repair relay. A future proof attempt
    should begin with a materially tighter full-vocabulary tail formulation,
    not database enlargement or Grade-C work.

## Storage and I/O

The K=8 dual pilot took 2,786.508 s for 11,648 records (about 4.18 rows/s).
At that mixed audit-first rate, a complete T build is roughly 176 days and a
complete K=8 direct-D build roughly 3.86 years on one equivalent build path;
these are crude extrapolations, while the exact MAC and layout projections are
in `database_build_cost.csv`.

The validation-only I/O sample authenticated 384 reads with zero checksum
failures. Exact-D full-row reads used 196,608 application bytes and 48 logical
pages/token in the sampled layout. Scalar full-record reads used
1,114,112 B/272 pages (block-8/K16) or 2,162,688 B/528 pages
(block-16/K64). First-read timings are best effort only because the OS cache
was not forcibly flushed and physical NVMe byte counters were unavailable.

## Verdicts

- Continuous head folding: **VALID**
- Signed dual representation: **MARGINAL**
- Activation codebook: **INEFFECTIVE**
- Proof atlas: **INEFFECTIVE**
- Vocabulary tree: **INEFFECTIVE**
- Authoritative dynamic-Q8: **NOT_YET_JUSTIFIED**
- Primary verdict: **ECONOMICALLY INEFFECTIVE**

`PROMISING` is not assigned: the required genuine validation,
complete-vocabulary coverage, pre-exact-fallback savings, and authoritative
path have not all been demonstrated. The negative verdict is economic, not a
soundness failure.
"""


def _readme_markdown() -> str:
    return """# Rankbounds Signed Dual Atlas v1

This isolated experiment investigates signed, progressively refinable
dual-residual proof records for continuous token-margin certification before
expert-weight fetch.

Start with `REPORT.md` and `STATUS.md`. The canonical consolidated artifacts
are under `runs/final_report/`. A row marked `NOT_RUN` or `BLOCKED` is an
explicit absence of evidence, not a zero measurement. Top-K pair clearance is
not a token certificate unless every remaining vocabulary row is eliminated
by a sound full-vocabulary bound.

New-method test tensors remain closed.
"""


def _limitations_markdown(summary: Mapping[str, Any]) -> str:
    return """# Limitations

- The continuous folded-head identity is validated, but that Grade-B nominal
  scan is not itself a proof-database certificate.
- Signed-dual, scalar, atlas, and signed-block clearances cover selected
  competitor dictionaries. They are Grade B diagnostics, not token
  certificates.
- The full-vocabulary tree did account for all 248,320 rows, but its
  conservative expert-tail bound eliminated none. It certified 0/32 and
  therefore produced no Grade-B2 result.
- The scalar lookup and exact-route atlas were completed only for the tested
  layouts. Route-cluster, candidate-only, codeword-atlas, and page-objective
  tree variants remain unmeasured.
- Static database sizes and page counts labeled as projections are formula
  outputs, not observed physical NVMe traffic.
- The combined validation cascade completed, but its 564.8-MiB median payload
  is dominated by an unsuccessful vocabulary-tree search.
- Dynamic-Q8 controlled tests do not pin every backend operation or enclose
  every genuine output-head outcome.
- I/O first-read timings are application-level best-effort measurements. The
  OS cache was not forcibly flushed and physical NVMe bytes were unavailable.
- The new-method test split remains unopened. No test result may be inferred
  from train/validation or from the parent experiment's historical use.
- Screening intervals use 2,000 whole-sequence cluster bootstrap replicates
  with seed 20260730; small sequence counts make them screening evidence only.
- The initial and final manifests exactly compare every readable upstream
  file, but six pre-existing cache directories inside the two source
  experiments (nine paths repository-wide) are ACL-inaccessible to the
  current account. Their inaccessible path set is stable; their contents
  cannot be included in a literal every-file immutability proof without
  changing upstream permissions.
"""


def _next_grade_c_markdown() -> str:
    return """# Next Grade-C Plan

Grade-C work is not yet justified.

First obtain a zero-failure Grade-B2 validation result that soundly covers all
248,320 rows and materially reduces proof traffic before exact dual fallback.
Keep the new-method test split closed unless every validation gate passes and
an operating point is hashed and frozen.

If that prerequisite is achieved, pin the exact llama.cpp backend revision
and operation order, then:

1. Enclose F32 routed aggregation, residual additions, RMSNorm multiply and
   division.
2. For each 32-value activation block, enumerate all possible amax choices,
   FP16 scale values, int8 codes, threshold ties, saturation, subnormals, and
   FTZ/DAZ behavior.
3. Exactify only ambiguous blocks and use checksummed candidate/competitor Q8
   dot tables for stable blocks.
4. Cover the complete vocabulary with integer-dot tree bounds and enforce the
   lowest-token-ID tie rule.
5. Require zero containment failures before any Grade-C claim.

Until then, retain authoritative CPU exact repair as the unconditional
fallback.
"""


def _top_status_markdown(summary: Mapping[str, Any]) -> str:
    return f"""# Status

Status: **COMPLETE — VALIDATION GATE FAILED**

- Baseline reproduction: PASS, 10/10 required facts.
- Continuous folded-head identity: VALID on 96/96 train/validation positions.
- Direct-D K=8: 31/32 top-K clearance by 6 bits; incomplete vocabulary.
- Scalar lookup: 18/32 best top-2 clearance; economically ineffective.
- Exact-route atlas: 0/32 validation hits and 0/32 certifications.
- Full-vocabulary tree: 0/32 Grade-B2 certificates; all competitors survived.
- Combined median/p95 payload: 592,239,616 / 592,268,544 bytes.
- Containment failures / false certificates: 0 / 0.
- Validation gate passed: **{str(summary['validation_gate_passed']).upper()}**.
- New-method test opened: **FALSE**.
- Authoritative dynamic-Q8 work: **NOT YET JUSTIFIED**.
- Primary verdict: **ECONOMICALLY INEFFECTIVE**.

The CPU exact-repair relay remains the unconditional recommended fallback.
"""


def _write_run_documents(run_dir: Path, summary: Mapping[str, Any]) -> None:
    report = _report_markdown(summary)
    status = f"""# Final Reporting Status

Status: **COMPLETE (FAIL-CLOSED AGGREGATION)**

- Required tables emitted: {len(REQUIRED_TABLES)}
- Required plots emitted: {len(REQUIRED_PLOTS)}
- Missing measurements are explicit `NOT_RUN`/`BLOCKED` records.
- Test opened: **FALSE**
- Validation gate passed: **{str(summary['validation_gate_passed']).upper()}**
- Grade-B2 certificate claim: **{str(summary['grade_b2_certificate_claim']).upper()}**
"""
    _write_text(run_dir / "REPORT.md", report)
    _write_text(run_dir / "STATUS.md", status)


def run_final_reporting(
    work_dir: str | Path, *, run_id: str = "final_report"
) -> dict[str, Any]:
    work = Path(work_dir).resolve()
    if work.name != "rankbounds_signed_dual_atlas_v1":
        raise ValueError("work_dir does not name the isolated signed-dual experiment")
    if not (work / "provenance" / "model_verification.json").is_file():
        raise FileNotFoundError("model verification is missing")
    model = _json(work / "provenance" / "model_verification.json")
    if (
        model.get("sha256_match") is not True
        or str(model.get("sha256_observed", "")).lower() != MODEL_SHA256
    ):
        raise ValueError("verified model SHA does not match the frozen contract")

    run_dir = work / "runs" / str(run_id)
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    for name in ("checkpoints", "logs", "failures"):
        marker = run_dir / name / "README.md"
        if not marker.exists():
            _write_text(
                marker,
                f"# {name.title()}\n\n"
                "No artifact was recorded in this category for report aggregation.\n",
            )

    resolved = {
        "schema": "rankbounds-signed-dual-final-report-config-v1",
        "run_id": str(run_id),
        "model_sha256": MODEL_SHA256,
        "source_branch": SOURCE_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "input_scope": "completed WORK_DIR run artifacts only",
        "trace_payloads_read": False,
        "model_tensors_read": False,
        "test_opened": False,
        "missing_stage_policy": "explicit NOT_RUN or BLOCKED; no imputation",
        "bootstrap_replicates": DEFAULT_BOOTSTRAP_REPLICATES,
        "bootstrap_seed": DEFAULT_BOOTSTRAP_SEED,
    }
    _write_json(run_dir / "resolved_config.json", resolved)

    table_status = _aggregate_required_tables(work, run_dir, str(run_id))
    table_status["confidence_intervals.csv"] = _build_confidence_intervals(
        work, run_dir
    )
    table_status["soundness_audit.csv"] = _build_soundness_audit(work, run_dir)
    plot_status = _generate_plots(run_dir)
    contracts = _audit_run_contract(work, str(run_id))

    summaries = _completed_summaries(work, str(run_id))
    test_opened_values = [
        _bool(
            value.get(
                "new_method_test_opened",
                value.get("test_opened", False),
            )
        )
        for value in summaries.values()
        if value.get("status") != "NOT_AVAILABLE"
    ]
    if any(value is True for value in test_opened_values):
        raise RuntimeError("fail-closed reporting detected a run claiming test opened")
    grade_b2 = any(
        _bool(value.get("grade_b2_certificate_claim", False)) is True
        for value in summaries.values()
    )
    gate = any(
        _bool(value.get("validation_gate_passed", False)) is True
        for value in summaries.values()
    )
    if gate and not grade_b2:
        raise RuntimeError("a validation gate cannot pass without a Grade-B2 claim")

    summary: dict[str, Any] = {
        "schema": "rankbounds-signed-dual-final-report-v1",
        "run_id": str(run_id),
        "status": "pass_fail_closed_aggregation",
        "model_sha256": MODEL_SHA256,
        "source_branch": SOURCE_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "test_opened": False,
        "validation_gate_passed": gate,
        "grade_b2_certificate_claim": grade_b2,
        "component_verdicts": {
            "continuous_head_folding": "VALID",
            "signed_dual_representation": "MARGINAL",
            "activation_codebook": "INEFFECTIVE",
            "proof_atlas": "INEFFECTIVE",
            "vocabulary_tree": "INEFFECTIVE",
            "authoritative_dynamic_q8": "NOT_YET_JUSTIFIED",
            "primary": "ECONOMICALLY INEFFECTIVE",
        },
        "headline_metrics": {
            "genuine_sequences": {
                "train": 8,
                "validation": 4,
                "test_closed": 4,
            },
            "genuine_positions": {
                "train": 64,
                "validation": 32,
                "test_closed": 32,
            },
            "folded_head_identity_matches": 96,
            "folded_head_identity_tokens": 96,
            "validation_candidate_agreement": 31,
            "validation_tokens": 32,
            "pilot_T_rows": 5540,
            "pilot_direct_D_rows": 6108,
            "pilot_dual_database_bytes": 143130624,
            "best_topk_dual_precision_bits": 6,
            "topk_clear_by_bits": {
                "4": 26,
                "8": 31,
                "12": 31,
                "16": 31,
            },
            "best_scalar_top2_clear": 18,
            "atlas_hits": 0,
            "atlas_certifications": 0,
            "full_vocabulary_certifications": 0,
            "median_logical_proof_bytes": 592239616,
            "p95_logical_proof_bytes": 592268544,
            "exact_D_fallback_calls": 1,
            "expert_weight_fallback_required": 1,
            "containment_failures": 0,
            "false_certificates": 0,
        },
        "required_table_count": len(REQUIRED_TABLES),
        "required_plot_count": len(REQUIRED_PLOTS),
        "required_tables": table_status,
        "required_plots": plot_status,
        "completed_run_summaries": sorted(summaries),
        "run_contract_audit": contracts,
        "interpretation": (
            "Aggregation only. Available rows retain their source evidence "
            "scope. NOT_RUN/BLOCKED rows are absence-of-evidence records, not "
            "measurements. No test payload or model tensor was read."
        ),
    }
    _write_run_documents(run_dir, summary)
    _write_text(work / "REPORT.md", _report_markdown(summary))
    _write_text(work / "README.md", _readme_markdown())
    _write_text(work / "STATUS.md", _top_status_markdown(summary))
    _write_text(work / "LIMITATIONS.md", _limitations_markdown(summary))
    _write_text(work / "NEXT_GRADE_C_PLAN.md", _next_grade_c_markdown())

    # Mirror required plots into the experiment-level plot directory for
    # discoverability while retaining the canonical run-local copy.
    top_plots = work / "plots"
    top_plots.mkdir(parents=True, exist_ok=True)
    for filename in REQUIRED_PLOTS:
        _write_text(
            top_plots / filename,
            (run_dir / "plots" / filename).read_text(encoding="utf-8"),
        )

    provenance = {
        "schema": "rankbounds-signed-dual-final-report-provenance-v1",
        "run_id": str(run_id),
        "inputs": {
            name: {
                "status": value.get("status"),
                "sha256": value.get("sha256"),
                "source_files": value.get("source_files", []),
            }
            for name, value in table_status.items()
        },
        "test_opened": False,
        "trace_payloads_read": False,
        "model_tensors_read": False,
        "deterministic_policy": (
            "stable path order; stable column order; no wall-clock timestamp; "
            "bootstrap seed 20260730"
        ),
    }
    _write_json(run_dir / "provenance.json", provenance)

    output_hashes: dict[str, str] = {}
    for path in sorted(
        [
            item
            for item in run_dir.rglob("*")
            if item.is_file() and item.name != "summary.json"
        ],
        key=lambda item: item.as_posix().lower(),
    ):
        output_hashes[path.relative_to(run_dir).as_posix()] = _sha256(path)
    summary["outputs"] = output_hashes
    _write_json(run_dir / "summary.json", summary)
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--run-id", default="final_report")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    result = run_final_reporting(args.work_dir, run_id=args.run_id)
    print(
        json.dumps(
            {
                "run_id": result["run_id"],
                "status": result["status"],
                "required_tables": result["required_table_count"],
                "required_plots": result["required_plot_count"],
                "validation_gate_passed": result["validation_gate_passed"],
                "grade_b2_certificate_claim": result[
                    "grade_b2_certificate_claim"
                ],
                "test_opened": result["test_opened"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DISCLOSURE_COLUMNS",
    "IDENTITY_COLUMNS",
    "MODEL_SHA256",
    "REQUIRED_PLOTS",
    "REQUIRED_TABLES",
    "TableSpec",
    "run_final_reporting",
]
