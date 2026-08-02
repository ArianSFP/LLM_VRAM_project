"""Schemas for the NVMe sealing study's evidence tables.

Header-only tables mean that evidence is unavailable.  No writer in this
module invents placeholder rows.  Every populated row carries the complete
operating-point key so train/validation/test or evidence grades cannot be
accidentally mixed.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence


COMMON_KEYS = (
    "run_id",
    "model_sha256",
    "trace_manifest_sha256",
    "split",
    "evidence_grade",
    "codec",
    "basis_method",
    "rank",
    "coefficient_precision",
    "target_dtype",
)


def _columns(extra: str) -> tuple[str, ...]:
    parsed = tuple(value.strip() for value in extra.split(",") if value.strip())
    if len(parsed) != len(set(parsed)):
        raise ValueError("duplicate table columns")
    overlap = set(COMMON_KEYS) & set(parsed)
    if overlap:
        raise ValueError(f"extra columns repeat common keys: {sorted(overlap)}")
    return COMMON_KEYS + parsed


_SCHEMAS = {
    "trace_coverage.csv": _columns(
        "prompt_domain,sequences,committed_tokens,token_layer_records,"
        "expert_occurrences,distinct_experts,expert_coverage_fraction,"
        "context_min,context_p50,context_max,finite_fraction,"
        "all_40_layers,all_8_selected_experts"
    ),
    "backend_calibration.csv": _columns(
        "sequence_id,token_position,layer,projection,backend_enabled,"
        "reference_kind,exact_match_fraction,max_abs_difference,"
        "max_relative_difference,ulp_p50,ulp_p90,ulp_p99,max_ulp,"
        "observed_backend_difference,conservative_empirical_envelope,"
        "proven_analytical_envelope"
    ),
    "instrumentation_equivalence.csv": _columns(
        "sequence_id,committed_token_ids_match,final_checksum_match,"
        "exact_match_fraction,max_abs_difference,max_relative_difference,"
        "ulp_p50,ulp_p90,ulp_p99,max_ulp,queue_stalls,dropped_records,status"
    ),
    "layer_rank_requirements.csv": _columns(
        "prompt_domain,layer,projection,rows_evaluated,"
        "rank_for_90_percent,rank_for_99_percent,rank_for_99_9_percent,"
        "ci95_low,ci95_high"
    ),
    "row_sealing_by_rank.csv": _columns(
        "prompt_domain,layer,expert,projection,selector,rows_evaluated,"
        "rows_sealed,rows_unresolved,unresolved_fraction,ci95_low,ci95_high,"
        "radius_ulps_mean,radius_ulps_p50,radius_ulps_p90,radius_ulps_p95,"
        "radius_ulps_p99,radius_ulps_max,clearance_mean,clearance_p10,"
        "clearance_p50,clearance_p90,clearance_min,rho_mean,rho_p50,rho_p90,"
        "rho_p99,x_perp_mean,x_perp_p50,x_perp_p90,x_perp_p99,"
        "coefficient_error_mean,residual_tail_mean,arithmetic_error_mean,"
        "backend_error_mean"
    ),
    "first_seal_waterfall.csv": _columns(
        "prompt_domain,layer,projection,first_seal_rank,rows,"
        "fraction_of_rows,cumulative_fraction"
    ),
    "complete_vector_sealing.csv": _columns(
        "prompt_domain,layer,projection,occurrences,zero_fallback_fraction,"
        "complete_vector_seal_fraction,first_complete_rank,"
        "unresolved_rows_mean,unresolved_rows_p50,unresolved_rows_p90,"
        "unresolved_rows_p95,unresolved_rows_p99,unresolved_rows_max,"
        "metadata_bytes,fallback_bytes,total_repair_bytes,"
        "ideal_deployable_metadata_gap"
    ),
    "gate_up_joint_sealing.csv": _columns(
        "prompt_domain,layer,occurrences,gate_complete_fraction,"
        "up_complete_fraction,both_complete_fraction,union_unresolved_rows,"
        "gate_up_fallback_rows,gate_up_fallback_bytes,first_both_complete_rank,"
        "limiting_projection,difficulty_correlation"
    ),
    "down_expert_sealing.csv": _columns(
        "prompt_domain,layer,expert,occurrences,rows_unresolved,"
        "unresolved_fraction,complete_vector_fraction,routing_weight_mean,"
        "fallback_bytes"
    ),
    "down_aggregate_sealing.csv": _columns(
        "prompt_domain,layer,occurrences,aggregate_unresolved_rows,"
        "aggregate_complete_fraction,aggregate_seals_with_expert_unresolved,"
        "expert_sealing_misleading_cases,routing_weight_effect"
    ),
    "fallback_distribution.csv": _columns(
        "prompt_domain,projection,occurrences,rows_per_occurrence,"
        "fallback_rows_mean,fallback_rows_p50,fallback_rows_p90,"
        "fallback_rows_p95,fallback_rows_p99,fallback_rows_max,"
        "fallback_bytes_p50,fallback_bytes_p90,fallback_bytes_p95,"
        "fallback_bytes_p99,fallback_bytes_max"
    ),
    "error_budget.csv": _columns(
        "prompt_domain,layer,projection,rows,coefficient_error_mean,"
        "residual_tail_mean,arithmetic_error_mean,backend_error_mean,"
        "total_radius_mean,rounding_clearance_p10,rounding_clearance_p50,"
        "rounding_clearance_p90"
    ),
    "traffic_pareto.csv": _columns(
        "prompt_domain,projection,residency_scenario,occurrences,"
        "sealed_fraction,basis_bytes,coefficient_payload_bytes,"
        "coefficient_scale_bytes,radius_bytes,selector_bytes,mask_bytes,"
        "index_bytes,header_bytes,alignment_bytes,padding_bytes,"
        "exact_residual_logical_bytes,exact_residual_packed_bytes,"
        "exact_residual_contiguous_span_bytes,"
        "exact_residual_page_rounded_bytes,total_repair_bytes,"
        "complete_residual_bytes,byte_reduction_fraction,pareto_optimal"
    ),
    "codec_comparison.csv": _columns(
        "prompt_domain,projection,occurrences,rows_unresolved,"
        "total_repair_bytes,complete_residual_bytes,byte_reduction_fraction"
    ),
    "basis_comparison.csv": _columns(
        "prompt_domain,projection,occurrences,rows_unresolved,"
        "total_repair_bytes,complete_residual_bytes,byte_reduction_fraction"
    ),
    "precision_comparison.csv": _columns(
        "prompt_domain,projection,occurrences,rows_unresolved,"
        "coefficient_payload_bytes,coefficient_scale_bytes,"
        "coefficient_error_mean,total_repair_bytes"
    ),
    "hard_layers.csv": _columns(
        "projection,layer,occurrences,fallback_bytes,fallback_fraction,"
        "cumulative_fallback_fraction,difficulty_rank"
    ),
    "hard_experts.csv": _columns(
        "projection,layer,expert,occurrences,routing_frequency_bucket,"
        "fallback_bytes,fallback_fraction,cumulative_fallback_fraction,"
        "difficulty_rank"
    ),
    "routing_weight_strata.csv": _columns(
        "projection,routing_weight_decile,occurrences,unresolved_fraction,"
        "fallback_bytes_mean"
    ),
    "activation_norm_strata.csv": _columns(
        "projection,activation_norm_decile,occurrences,unresolved_fraction,"
        "fallback_bytes_mean"
    ),
    "context_strata.csv": _columns(
        "prompt_domain,projection,context_length_bucket,token_position_bucket,"
        "occurrences,unresolved_fraction,fallback_bytes_mean"
    ),
    "domain_generalisation.csv": _columns(
        "prompt_domain,projection,sequences,occurrences,unresolved_fraction,"
        "ci95_low,ci95_high,bytes_per_occurrence_mean,bytes_per_token_mean"
    ),
    "expert_balanced_results.csv": _columns(
        "projection,experts_observed,occurrence_weighted_unresolved_fraction,"
        "expert_balanced_unresolved_fraction,"
        "occurrence_weighted_bytes_per_occurrence,"
        "expert_balanced_bytes_per_occurrence"
    ),
    "oracle_actions.csv": _columns(
        "sequence_id,token_position,layer,expert,projection,oracle_action,"
        "chosen_action,action_cost_bytes,oracle_cost_bytes,byte_regret,"
        "action_time_seconds,oracle_time_seconds,time_regret_seconds,"
        "action_match"
    ),
    "memory_footprint.csv": _columns(
        "residency_scenario,q8fp2_base_bytes,non_expert_backbone_bytes,"
        "basis_bytes,coefficient_bytes,radius_bytes,selector_bytes,"
        "mask_index_bytes,kv_cache_bytes,scratch_bytes,total_ram_bytes,"
        "total_eventual_vram_bytes,fits_12gib"
    ),
    "nvme_io.csv": _columns(
        "stage,sequence_id,token_position,layer,projection,expert,"
        "logical_requested_bytes,contiguous_span_bytes,page_rounded_bytes,"
        "observed_read_bytes,observed_write_bytes,page_faults,elapsed_seconds"
    ),
    "resource_usage.csv": _columns(
        "stage,sequence_id,token_position,layer,projection,expert,"
        "working_set_peak_bytes,committed_virtual_bytes,"
        "system_available_bytes,page_faults,storage_read_bytes,"
        "storage_write_bytes,trace_bytes,elapsed_seconds,"
        "seconds_per_committed_token,timing_label"
    ),
    "soundness_audit.csv": _columns(
        "sequence_id,token_position,context_length,layer,expert,projection,"
        "check_name,checks,failures,status"
    ),
    "failure_reproductions.csv": _columns(
        "sequence_id,token_position,context_length,layer,expert,projection,"
        "selector,row_index,w0_hash,residual_hash,activation_hash,centre,"
        "radius,lower_endpoint,upper_endpoint,exact_reference,"
        "rounded_reference,sealed_prediction,coefficient_error,"
        "residual_tail_error,arithmetic_error,backend_error,reproduction_path"
    ),
    "resume_manifest.csv": _columns(
        "layer,projection,expert,checkpoint_key,status,started_utc,"
        "completed_utc,result_sha256,peak_memory_bytes,attempts"
    ),
}

STUDY_TABLE_SCHEMAS = MappingProxyType(_SCHEMAS)


def create_study_tables(directory: str | Path) -> None:
    """Create missing header-only tables without overwriting valid evidence."""

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    for filename, columns in STUDY_TABLE_SCHEMAS.items():
        path = root / filename
        if path.exists():
            _validate_header(path, columns)
            continue
        temporary = root / f".{filename}.tmp"
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream, lineterminator="\n").writerow(columns)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)


def _validate_header(path: Path, expected: Sequence[str]) -> None:
    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        try:
            actual = tuple(next(reader))
        except StopIteration as exc:
            raise ValueError(f"empty table file: {path}") from exc
    if actual != tuple(expected):
        raise ValueError(f"table header mismatch for {path.name}")


def write_study_rows(
    path: str | Path,
    rows: Iterable[Mapping[str, object]],
) -> None:
    """Atomically replace one table with validated, explicitly supplied rows."""

    destination = Path(path)
    try:
        columns = STUDY_TABLE_SCHEMAS[destination.name]
    except KeyError as exc:
        raise ValueError(f"unknown study table {destination.name}") from exc
    expected = set(columns)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.parent / f".{destination.name}.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=columns, lineterminator="\n"
        )
        writer.writeheader()
        for index, row in enumerate(rows):
            if set(row) != expected:
                raise ValueError(
                    f"row {index} columns differ: "
                    f"missing={sorted(expected - set(row))}, "
                    f"extra={sorted(set(row) - expected)}"
                )
            writer.writerow(row)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(destination)
