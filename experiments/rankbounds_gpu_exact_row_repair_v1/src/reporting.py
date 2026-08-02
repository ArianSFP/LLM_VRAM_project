"""Schema-first reporting helpers with explicit unavailable rows.

No scientific value is synthesized.  Until a run supplies authenticated
observations, each required table receives one status row whose numeric fields
are blank and whose reason is ``stage_not_executed``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable, Mapping

try:
    from .common import EXPECTED_MODEL_SHA256, SOURCE_COMMIT, WORK_DIR, write_csv, write_json
    from .gpu_execution_model import execution_manifest
    from .traffic_accounting import baseline_manifest
except ImportError:
    from common import EXPECTED_MODEL_SHA256, SOURCE_COMMIT, WORK_DIR, write_csv, write_json  # type: ignore
    from gpu_execution_model import execution_manifest  # type: ignore
    from traffic_accounting import baseline_manifest  # type: ignore


COMMON_COLUMNS: tuple[str, ...] = (
    "run_id",
    "source_commit",
    "model_sha256",
    "trace_sha256",
    "split",
    "sequence",
    "token",
    "layer",
    "row",
    "selected_expert_set_order",
    "evidence_grade",
    "sealing_location",
    "block_width",
    "norm_encoding",
    "refinement_stage",
    "target_dtype",
    "ambiguity_status",
    "containment_status",
    "heldout_opened",
    "status",
    "unavailable_reason",
)


TABLE_EXTRA_COLUMNS: Mapping[str, tuple[str, ...]] = {
    "source_integrity.csv": ("path", "before_sha256", "after_sha256", "unchanged"),
    "gate_a_replay.csv": ("contract_sha256", "comparison_count", "max_abs_error", "max_rel_error", "max_ulp", "decision"),
    "cache_forward_alignment.csv": ("operation", "empirical_dtype", "reference_dtype", "agreement", "decision"),
    "trace_capability_matrix.csv": ("quantity", "available", "authenticated", "dtype", "shape", "stride", "semantic_validation"),
    "down_row_inventory.csv": ("expert", "tensor_name", "q8_blocks", "q8_bytes", "scale_bytes", "code_bytes"),
    "norm_metadata_inventory.csv": ("block_count", "norm_count", "logical_bytes", "static_bytes", "decode_underestimates"),
    "rounding_cell_audit.csv": ("stored_word", "lower_boundary", "upper_boundary", "lower_closed", "upper_closed", "ftz_daz"),
    "per_expert_sealing.csv": ("expert", "ambiguous_count", "ambiguity_fraction", "zero_repair", "slack"),
    "routed_aggregate_sealing.csv": ("ambiguous_count", "ambiguity_fraction", "zero_repair", "slack", "improvement_from_expert"),
    "post_residual_sealing.csv": ("ambiguous_count", "ambiguity_fraction", "zero_repair", "slack", "improvement_from_aggregate"),
    "ambiguity_by_layer_stage.csv": ("ambiguous_count", "ambiguity_fraction", "mean", "p50", "p90", "p95", "p99", "maximum"),
    "ambiguity_by_token.csv": ("sum_ambiguous_rows", "mean_layer_fraction", "max_layer_fraction", "exact_row_bytes", "metadata_bytes", "page_bytes"),
    "zero_repair_layers.csv": ("zero_repair", "zero_repair_fraction"),
    "sealing_slack.csv": ("centre", "radius", "clearance", "sealing_slack", "centre_cell_status", "failure_class"),
    "cancellation_decomposition.csv": ("expert", "input_block", "b0", "b1", "b2", "b3", "g_within_block", "g_cross_block", "g_cross_expert", "g_total"),
    "cancellation_by_layer.csv": ("b0", "b1", "b2", "b3", "within_block_gain", "cross_block_gain", "cross_expert_gain", "total_gain"),
    "residual_addition_effect.csv": ("ambiguous_before_z", "ambiguous_after_z", "cell_shift_effect", "width_effect"),
    "d4_refinement.csv": ("rows_entering", "rows_sealed", "rows_surviving", "payload_bytes", "page_bytes", "signed_centre_change", "radius_reduction"),
    "d6_refinement.csv": ("rows_entering", "rows_sealed", "rows_surviving", "payload_bytes", "page_bytes", "signed_centre_change", "radius_reduction"),
    "exact_block_refinement.csv": ("policy", "expert", "input_block", "blocks_fetched", "payload_bytes", "page_bytes", "signed_centre_change", "radius_reduction"),
    "exact_row_fallback.csv": ("expert_rows_fetched", "logical_bytes", "page_bytes", "fallback_word", "authoritative_word", "word_match"),
    "mixed_vector_audit.csv": ("sealed_count", "repaired_count", "accounted_count", "mismatch_count", "exact_match"),
    "codebook_results.csv": ("codebook_size", "codebook_block_width", "stages", "ambiguity_fraction", "fallback_bytes", "benefit_per_static_gib"),
    "codebook_storage.csv": ("codebook_size", "codebook_block_width", "lookup_bytes", "static_bytes", "static_gib"),
    "row_runs.csv": ("ambiguous_count", "contiguous_runs", "mean_run_length", "p95_run_length"),
    "tile_occupancy.csv": ("tile_rows", "occupied_tiles", "total_tiles", "mean_occupancy", "p95_occupancy"),
    "page_traffic.csv": ("layout", "useful_bytes", "requested_bytes", "distinct_4k_pages", "page_bytes", "distinct_64k_extents", "extent_bytes", "read_amplification"),
    "runtime_traffic.csv": ("metadata_bytes", "signed_refinement_bytes", "exact_row_bytes", "logical_bytes", "dma_bytes", "page_bytes", "ratio_to_six_bit", "ratio_to_q8"),
    "static_storage.csv": ("component", "logical_bytes", "aligned_bytes", "gib"),
    "storage_pareto.csv": ("operating_point", "static_gib", "runtime_bytes", "runtime_bytes_saved", "bytes_saved_per_static_gib"),
    "gpu_kernel_results.csv": ("kernel_id", "kernel_name", "hardware", "kernel_time_ms", "h2d_time_ms", "compaction_time_ms", "occupancy", "effective_bytes", "rows_repaired"),
    "confidence_intervals.csv": ("metric", "estimate", "lower_95", "upper_95", "replicates", "seed", "cluster_unit"),
    "validation_selection.csv": ("candidate", "metric", "value", "selected", "selection_reason"),
    "frozen_operating_point.csv": ("field", "value", "freeze_sha256", "frozen"),
    "heldout_results.csv": ("metric", "estimate", "lower_95", "upper_95"),
    "resource_usage.csv": ("stage", "hardware", "wall_seconds", "cpu_seconds", "peak_ram_bytes", "peak_vram_bytes", "read_bytes", "written_bytes", "billable_cost"),
    "soundness_audit.csv": ("check", "failure_count", "pass", "affected_evidence_grade"),
    "failure_reproductions.csv": ("failure_id", "routing_weights", "centre", "radius", "lower_endpoint", "upper_endpoint", "authoritative_value", "rounded_prediction", "database_sha256", "reproduction_command"),
}


def unavailable_row(*, run_id: str = "not_run", reason: str = "stage_not_executed") -> dict[str, str]:
    """A status row with no fabricated numeric measurements."""

    return {
        "run_id": run_id,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "trace_sha256": "UNAVAILABLE",
        "split": "UNAVAILABLE",
        "sequence": "UNAVAILABLE",
        "token": "UNAVAILABLE",
        "layer": "UNAVAILABLE",
        "row": "UNAVAILABLE",
        "selected_expert_set_order": "UNAVAILABLE",
        "evidence_grade": "UNAVAILABLE",
        "sealing_location": "UNAVAILABLE",
        "block_width": "UNAVAILABLE",
        "norm_encoding": "UNAVAILABLE",
        "refinement_stage": "UNAVAILABLE",
        "target_dtype": "UNAVAILABLE",
        "ambiguity_status": "UNAVAILABLE",
        "containment_status": "UNAVAILABLE",
        "heldout_opened": "false",
        "status": "UNAVAILABLE_NOT_RUN",
        "unavailable_reason": reason,
    }


def _has_observations(path: Path) -> bool:
    if not path.exists():
        return False
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return any(row.get("status") not in {"", "UNAVAILABLE_NOT_RUN"} for row in rows)


def scaffold_required_tables(
    output_dir: Path,
    *,
    run_id: str = "not_run",
    reason: str = "stage_not_executed",
    preserve_observations: bool = True,
) -> tuple[Path, ...]:
    """Create every required CSV with an honest status row.

    Existing tables containing observations are never overwritten by default.
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for filename, extra_columns in TABLE_EXTRA_COLUMNS.items():
        path = output_dir / filename
        if preserve_observations and _has_observations(path):
            continue
        columns = COMMON_COLUMNS + tuple(column for column in extra_columns if column not in COMMON_COLUMNS)
        write_csv(path, columns, [unavailable_row(run_id=run_id, reason=reason)])
        written.append(path)
    return tuple(written)


def required_table_schema() -> dict[str, object]:
    return {
        "schema": "rankbounds-required-table-schema-v1",
        "common_columns": list(COMMON_COLUMNS),
        "tables": {
            filename: list(COMMON_COLUMNS + extras)
            for filename, extras in sorted(TABLE_EXTRA_COLUMNS.items())
        },
        "unavailable_numeric_policy": "blank; never numeric zero",
        "status_row_policy": "UNAVAILABLE_NOT_RUN until an authenticated stage writes observations",
    }


def generate_system_accounting_artifacts(work_dir: Path = WORK_DIR) -> dict[str, object]:
    table_dir = work_dir / "artifacts" / "tables"
    written = scaffold_required_tables(table_dir)
    schema = required_table_schema()
    traffic = baseline_manifest()
    gpu = execution_manifest()
    write_json(work_dir / "artifacts" / "required_table_schema.json", schema)
    write_json(work_dir / "artifacts" / "traffic_baselines.json", traffic)
    write_json(work_dir / "artifacts" / "gpu_execution_model.json", gpu)
    summary = {
        "schema": "rankbounds-systems-accounting-summary-v1",
        "status": "contracts_and_geometry_only_scientific_runs_not_executed",
        "scientific_result_claimed": False,
        "required_tables": len(TABLE_EXTRA_COLUMNS),
        "table_scaffolds_written": len(written),
        "traffic_baseline": traffic,
        "gpu_execution_contract_valid": gpu["contract_valid"],
        "gpu_proof_of_concept_executed": False,
        "heldout_opened": False,
    }
    write_json(work_dir / "artifacts" / "systems_accounting_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=WORK_DIR)
    args = parser.parse_args(argv)
    summary = generate_system_accounting_artifacts(args.work_dir.resolve())
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

