from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
import tempfile
import unittest

from rankbounds_nvme.final_report_builder import (
    FinalReportError,
    build_final_report,
)


MODEL_SHA = "a" * 64
TRACE_SHA = "b" * 64
SCIENTIFIC_SHA = "c" * 64
RUN_ID = "fixture-final-report"
COMMON = {
    "run_id": RUN_ID,
    "model_sha256": MODEL_SHA,
    "trace_manifest_sha256": TRACE_SHA,
    "split": "test",
    "evidence_grade": "genuine_activation_nvme_screening",
    "codec": "high2_centered",
    "basis_method": "activation_pca",
    "rank": 16,
    "coefficient_precision": 16,
    "target_dtype": "float32",
}


def _json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise AssertionError("fixture helper requires at least one row")
    fields: list[str] = []
    for row in rows:
        for name in row:
            if name not in fields:
                fields.append(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _row(**updates: object) -> dict[str, object]:
    return {**COMMON, **updates}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FinalReportBuilderTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.run = Path(temporary.name) / RUN_ID
        self.tables = self.run / "tables"
        self.tables.mkdir(parents=True)
        summary = {
            "schema": "rankbounds-nvme-sealing-pilot-summary-v1",
            "run_id": RUN_ID,
            "status": "held_out_test_complete",
            "complete": True,
            "validation_complete": True,
            "test_finalized_after_validation_selection": True,
            "source_kind": "authoritative_q8_0_gguf",
            "evidence_grade": "genuine_activation_nvme_screening",
            "genuine_qwen_efficacy_result": True,
            "efficacy_claim_allowed": True,
            "model_sha256": MODEL_SHA,
            "model_sha256_verified": True,
            "basis_training_sequences": [
                "train-a",
                "train-b",
                "train-c",
                "train-d",
            ],
            "test_sequences": ["test-a", "test-b"],
            "soundness_failures": 0,
            "scientific_result_sha256": SCIENTIFIC_SHA,
            "selection": {
                "schema": "rankbounds-validation-operating-point-v1",
                "selection_source_split": "validation",
                "test_observations_accessed_before_selection": 0,
                "chosen": {
                    "codec": "high2_centered",
                    "basis_method": "activation_pca",
                    "rank": 16,
                    "coefficient_precision": 16,
                    "target_dtype": "float32",
                },
            },
            "held_out_rank_diagnostic": {
                "used_for_operating_point_selection": False,
                "selection_fixed_before_test": True,
                "ranks": [0, 4, 8, 16, 32, 64],
            },
        }
        resolved = {
            "run_id": RUN_ID,
            "expected_model_sha256": MODEL_SHA,
            "evidence_grade": "genuine_activation_nvme_screening",
            "target_dtype": "float32",
            "seed": 7,
            "split_config": {
                "train": ["train-a", "train-b", "train-c", "train-d"],
                "validation": ["validation-a", "validation-b"],
                "test": ["test-a", "test-b"],
            },
            "geometry": {
                "layers": 40,
                "experts_per_token": 8,
                "hidden_size": 32,
                "expert_size": 16,
            },
        }
        provenance = {
            "model": {"sha256": MODEL_SHA},
            "traces": {
                "compact_manifest_sha256": TRACE_SHA,
                "calibration_manifest_sha256": "c" * 64,
            },
        }
        _json(self.run / "summary.json", summary)
        _json(self.run / "resolved_config.json", resolved)
        _json(self.run / "provenance.json", provenance)

        _csv(
            self.tables / "trace_coverage.csv",
            [
                _row(
                    split="train",
                    prompt_domain="all_training_domains",
                    sequences=4,
                    committed_tokens=8,
                    token_layer_records=320,
                    expert_occurrences=2560,
                    finite_fraction=1.0,
                    all_40_layers=True,
                    all_8_selected_experts=True,
                ),
                _row(
                    prompt_domain="prose",
                    sequences=2,
                    committed_tokens=2,
                    token_layer_records=80,
                    expert_occurrences=640,
                    finite_fraction=1.0,
                    all_40_layers=True,
                    all_8_selected_experts=True,
                )
            ],
        )
        _csv(
            self.tables / "instrumentation_equivalence.csv",
            [
                _row(
                    split="calibration",
                    trace_manifest_sha256="c" * 64,
                    sequence_id="test-a",
                    committed_token_ids_match=True,
                    final_checksum_match=True,
                    dropped_records=0,
                    status="pass",
                )
            ],
        )
        _csv(
            self.tables / "backend_calibration.csv",
            [
                _row(
                    split="calibration",
                    trace_manifest_sha256="c" * 64,
                    projection="gate",
                    max_abs_difference=0.001,
                    max_ulp=8,
                )
            ],
        )
        _csv(
            self.tables / "soundness_audit.csv",
            [
                _row(
                    sequence_id="ALL",
                    layer=0,
                    expert=1,
                    projection="gate",
                    check_name="all_required_checks",
                    checks=100,
                    failures=0,
                    status="pass",
                )
            ],
        )

        sealing_rows: list[dict[str, object]] = []
        sealed = {0: 10, 4: 12, 8: 14, 16: 16, 32: 20, 64: 50}
        for rank, count in sealed.items():
            for projection in ("gate", "up", "down"):
                sealing_rows.append(
                    _row(
                        rank=rank,
                        prompt_domain="prose",
                        layer=0,
                        expert=1,
                        projection=projection,
                        selector="flat_cumulative",
                        rows_evaluated=100,
                        rows_sealed=count,
                        rows_unresolved=100 - count,
                    )
                )
        _csv(self.tables / "row_sealing_by_rank.csv", sealing_rows)

        _csv(
            self.tables / "gate_up_joint_sealing.csv",
            [
                _row(
                    rank=rank,
                    prompt_domain="prose",
                    layer=0,
                    occurrences=1,
                    gate_up_fallback_rows=2 * (100 - sealed[rank]),
                )
                for rank in sealed
            ],
        )
        _csv(
            self.tables / "down_expert_sealing.csv",
            [
                _row(
                    prompt_domain="prose",
                    layer=0,
                    expert=1,
                    occurrences=2,
                    complete_vector_fraction=0.25,
                )
            ],
        )
        _csv(
            self.tables / "down_aggregate_sealing.csv",
            [
                _row(
                    rank=rank,
                    prompt_domain="prose",
                    layer=0,
                    occurrences=2,
                    aggregate_unresolved_rows=100 - sealed[rank],
                    aggregate_complete_fraction=0.5 if rank == 16 else 0.0,
                    aggregate_seals_with_expert_unresolved=1,
                    expert_sealing_misleading_cases=1,
                )
                for rank in sealed
            ],
        )
        _csv(
            self.tables / "traffic_pareto.csv",
            [
                _row(
                    prompt_domain="all",
                    projection="all_routed_projections",
                    residency_scenario="all_metadata_streamed_cold",
                    occurrences=6,
                    sealed_fraction=0.16,
                    total_repair_bytes=1000,
                    complete_residual_bytes=2000,
                    byte_reduction_fraction=0.5,
                ),
                _row(
                    rank=64,
                    coefficient_precision=64,
                    prompt_domain="all",
                    projection="all_routed_projections",
                    residency_scenario="all_metadata_streamed_cold",
                    occurrences=6,
                    sealed_fraction=0.5,
                    total_repair_bytes=900,
                    complete_residual_bytes=2000,
                    byte_reduction_fraction=0.55,
                ),
            ],
        )
        _csv(
            self.tables / "fallback_bytes_per_token.csv",
            [
                _row(
                    sequence_id="test-a",
                    token_position=0,
                    metadata_plus_fallback_bytes=500,
                ),
                _row(
                    sequence_id="test-b",
                    token_position=0,
                    metadata_plus_fallback_bytes=500,
                ),
            ],
        )
        traffic_summary = []
        for level, projection, base in (
            ("projection_occurrence", "gate", 100),
            ("projection_occurrence", "up", 110),
            ("projection_occurrence", "down", 120),
            ("selected_expert_occurrence", "all", 300),
            ("layer", "all", 400),
            ("token", "all", 500),
        ):
            traffic_summary.append(
                _row(
                    bound_grade="mathematical_sound",
                    metadata_grade="deployable_metadata",
                    aggregation_level=level,
                    projection=projection,
                    groups=2,
                    metadata_plus_fallback_bytes_p50=base,
                    metadata_plus_fallback_bytes_p90=base + 10,
                    metadata_plus_fallback_bytes_p95=base + 15,
                    metadata_plus_fallback_bytes_p99=base + 19,
                )
            )
        _csv(
            self.tables / "traffic_distribution_summary.csv",
            traffic_summary,
        )

        deficit_rows: list[dict[str, object]] = []
        for rank in (0, 4, 8, 16, 32, 64):
            for projection in ("gate", "up", "down"):
                deficit_rows.append(
                    _row(
                        rank=rank,
                        bound_grade="mathematical_sound",
                        metadata_grade="deployable_metadata",
                        layer=0,
                        projection=projection,
                        occurrences=2,
                        unresolved_rows=100 - sealed[rank],
                        centre_wrong_cell_count=10,
                        within_1_ulp_count=5 + rank // 4,
                        within_4_ulp_count=20 + rank // 4,
                        within_8_ulp_count=30 + rank // 4,
                        endpoint_deficit_local_ulps_p50_upper_bound=max(
                            1, 32 - rank / 2
                        ),
                        endpoint_deficit_local_ulps_p90_upper_bound=max(
                            2, 64 - rank / 2
                        ),
                        endpoint_deficit_local_ulps_p99_upper_bound=max(
                            4, 128 - rank / 2
                        ),
                        same_centre_required_radius_reduction_ulps_mean=max(
                            1, 16 - rank / 8
                        ),
                        previous_rank="" if rank == 0 else max(0, rank // 2),
                        comparable_unresolved_rows=0 if rank == 0 else 40,
                        deficit_reduction_from_previous_rank_ulps_mean=(
                            "" if rank == 0 else 0.25
                        ),
                        improved_count=0 if rank == 0 else 20,
                        worsened_count=0 if rank == 0 else 5,
                    )
                )
            for projection in ("gate", "up"):
                deficit_rows.append(
                    _row(
                        rank=rank,
                        coefficient_precision=64,
                        bound_grade="ideal_geometry",
                        metadata_grade="exact_float64_research_control",
                        layer=0,
                        projection=projection,
                        occurrences=2,
                        unresolved_rows=(
                            48 if rank == 64 else max(5, 80 - rank)
                        ),
                        centre_wrong_cell_count=5,
                        within_1_ulp_count=10,
                        within_4_ulp_count=20,
                        within_8_ulp_count=30,
                        endpoint_deficit_local_ulps_p50_upper_bound=max(
                            1, 20 - rank / 4
                        ),
                        endpoint_deficit_local_ulps_p90_upper_bound=max(
                            2, 40 - rank / 4
                        ),
                        endpoint_deficit_local_ulps_p99_upper_bound=max(
                            4, 80 - rank / 4
                        ),
                        same_centre_required_radius_reduction_ulps_mean=max(
                            1, 10 - rank / 8
                        ),
                        previous_rank="" if rank == 0 else max(0, rank // 2),
                        comparable_unresolved_rows=0 if rank == 0 else 20,
                        deficit_reduction_from_previous_rank_ulps_mean=(
                            "" if rank == 0 else (0.0 if rank == 64 else 1.0)
                        ),
                        improved_count=(
                            0 if rank in (0, 64) else 15
                        ),
                        worsened_count=(
                            0 if rank in (0, 64) else 1
                        ),
                    )
                )
        _csv(self.tables / "seal_deficit_by_rank.csv", deficit_rows)
        _csv(
            self.tables / "evidence_availability_supplemental.csv",
            [
                _row(
                    split="all",
                    codec="not_applicable",
                    basis_method="not_applicable",
                    rank=-1,
                    coefficient_precision=-1,
                    artifact="seal_deficit_overall_by_rank.csv",
                    status="unavailable",
                    reason="controlled fixture explicitly lacks pooled histogram",
                    source="controlled_fixture",
                )
            ],
        )
        _csv(
            self.tables / "ideal_vs_deployable.csv",
            [
                _row(
                    rank=64,
                    coefficient_precision=64,
                    sequence_id=sequence,
                    token_position=0,
                    layer=0,
                    expert=1,
                    projection=projection,
                    ideal_total_repair_bytes=125,
                )
                for sequence in ("test-a", "test-b")
                for projection in ("gate", "up")
            ],
        )
        _csv(
            self.tables / "hard_layers.csv",
            [
                _row(
                    projection=projection,
                    layer=0,
                    fallback_bytes=100,
                )
                for projection in ("gate", "up", "down")
            ],
        )
        _csv(
            self.tables / "hard_experts.csv",
            [
                _row(
                    projection=projection,
                    layer=0,
                    expert=1,
                    fallback_bytes=100,
                )
                for projection in ("gate", "up", "down")
            ],
        )
        _csv(
            self.tables / "error_budget.csv",
            [
                _row(
                    prompt_domain="prose",
                    layer=0,
                    projection="gate",
                    rows=100,
                    coefficient_error_mean=0.1,
                    residual_tail_mean=5.0,
                    arithmetic_error_mean=0.01,
                    backend_error_mean=0.0,
                    rounding_clearance_p10=-2,
                    rounding_clearance_p50=-1,
                )
            ],
        )
        _csv(
            self.tables / "codec_comparison.csv",
            [
                _row(
                    split="validation",
                    prompt_domain="prose",
                    projection="all",
                    total_repair_bytes=1000,
                    complete_residual_bytes=2000,
                )
            ],
        )
        _csv(
            self.tables / "basis_comparison.csv",
            [
                _row(
                    split="validation",
                    basis_method=basis,
                    prompt_domain="prose",
                    projection="all",
                    total_repair_bytes=total,
                    complete_residual_bytes=2000,
                )
                for basis, total in (
                    ("activation_pca", 1000),
                    ("random_control", 1200),
                )
            ],
        )
        _csv(
            self.tables / "memory_footprint.csv",
            [
                _row(
                    split="all",
                    codec="all",
                    basis_method="all",
                    rank=-1,
                    coefficient_precision=-1,
                    residency_scenario="component_complete",
                    q8fp2_base_bytes=10 * 1024**3,
                    non_expert_backbone_bytes=2 * 1024**3,
                    basis_bytes=100,
                    coefficient_bytes=200,
                    radius_bytes=300,
                    selector_bytes=0,
                    mask_index_bytes=100,
                    kv_cache_bytes=1024**3,
                    scratch_bytes=1024**3,
                    total_ram_bytes=14 * 1024**3,
                    total_eventual_vram_bytes=14 * 1024**3,
                    fits_12gib=False,
                )
            ],
        )
        _csv(
            self.tables / "oracle_actions.csv",
            [
                _row(
                    sequence_id="test-a",
                    token_position=0,
                    layer=0,
                    expert=1,
                    projection="gate",
                    oracle_action="fetch_exact_residual_rows",
                    chosen_action="fetch_exact_residual_rows",
                )
            ],
        )
        _csv(
            self.tables / "resource_usage.csv",
            [
                _row(
                    stage="capture",
                    working_set_peak_bytes=14 * 1024**3,
                    committed_virtual_bytes=16 * 1024**3,
                    system_available_bytes=12 * 1024**3,
                    page_faults=100,
                    storage_read_bytes=1000,
                    storage_write_bytes=100,
                    timing_label="low_memory_nvme_experiment_timing",
                )
            ],
        )
        _csv(
            self.tables / "nvme_io.csv",
            [
                _row(
                    stage="evaluation",
                    logical_requested_bytes=1000,
                    observed_read_bytes="",
                )
            ],
        )

    def _install_pooled_deficit(self) -> None:
        previous = {0: "", 4: 0, 8: 4, 16: 8, 32: 16, 64: 32}
        sealed = {0: 10, 4: 12, 8: 14, 16: 16, 32: 20, 64: 50}
        rows: list[dict[str, object]] = []
        for grade, precision, projections in (
            (
                "mathematical_sound",
                16,
                ("gate", "up", "down", "gate_up_pooled_rows"),
            ),
            (
                "ideal_geometry",
                64,
                ("gate", "up", "gate_up_pooled_rows"),
            ),
        ):
            for rank in (0, 4, 8, 16, 32, 64):
                for projection in projections:
                    single = projection != "gate_up_pooled_rows"
                    base_unresolved = (
                        100 - sealed[rank]
                        if grade == "mathematical_sound"
                        else (
                            48 if rank == 64 else max(5, 80 - rank)
                        )
                    )
                    unresolved = base_unresolved if single else 2 * base_unresolved
                    centre_wrong = min(10, unresolved)
                    comparable = 0 if rank == 0 else unresolved
                    stalled_ideal_tail = (
                        grade == "ideal_geometry" and rank == 64
                    )
                    improved = (
                        0 if stalled_ideal_tail else comparable // 2
                    )
                    worsened = (
                        0
                        if comparable == 0 or stalled_ideal_tail
                        else 1
                    )
                    unchanged = comparable - improved - worsened
                    p50 = 1000.0 + rank
                    p90 = p50 + 10.0
                    p95 = p50 + 20.0
                    p99 = p50 + 30.0
                    rows.append(
                        _row(
                            rank=rank,
                            coefficient_precision=precision,
                            bound_grade=grade,
                            metadata_grade=(
                                "deployable_metadata"
                                if grade == "mathematical_sound"
                                else "exact_float64_research_control"
                            ),
                            projection=projection,
                            projection_rollup=(
                                "single_projection"
                                if single
                                else "concatenated_projection_row_populations"
                            ),
                            source_projections=(
                                projection if single else "gate+up"
                            ),
                            layers=40,
                            occurrences=640,
                            unresolved_rows=unresolved,
                            rows_unresolved=unresolved,
                            centre_correct_cell_count=(
                                unresolved - centre_wrong
                            ),
                            centre_wrong_cell_count=centre_wrong,
                            centre_wrong_fraction=(
                                centre_wrong / unresolved
                                if unresolved
                                else 0
                            ),
                            not_rescuable_by_same_centre_radius_shrink_count=(
                                centre_wrong
                            ),
                            endpoint_deficit_local_ulps_p50=p50,
                            endpoint_deficit_local_ulps_p50_lower_bound=p50 - 1,
                            endpoint_deficit_local_ulps_p50_upper_bound=p50,
                            endpoint_deficit_local_ulps_p90=p90,
                            endpoint_deficit_local_ulps_p90_lower_bound=p90 - 1,
                            endpoint_deficit_local_ulps_p90_upper_bound=p90,
                            endpoint_deficit_local_ulps_p95=p95,
                            endpoint_deficit_local_ulps_p95_lower_bound=p95 - 1,
                            endpoint_deficit_local_ulps_p95_upper_bound=p95,
                            endpoint_deficit_local_ulps_p99=p99,
                            endpoint_deficit_local_ulps_p99_lower_bound=p99 - 1,
                            endpoint_deficit_local_ulps_p99_upper_bound=p99,
                            within_1_ulp_count=min(5, unresolved),
                            fraction_within_1_ulp=(
                                min(5, unresolved) / unresolved
                                if unresolved
                                else 0
                            ),
                            within_4_ulp_count=min(10, unresolved),
                            fraction_within_4_ulp=(
                                min(10, unresolved) / unresolved
                                if unresolved
                                else 0
                            ),
                            within_8_ulp_count=min(20, unresolved),
                            fraction_within_8_ulp=(
                                min(20, unresolved) / unresolved
                                if unresolved
                                else 0
                            ),
                            same_centre_required_radius_reduction_ulps_mean=5,
                            previous_rank=previous[rank],
                            comparable_unresolved_rows=comparable,
                            deficit_reduction_from_previous_rank_ulps_mean=(
                                ""
                                if rank == 0
                                else (0.0 if stalled_ideal_tail else 1.0)
                            ),
                            deficit_reduction_from_previous_rank_ulps_min=(
                                "" if rank == 0 else 0.0
                            ),
                            deficit_reduction_from_previous_rank_ulps_max=(
                                "" if rank == 0 else 2.0
                            ),
                            improved_count=improved,
                            unchanged_count=unchanged,
                            worsened_count=worsened,
                            improved_fraction=(
                                improved / comparable if comparable else ""
                            ),
                            worsened_fraction=(
                                worsened / comparable if comparable else ""
                            ),
                        )
                    )
        _csv(self.tables / "seal_deficit_overall_by_rank.csv", rows)
        _csv(
            self.tables / "evidence_availability_supplemental.csv",
            [
                _row(
                    split="all",
                    codec="not_applicable",
                    basis_method="not_applicable",
                    rank=-1,
                    coefficient_precision=-1,
                    artifact="seal_deficit_overall_by_rank.csv",
                    status="available",
                    reason="authenticated pooled fixture",
                    source="controlled_fixture",
                )
            ],
        )

    def test_builds_answers_deficit_diagnostic_and_preserves_sources(self) -> None:
        source_paths = [
            self.run / "summary.json",
            self.run / "resolved_config.json",
            self.run / "provenance.json",
            *self.tables.glob("*.csv"),
        ]
        before = {path: _sha(path) for path in source_paths}
        emitted = build_final_report(self.run)
        self.assertEqual(
            set(emitted), {"REPORT.md", "STATUS.md", "summary_enhanced.json"}
        )
        self.assertEqual(before, {path: _sha(path) for path in source_paths})

        report = emitted["REPORT.md"].read_text(encoding="utf-8")
        self.assertEqual(report.rstrip().splitlines()[-1], "MARGINAL")
        self.assertEqual(
            len(re.findall(r"^### (?:[1-9]|1[0-6])\.", report, re.MULTILINE)),
            16,
        )
        self.assertIn("How far unsealed rows were from sealing", report)
        self.assertIn("Centre wrong", report)
        self.assertIn("Mean Δ deficit ULP", report)
        self.assertIn("post-selection held-out diagnostic", report)
        self.assertIn("screening-level", report)
        self.assertIn("More-rank assessment:", report)
        self.assertIn(
            "Merely extending the same rank sequence is not supported", report
        )
        self.assertIn("4 whole training sequences × 2 committed", report)
        self.assertIn("8 authenticated `x_gu` samples per layer", report)
        self.assertIn("direction above 8", report)
        self.assertIn("64 authenticated `x_down` samples per layer", report)
        self.assertIn("gate/up rank-8→64 tail", report)
        self.assertIn(
            "cannot be treated as evidence against a better-trained high-rank",
            report,
        )
        self.assertIn(
            "merely appending the current deterministic completion directions "
            "is ineffective",
            report,
        )

        enhanced = json.loads(
            emitted["summary_enhanced.json"].read_text(encoding="utf-8")
        )
        self.assertEqual(enhanced["primary_verdict"], "MARGINAL")
        self.assertEqual(
            enhanced["source_scientific_result_sha256"], SCIENTIFIC_SHA
        )
        self.assertTrue(enhanced["source_evidence_preserved"])
        self.assertEqual(
            enhanced["held_out_rank_curve_role"],
            "post_selection_diagnostic_not_used_for_operating_point_selection",
        )
        self.assertTrue(enhanced["seal_deficit_by_rank"])
        self.assertTrue(enhanced["seal_deficit_source"]["fallback_used"])
        self.assertEqual(enhanced["soundness"]["failures"], 0)
        self.assertEqual(
            enhanced["more_rank_assessment"]["classification"],
            "observed_decay_does_not_support_more_rank",
        )
        support = enhanced["activation_pca_data_support"]
        self.assertEqual(support["training_sequences"], 4)
        self.assertEqual(support["training_committed_tokens"], 8)
        self.assertEqual(support["gate_up_max_data_supported_directions"], 8)
        self.assertEqual(support["down_max_data_supported_directions"], 64)
        self.assertEqual(support["maximum_held_out_diagnostic_rank"], 64)

    def test_refuses_incomplete_run_before_writing_outputs(self) -> None:
        summary_path = self.run / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["test_finalized_after_validation_selection"] = False
        _json(summary_path, summary)
        with self.assertRaisesRegex(FinalReportError, "requires complete"):
            build_final_report(self.run)
        self.assertFalse((self.run / "summary_enhanced.json").exists())

    def test_refuses_any_soundness_failure(self) -> None:
        _csv(
            self.tables / "soundness_audit.csv",
            [
                _row(
                    check_name="sealed_value_matches_reference",
                    checks=1,
                    failures=1,
                    status="fail",
                )
            ],
        )
        with self.assertRaisesRegex(FinalReportError, "soundness"):
            build_final_report(self.run)
        self.assertFalse((self.run / "REPORT.md").exists())

    def test_marks_optional_down_aggregate_unavailable(self) -> None:
        (self.tables / "down_aggregate_sealing.csv").unlink()
        emitted = build_final_report(self.run)
        report = emitted["REPORT.md"].read_text(encoding="utf-8")
        self.assertIn(
            "Unavailable: routed down-aggregate evidence was not produced.",
            report,
        )
        self.assertEqual(report.rstrip().splitlines()[-1], "MARGINAL")

    def test_prefers_true_pooled_deficit_and_emits_all_rollups(self) -> None:
        self._install_pooled_deficit()
        emitted = build_final_report(self.run)
        report = emitted["REPORT.md"].read_text(encoding="utf-8")
        self.assertIn("true all-layer pooled", report)
        self.assertIn("`gate_up_pooled_rows`", report)
        self.assertNotIn(
            "displayed quantiles are fallback medians", report
        )
        enhanced = json.loads(
            emitted["summary_enhanced.json"].read_text(encoding="utf-8")
        )
        self.assertFalse(enhanced["seal_deficit_source"]["fallback_used"])
        self.assertEqual(
            enhanced["seal_deficit_source"]["artifact"],
            "seal_deficit_overall_by_rank.csv",
        )
        selected = [
            row
            for row in enhanced["seal_deficit_by_rank"]
            if row["bound_grade"] == "mathematical_sound"
            and row["rank"] == 16
        ]
        self.assertEqual(
            {row["projection"] for row in selected},
            {"gate", "up", "down", "gate_up_pooled_rows"},
        )
        self.assertTrue(
            all(row["p50_upper_ulps"] == 1016.0 for row in selected)
        )
        self.assertTrue(
            all(
                row["quantile_scope"]
                == "true_all_layer_pooled_conservative_histogram_upper_bound"
                for row in selected
            )
        )

    def test_refuses_silent_layer_summary_fallback(self) -> None:
        (self.tables / "evidence_availability_supplemental.csv").unlink()
        with self.assertRaisesRegex(
            FinalReportError, "without an explicit unavailable"
        ):
            build_final_report(self.run)
        self.assertFalse((self.run / "REPORT.md").exists())

    def test_refuses_to_hardcode_missing_training_rank_support(self) -> None:
        _csv(
            self.tables / "trace_coverage.csv",
            [
                _row(
                    prompt_domain="prose",
                    sequences=2,
                    committed_tokens=2,
                    token_layer_records=80,
                    expert_occurrences=640,
                    finite_fraction=1.0,
                    all_40_layers=True,
                    all_8_selected_experts=True,
                )
            ],
        )
        with self.assertRaisesRegex(
            FinalReportError, "cannot authenticate activation-PCA data rank"
        ):
            build_final_report(self.run)
        self.assertFalse((self.run / "REPORT.md").exists())

    def test_refuses_inconsistent_training_trace_rank_support(self) -> None:
        _csv(
            self.tables / "trace_coverage.csv",
            [
                _row(
                    split="train",
                    prompt_domain="all_training_domains",
                    sequences=4,
                    committed_tokens=8,
                    token_layer_records=319,
                    expert_occurrences=2560,
                    finite_fraction=1.0,
                    all_40_layers=True,
                    all_8_selected_experts=True,
                ),
                _row(
                    prompt_domain="prose",
                    sequences=2,
                    committed_tokens=2,
                    token_layer_records=80,
                    expert_occurrences=640,
                    finite_fraction=1.0,
                    all_40_layers=True,
                    all_8_selected_experts=True,
                ),
            ],
        )
        with self.assertRaisesRegex(
            FinalReportError, "token-layer records do not equal"
        ):
            build_final_report(self.run)
        self.assertFalse((self.run / "REPORT.md").exists())


if __name__ == "__main__":
    unittest.main()
