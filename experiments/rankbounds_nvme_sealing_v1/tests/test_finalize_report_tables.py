from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import rankbounds_nvme.finalize_report_tables as finalizer_module
from rankbounds_nvme.finalize_report_tables import (
    FINAL_SOUNDNESS_COLUMNS,
    FinalizationError,
    SOUNDNESS_CHECKS,
    consolidate_soundness,
    finalize_report_tables,
)
from rankbounds_nvme.study_tables import (
    COMMON_KEYS,
    STUDY_TABLE_SCHEMAS,
    create_study_tables,
    write_study_rows,
)
from rankbounds_nvme.tables import (
    TABLE_SCHEMAS,
    read_table,
    write_rows_atomic,
)


MODEL_SHA = hashlib.sha256(b"authoritative fixture model").hexdigest()
COMPACT_SHA = hashlib.sha256(b"compact fixture trace").hexdigest()
CALIBRATION_SHA = hashlib.sha256(b"calibration fixture trace").hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _hash_tree(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


class FinalizeReportTablesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.run = self.root / "target_run"
        self.tables = self.run / "tables"
        self.output = self.root / "staged"
        self.backend = self.root / "superseded_backend_run"
        self._create_target_run()
        self._create_study_evidence()
        self.unit_t20 = self._create_unit_t20()
        self.explicit = self._create_explicit_soundness()
        self.full_rank = self._create_full_rank()
        self.capture = self._create_capture_manifest()
        self._create_backend_source()

    @staticmethod
    def _common(
        *,
        split: str = "test",
        method: str = "activation_pca",
        rank: object = 4,
        precision: object = 64,
    ) -> dict[str, object]:
        return {
            "run_id": "target_run",
            "model_sha256": MODEL_SHA,
            "trace_manifest_sha256": COMPACT_SHA,
            "split": split,
            "evidence_grade": "controlled_finalizer_fixture",
            "codec": "high2_centered",
            "basis_method": method,
            "rank": rank,
            "coefficient_precision": precision,
            "target_dtype": "float32",
        }

    def _row(self, filename: str, **values: object) -> dict[str, object]:
        row = {column: "" for column in STUDY_TABLE_SCHEMAS[filename]}
        row.update(self._common())
        row.update(values)
        return row

    def _create_target_run(self) -> None:
        self.run.mkdir(parents=True)
        _write_json(
            self.run / "resolved_config.json",
            {
                "run_id": "target_run",
                "expected_model_sha256": MODEL_SHA,
                "evidence_grade": "controlled_finalizer_fixture",
                "target_dtype": "float32",
                "split_config": {
                    "train": ["train-a"],
                    "validation": ["validation-a"],
                    "test": ["test-a"],
                },
            },
        )
        _write_json(
            self.run / "provenance.json",
            {
                "model": {"sha256": MODEL_SHA},
                "traces": {
                    "compact_manifest_sha256": COMPACT_SHA,
                    "calibration_manifest_sha256": CALIBRATION_SHA,
                },
                "corpus": {"whole_sequence_splits": True},
            },
        )
        trace_summary = {
            "format": "rankbounds-qwen-trace-v2",
            "finite_fraction": 1.0,
            "layers": list(range(40)),
            "records": 40,
        }
        _write_json(
            self.run / "summary.json",
            {
                "run_id": "target_run",
                "model_sha256": MODEL_SHA,
                "evidence_grade": "controlled_finalizer_fixture",
                "complete": True,
                "validation_complete": True,
                "test_finalized_after_validation_selection": True,
                "all_declared_layers_captured": True,
                "all_selected_experts_per_record_captured": True,
                "compact_trace": trace_summary,
                "calibration_trace": trace_summary,
            },
        )

    def _create_study_evidence(self) -> None:
        create_study_tables(self.tables)
        write_study_rows(
            self.tables / "trace_coverage.csv",
            [
                self._row(
                    "trace_coverage.csv",
                    prompt_domain="fixture",
                    sequences=1,
                    committed_tokens=1,
                    token_layer_records=40,
                    expert_occurrences=320,
                    distinct_experts=8,
                    expert_coverage_fraction=8 / 256,
                    context_min=3,
                    context_p50=3,
                    context_max=3,
                    finite_fraction=1,
                    all_40_layers=True,
                    all_8_selected_experts=True,
                )
            ],
        )
        write_study_rows(
            self.tables / "row_sealing_by_rank.csv",
            [
                self._row(
                    "row_sealing_by_rank.csv",
                    prompt_domain="fixture",
                    layer=0,
                    expert=7,
                    projection="gate",
                    selector="flat_cumulative",
                    rows_evaluated=4,
                    rows_sealed=3,
                    rows_unresolved=1,
                    unresolved_fraction=0.25,
                    ci95_low=0.1,
                    ci95_high=0.4,
                    radius_ulps_mean=2,
                    radius_ulps_p50=1,
                    radius_ulps_p90=3,
                    radius_ulps_p95=4,
                    radius_ulps_p99=5,
                    radius_ulps_max=6,
                    clearance_mean=0,
                    clearance_p10=0,
                    clearance_p50=0,
                    clearance_p90=0,
                    clearance_min=0,
                    rho_mean=1,
                    rho_p50=1,
                    rho_p90=1,
                    rho_p99=1,
                    x_perp_mean=1,
                    x_perp_p50=1,
                    x_perp_p90=1,
                    x_perp_p99=1,
                    coefficient_error_mean=0,
                    residual_tail_mean=1,
                    arithmetic_error_mean=0,
                    backend_error_mean=0,
                )
            ],
        )
        write_study_rows(
            self.tables / "complete_vector_sealing.csv",
            [
                self._row(
                    "complete_vector_sealing.csv",
                    prompt_domain="fixture",
                    layer=0,
                    projection="gate",
                    occurrences=1,
                    zero_fallback_fraction=0,
                    complete_vector_seal_fraction=0,
                    first_complete_rank="exact_residual_row",
                    unresolved_rows_mean=1,
                    unresolved_rows_p50=1,
                    unresolved_rows_p90=1,
                    unresolved_rows_p95=1,
                    unresolved_rows_p99=1,
                    unresolved_rows_max=1,
                    metadata_bytes=10,
                    fallback_bytes=20,
                    total_repair_bytes=30,
                    ideal_deployable_metadata_gap=0,
                )
            ],
        )
        write_study_rows(
            self.tables / "fallback_distribution.csv",
            [
                self._row(
                    "fallback_distribution.csv",
                    prompt_domain="fixture",
                    projection="gate",
                    occurrences=1,
                    rows_per_occurrence=4,
                    fallback_rows_mean=1,
                    fallback_rows_p50=1,
                    fallback_rows_p90=1,
                    fallback_rows_p95=1,
                    fallback_rows_p99=1,
                    fallback_rows_max=1,
                    fallback_bytes_p50=20,
                    fallback_bytes_p90=20,
                    fallback_bytes_p95=20,
                    fallback_bytes_p99=20,
                    fallback_bytes_max=20,
                )
            ],
        )
        write_study_rows(
            self.tables / "error_budget.csv",
            [
                self._row(
                    "error_budget.csv",
                    prompt_domain="fixture",
                    layer=0,
                    projection="gate",
                    rows=4,
                    coefficient_error_mean=0,
                    residual_tail_mean=1,
                    arithmetic_error_mean=0.1,
                    backend_error_mean=0,
                    total_radius_mean=1.1,
                    rounding_clearance_p10=-1,
                    rounding_clearance_p50=-0.5,
                    rounding_clearance_p90=0,
                )
            ],
        )
        write_study_rows(
            self.tables / "traffic_pareto.csv",
            [
                self._row(
                    "traffic_pareto.csv",
                    prompt_domain="fixture",
                    projection="gate",
                    residency_scenario="cold",
                    occurrences=1,
                    sealed_fraction=0.75,
                    basis_bytes=100,
                    coefficient_payload_bytes=20,
                    coefficient_scale_bytes=4,
                    radius_bytes=32,
                    selector_bytes=0,
                    mask_bytes=1,
                    index_bytes=2,
                    header_bytes=64,
                    alignment_bytes=0,
                    padding_bytes=0,
                    exact_residual_logical_bytes=20,
                    exact_residual_packed_bytes=20,
                    exact_residual_contiguous_span_bytes=32,
                    exact_residual_page_rounded_bytes=4096,
                    total_repair_bytes=243,
                    complete_residual_bytes=786432,
                    byte_reduction_fraction=0.99,
                    pareto_optimal=True,
                )
            ],
        )
        pilot_checks = (
            "q8_w0_residual_reconstruction",
            "cauchy_schwarz_interval",
            "tail_radius_monotonic",
            "sealed_value_matches_reference",
            "exact_row_fallback_matches_reference",
        )
        write_study_rows(
            self.tables / "soundness_audit.csv",
            [
                self._row(
                    "soundness_audit.csv",
                    sequence_id="ALL_IN_GROUP",
                    token_position=-1,
                    context_length=-1,
                    layer=0,
                    expert=7,
                    projection="gate",
                    check_name=check,
                    checks=4,
                    failures=0,
                    status="pass",
                )
                for check in pilot_checks
            ],
        )

    def _create_unit_t20(self) -> Path:
        path = self.root / "unit_evidence" / "T20_soundness_audit.csv"
        rows = []
        for check in (
            "q8_reconstruction",
            "orthogonality",
            "rounding_midpoint_cases",
            "fallback_mixed_mask",
            "aggregate_interval_contains_reference",
        ):
            row = {column: "" for column in TABLE_SCHEMAS["T20"].columns}
            row.update(
                {
                    "check": check,
                    "projection": "controlled_synthetic_unit",
                    "codec": "not_applicable",
                    "method": "unit",
                    "rank": 0,
                    "precision": 64,
                    "cases": 3,
                    "failures": 0,
                    "worst_violation": 0,
                    "status": "pass",
                    "notes": f"executed unit evidence for {check}",
                }
            )
            rows.append(row)
        write_rows_atomic(path.parent, "T20", rows)
        return path

    def _create_explicit_soundness(self) -> Path:
        path = self.root / "unit_evidence" / "explicit.json"
        _write_json(
            path,
            {
                "schema": "rankbounds-soundness-evidence-v1",
                "model_sha256": MODEL_SHA,
                "evidence_scope": "executed_preflight_fixture",
                "checks": [
                    {
                        "check_id": "S06",
                        "cases": 16,
                        "failures": 0,
                        "status": "pass",
                        "worst_violation": 0,
                        "notes": "quantized coefficients enclosed",
                    },
                    {
                        "check_id": "S16",
                        "cases": 2,
                        "failures": 0,
                        "status": "pass",
                        "worst_violation": 0,
                        "notes": "resumed and uninterrupted hashes identical",
                    },
                ],
            },
        )
        return path

    def _create_full_rank(self) -> Path:
        path = self.root / "full_rank.json"
        _write_json(
            path,
            {
                "schema": "rankbounds-genuine-full-rank-down-check-v1",
                "status": "pass",
                "evidence_grade": "controlled_finalizer_fixture",
                "model_sha256": MODEL_SHA,
                "rows": 8,
                "layer": 0,
                "expert": 7,
                "basis_orthonormality_validated": True,
                "basis_orthonormality_tolerance": 1e-12,
                "basis_actual_gram_max_abs_defect": 0.0,
                "basis_orthogonality_defect_upper": 0.0,
                "exact_materialized_tail_max_abs": 0.0,
                "full_rank_ideal_tail_zero": True,
                "interval_failures": 0,
                "sealed_value_failures": 0,
                "fallback_failures": 0,
                "reconstruction_failures": 0,
            },
        )
        return path

    def _create_capture_manifest(self) -> Path:
        path = self.root / "capture" / "stage_b.json"
        _write_json(
            path,
            {
                "run_status": "complete",
                "expected_model_sha256": MODEL_SHA,
                "observed_model_sha256": MODEL_SHA,
                "committed_token_count": 1,
                "records_written": 40,
                "elapsed_committed_seconds": 2.5,
                "payload_bytes_written": 1024,
                "process_peak_working_set_bytes": 123456,
                "process_private_commit_bytes_end": 23456,
                "minimum_observed_system_available_physical_bytes": 987654,
                "resource_deltas": {
                    "process_page_faults": 12,
                    "process_io_read_bytes": 999,
                    "process_io_write_bytes": 111,
                },
                "process_io_counter_semantics": (
                    "Windows GetProcessIoCounters; includes process file I/O "
                    "and is not asserted to equal physical NVMe traffic"
                ),
                "queue": {
                    "stall_count": 0,
                    "dropped_record_count": 0,
                },
                "raw_files": [
                    {
                        "path": "tensors.bin",
                        "bytes": 1024,
                        "sha256": hashlib.sha256(b"not-read-by-finalizer").hexdigest(),
                    }
                ],
            },
        )
        return path

    @staticmethod
    def _callback_header() -> tuple[str, ...]:
        return (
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

    def _create_backend_source(self) -> None:
        _write_json(
            self.backend / "provenance.json",
            {"model": {"sha256": MODEL_SHA}},
        )
        _write_json(
            self.backend / "backend_reference_summary.json",
            {
                "status": "complete",
                "fixture_status": "authoritative_qwen",
                "model": {"sha256": MODEL_SHA},
                "trace_manifests": [{"sha256": CALIBRATION_SHA}],
                "projection_summaries": [
                    {
                        "comparison": "float64_reference_vs_captured_backend",
                        "projection": "gate",
                        "exact_match_fraction": 0.25,
                        "max_abs_difference": 0.01,
                        "max_relative_difference": 0.02,
                        "max_ulp": 10,
                        "ulp_p50": 1,
                        "ulp_p90": 2,
                        "ulp_p99": 3,
                    }
                ],
            },
        )
        header = self._callback_header()
        callback = {name: "" for name in header}
        callback.update(
            {
                "status": "pass",
                "model_sha256": MODEL_SHA,
                "llama_cpp_commit": "1" * 40,
                "sequence_id": "train-a",
                "committed_tokens": 1,
                "committed_token_ids_match": True,
                "final_output_checksum_match": True,
                "dtype": "<f4",
                "values": 8,
                "exact_match_fraction": 1,
                "max_abs_difference": 0,
                "max_relative_difference": 0,
                "ulp_p50": 0,
                "ulp_p90": 0,
                "ulp_p99": 0,
                "maximum_ulp": 0,
                "queue_stalls": 0,
                "dropped_records": 0,
                "observed_backend_difference": 0,
                "conservative_empirical_envelope": 0,
                "proven_analytical_envelope": "not_established",
                "used_for_timing": False,
            }
        )
        for name in ("backend_calibration.csv", "instrumentation_equivalence.csv"):
            path = self.backend / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=header, lineterminator="\n"
                )
                writer.writeheader()
                writer.writerow(callback)
        _write_text(
            self.backend / "INSTRUMENTATION_EQUIVALENCE.md", "exact\n"
        )
        _write_text(
            self.backend / "backend_reference_comparison.csv", "a,b\n1,2\n"
        )
        _write_text(
            self.backend / "hard_cases" / "backend_reference_hard_cases.csv",
            "a,b\n",
        )
        _write_text(
            self.backend / "SUPERSEDED.md",
            "Sealing rows are superseded; backend calibration remains valid.\n",
        )

    def test_stages_schema_exact_tables_and_preserves_sources(self) -> None:
        before_run = _hash_tree(self.run)
        before_backend = _hash_tree(self.backend)

        emitted = finalize_report_tables(
            self.run,
            self.output,
            backend_source_run=self.backend,
            capture_resources=[("stage_b_compact", self.capture)],
            unit_soundness_t20=self.unit_t20,
            explicit_soundness_evidence=[self.explicit],
            full_rank_check=self.full_rank,
        )

        self.assertEqual(before_run, _hash_tree(self.run))
        self.assertEqual(before_backend, _hash_tree(self.backend))
        self.assertIn("finalization_manifest.json", emitted)
        for table_id in (f"T{index:02d}" for index in range(3, 23)):
            frame = read_table(self.output, table_id)
            self.assertEqual(tuple(frame.columns), TABLE_SCHEMAS[table_id].columns)
        self.assertTrue(read_table(self.output, "T05").empty)
        self.assertTrue(read_table(self.output, "T12").empty)
        self.assertTrue(read_table(self.output, "T19").empty)
        self.assertFalse(read_table(self.output, "T03").empty)
        self.assertFalse(read_table(self.output, "T06").empty)
        self.assertFalse(read_table(self.output, "T16").empty)

        soundness = _read_csv(self.output / "final_soundness_audit.csv")
        self.assertEqual(tuple(soundness[0]), FINAL_SOUNDNESS_COLUMNS)
        self.assertEqual(
            [(row["check_id"], row["check_name"]) for row in soundness],
            list(SOUNDNESS_CHECKS),
        )
        by_id = {row["check_id"]: row for row in soundness}
        self.assertEqual(by_id["S04"]["status"], "not_applicable")
        self.assertTrue(
            all(
                row["status"] in {"pass", "not_applicable"}
                for row in soundness
            )
        )
        self.assertTrue(
            all(
                row["evidence_sha256"]
                for row in soundness
                if row["status"] == "pass"
            )
        )
        study_soundness = _read_csv(
            self.output / "study" / "soundness_audit.csv"
        )
        self.assertEqual(len(study_soundness), 16)

        resources = _read_csv(self.output / "study" / "resource_usage.csv")
        self.assertEqual(resources[0]["storage_read_bytes"], "999")
        self.assertIn(
            "not_physical_nvme", resources[0]["timing_label"]
        )
        capture_provenance = _read_csv(
            self.output / "capture_resource_provenance.csv"
        )
        self.assertEqual(
            capture_provenance[0]["physical_nvme_bytes_measured"], "False"
        )

        imported = json.loads(
            (self.output / "cross_run_backend_import.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertFalse(imported["sealing_rows_imported"])
        self.assertTrue(imported["artifacts"])
        self.assertTrue(
            all(
                artifact["source_sha256"] == artifact["copied_sha256"]
                for artifact in imported["artifacts"]
            )
        )
        self.assertFalse(
            any(
                "checkpoint" in artifact["source_relative_path"]
                for artifact in imported["artifacts"]
            )
        )
        canonical_backend = _read_csv(
            self.output / "backend_calibration.csv"
        )
        canonical_instrumentation = _read_csv(
            self.output / "instrumentation_equivalence.csv"
        )
        self.assertTrue(canonical_backend)
        self.assertTrue(canonical_instrumentation)
        self.assertEqual(
            canonical_backend,
            _read_csv(self.output / "study" / "backend_calibration.csv"),
        )
        self.assertEqual(
            canonical_instrumentation,
            _read_csv(
                self.output / "study" / "instrumentation_equivalence.csv"
            ),
        )

        availability = {
            row["table_id"]: row
            for row in _read_csv(
                self.output / "legacy_table_availability.csv"
            )
        }
        self.assertEqual(availability["T05"]["status"], "unavailable")
        self.assertIn("no final basis-energy", availability["T05"]["reason"])
        self.assertEqual(availability["T12"]["status"], "not_applicable")
        self.assertIn("process-I/O", availability["T16"]["reason"])

    def test_incomplete_run_is_rejected_by_default(self) -> None:
        summary = json.loads(
            (self.run / "summary.json").read_text(encoding="utf-8")
        )
        summary["complete"] = False
        _write_json(self.run / "summary.json", summary)
        with self.assertRaisesRegex(FinalizationError, "requires complete"):
            finalize_report_tables(self.run, self.output)

    def test_backend_model_mismatch_blocks_import(self) -> None:
        summary = json.loads(
            (self.backend / "backend_reference_summary.json").read_text(
                encoding="utf-8"
            )
        )
        summary["model"]["sha256"] = "0" * 64
        _write_json(self.backend / "backend_reference_summary.json", summary)
        with self.assertRaisesRegex(FinalizationError, "model SHA"):
            finalize_report_tables(
                self.run,
                self.output,
                backend_source_run=self.backend,
            )

    def test_pass_is_not_inferred_when_artifact_is_missing(self) -> None:
        emitted = finalize_report_tables(
            self.run,
            self.output,
            allow_partial=False,
        )
        soundness = _read_csv(emitted["final_soundness_audit.csv"])
        by_id = {row["check_id"]: row for row in soundness}
        self.assertEqual(by_id["S06"]["status"], "not_evaluated")
        self.assertEqual(by_id["S09"]["status"], "not_evaluated")
        self.assertEqual(by_id["S16"]["status"], "not_evaluated")
        self.assertEqual(by_id["S06"]["evidence_sha256"], "")

    def test_repeated_soundness_rows_hash_source_once_and_deduplicate_evidence(
        self,
    ) -> None:
        audit = self.tables / "soundness_audit.csv"
        rows = _read_csv(audit)
        write_study_rows(
            audit,
            [
                {column: row[column] for column in STUDY_TABLE_SCHEMAS[audit.name]}
                for row in rows
                for _ in range(100)
            ],
        )
        resolved = json.loads(
            (self.run / "resolved_config.json").read_text(encoding="utf-8")
        )
        provenance = json.loads(
            (self.run / "provenance.json").read_text(encoding="utf-8")
        )
        summary = json.loads(
            (self.run / "summary.json").read_text(encoding="utf-8")
        )
        original_sha256 = finalizer_module._sha256
        hashed_paths: list[Path] = []

        def counted_sha256(path: Path) -> str:
            hashed_paths.append(Path(path).resolve())
            return original_sha256(path)

        with mock.patch.object(
            finalizer_module, "_sha256", side_effect=counted_sha256
        ):
            consolidated = consolidate_soundness(
                run_dir=self.run,
                context={
                    "run_id": "target_run",
                    "model_sha256": MODEL_SHA,
                    "trace_sha": COMPACT_SHA,
                    "calibration_trace_sha": CALIBRATION_SHA,
                    "evidence_grade": "controlled_finalizer_fixture",
                    "target_dtype": "float32",
                },
                resolved=resolved,
                provenance=provenance,
                summary=summary,
                study_audits=[audit],
                unit_t20=None,
                explicit_evidence=[],
                full_rank_check=None,
            )

        self.assertEqual(hashed_paths.count(audit.resolve()), 1)
        by_id = {row["check_id"]: row for row in consolidated}
        reconstruction = by_id["S02"]
        self.assertEqual(
            len(json.loads(str(reconstruction["evidence_artifacts"]))), 1
        )
        self.assertEqual(
            len(json.loads(str(reconstruction["evidence_sha256"]))), 1
        )
        self.assertNotIn(" | ", str(reconstruction["notes"]))


if __name__ == "__main__":
    unittest.main()
