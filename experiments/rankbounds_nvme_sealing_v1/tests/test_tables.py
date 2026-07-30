from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from rankbounds_nvme.tables import (
    MANDATORY_TABLE_IDS,
    SCHEMAS,
    TABLE_FILENAMES,
    TABLE_SCHEMAS,
    TableSchemaError,
    append_rows_atomic,
    create_all_tables,
    empty_table,
    read_table,
    resolve_schema,
    summarize_availability,
    units_for_schema,
    validate_columns,
    validate_table,
    write_rows_atomic,
    write_table,
)


EXPECTED_SCHEMAS = {
    "T00": (
        "run_id",
        "git_commit",
        "llama_cpp_commit",
        "model_path",
        "model_sha256",
        "model_bytes",
        "gguf_version",
        "gpu",
        "gpu_vram_bytes",
        "driver",
        "cuda",
        "cpu",
        "ram_bytes",
        "os",
        "python",
        "numpy",
        "torch",
        "pcie_link_width",
        "pcie_link_generation",
        "measured_h2d_gbps",
        "arithmetic_contract",
        "target_rounding_dtype",
        "seed",
    ),
    "T01": (
        "layer",
        "expert",
        "projection",
        "tensor_name",
        "output_dim",
        "input_dim",
        "quant_type",
        "block_size",
        "scale_dtype",
        "encoded_bytes",
        "bits_per_weight",
        "file_offset",
        "layout",
        "transposed",
        "load_status",
    ),
    "T02": (
        "codec",
        "layer",
        "expert",
        "projection",
        "weights",
        "source_quant_type",
        "base_encoded_bytes",
        "residual_encoded_bytes",
        "exact_code_reconstruction",
        "dequant_mismatch_count",
        "max_abs_reconstruction_error",
        "mean_abs_residual",
        "rms_residual",
        "max_abs_residual",
        "row_norm_p50",
        "row_norm_p90",
        "row_norm_p99",
    ),
    "T03": (
        "split",
        "prompt_domain",
        "sequences",
        "committed_tokens",
        "token_layer_records",
        "expert_occurrences",
        "distinct_experts",
        "expert_coverage_fraction",
        "context_min",
        "context_median",
        "context_max",
        "finite_fraction",
        "gate_refs_present",
        "up_refs_present",
        "swiglu_refs_present",
        "down_refs_present",
        "aggregate_refs_present",
    ),
    "T04": (
        "layer",
        "projection",
        "samples",
        "exact_match_fraction",
        "max_ulp",
        "ulp_p50",
        "ulp_p90",
        "ulp_p99",
        "max_abs_error",
        "max_rel_error",
        "chosen_arithmetic_envelope",
        "envelope_violations",
    ),
    "T05": (
        "method",
        "layer",
        "projection",
        "tree_node",
        "cumulative_rank",
        "coefficient_precision",
        "orthogonality_error_max",
        "activation_energy_captured_mean",
        "activation_energy_captured_p10",
        "residual_energy_captured_mean",
        "residual_energy_captured_p10",
        "x_perp_ratio_p50",
        "x_perp_ratio_p90",
        "rho_ratio_p50",
        "rho_ratio_p90",
        "bound_radius_ratio_p50",
        "bound_radius_ratio_p90",
    ),
    "T06": (
        "split",
        "method",
        "selector",
        "codec",
        "projection_metric",
        "cumulative_rank",
        "coefficient_precision",
        "rows_total",
        "rows_sealed",
        "unresolved_fraction",
        "ci95_low",
        "ci95_high",
        "complete_vector_seal_fraction",
        "unresolved_rows_per_occurrence_p50",
        "unresolved_rows_per_occurrence_p90",
        "unresolved_rows_per_occurrence_p99",
    ),
    "T07": (
        "projection_metric",
        "codec",
        "method",
        "selector",
        "first_seal_stage",
        "rows",
        "fraction_of_rows",
        "cumulative_fraction",
    ),
    "T08": (
        "layer",
        "cumulative_rank",
        "coefficient_precision",
        "gate_vector_seal",
        "up_vector_seal",
        "gate_and_up_seal",
        "down_expert_vector_seal",
        "down_aggregate_vector_seal",
        "complete_layer_linear_repair_seal",
        "occurrences",
    ),
    "T09": (
        "layer",
        "projection_metric",
        "rank4_u",
        "rank8_u",
        "rank16_u",
        "rank32_u",
        "first_seal_rank_p50",
        "first_seal_rank_p90",
        "metadata_bytes_per_occurrence",
        "fallback_bytes_per_occurrence",
        "total_bytes_per_occurrence",
        "complete_vector_seal_fraction",
        "mean_radius_ulps",
        "p90_radius_ulps",
    ),
    "T10": (
        "layer",
        "expert",
        "occurrences",
        "routing_share",
        "gate_u_rank16",
        "up_u_rank16",
        "down_u_rank16",
        "first_seal_rank_p50",
        "fallback_bytes_per_occurrence",
        "hard_case_fraction",
    ),
    "T11": (
        "projection_metric",
        "layer",
        "cumulative_rank",
        "coefficient_precision",
        "rows",
        "coeff_error_radius_mean",
        "tail_error_radius_mean",
        "arithmetic_error_radius_mean",
        "total_radius_mean",
        "coeff_share",
        "tail_share",
        "arithmetic_share",
        "rounding_clearance_p10",
        "rounding_clearance_p50",
        "rounding_clearance_p90",
        "radius_ulps_p50",
        "radius_ulps_p90",
    ),
    "T12": (
        "split",
        "layer",
        "projection",
        "tree_path",
        "cumulative_rank",
        "occurrences",
        "occupancy_fraction",
        "unique_sequences",
        "validation_cost_mean",
        "test_cost_mean",
        "samples_per_leaf",
        "pruned",
    ),
    "T13": (
        "selector",
        "layer",
        "projection",
        "decisions",
        "exact_path_match_fraction",
        "top2_path_coverage",
        "oracle_bytes",
        "selected_bytes",
        "byte_regret_fraction",
        "p50_regret_bytes",
        "p90_regret_bytes",
        "extra_fallback_rows",
    ),
    "T14": (
        "projection_metric",
        "cumulative_rank",
        "coefficient_precision",
        "occurrences",
        "fallback_rows_mean",
        "fallback_rows_p50",
        "fallback_rows_p90",
        "fallback_rows_p99",
        "fallback_bytes_mean",
        "fallback_bytes_p90",
        "zero_fallback_occurrence_fraction",
    ),
    "T15": (
        "method",
        "selector",
        "codec",
        "cumulative_rank",
        "coefficient_precision",
        "basis_bytes",
        "coefficient_bytes",
        "radius_bytes",
        "preview_bytes",
        "exact_row_bytes",
        "total_bytes",
        "fraction_of_full_residual",
        "overfetch_factor",
        "serialized_ms_20gbps",
        "serialized_ms_50gbps",
        "serialized_ms_60gbps",
        "assumed_overlap_ms",
        "blocking_ms_20gbps",
        "blocking_ms_50gbps",
        "blocking_ms_60gbps",
    ),
    "T16": (
        "stage",
        "projection",
        "cumulative_rank",
        "coefficient_precision",
        "macs",
        "scalar_ops",
        "bytes_read_vram",
        "bytes_read_host",
        "kernel_or_call_count",
        "cpu_ms_measured",
        "gpu_ms_measured",
        "h2d_ms_measured",
        "sync_ms_measured",
        "samples",
        "timing_status",
    ),
    "T17": (
        "current_stage",
        "projection",
        "candidate_action",
        "decisions_selected",
        "selection_fraction",
        "predicted_cost_bytes_equivalent",
        "actual_cost_bytes_equivalent",
        "bytes_saved_vs_exact_rows",
        "bytes_saved_vs_next_rank",
        "oracle_action_match_fraction",
    ),
    "T18": (
        "location",
        "component",
        "bytes",
        "mib",
        "gib",
        "resident_or_streamed",
        "scales_with_layers",
        "scales_with_experts",
        "scales_with_context",
        "notes",
    ),
    "T19": (
        "scenario",
        "compute_ms",
        "rank_eval_ms",
        "selector_ms",
        "h2d_total_ms",
        "h2d_blocking_ms",
        "exact_row_compute_ms",
        "other_ms",
        "total_ms",
        "projected_tokens_per_second",
        "pcie_gbps",
        "overlap_policy",
        "relative_to_cpu_repair",
        "relative_to_hypothetical_all_resident_q8",
        "measured_or_modeled",
    ),
    "T20": (
        "check",
        "projection",
        "codec",
        "method",
        "rank",
        "precision",
        "cases",
        "failures",
        "worst_violation",
        "status",
        "notes",
    ),
    "T21": (
        "sample_id",
        "sequence_id",
        "token_position",
        "layer",
        "expert",
        "projection",
        "codec",
        "tree_path",
        "rank",
        "precision",
        "activation_norm",
        "x_perp_norm",
        "rho",
        "centre",
        "radius",
        "radius_ulps",
        "rounding_clearance",
        "coeff_error",
        "tail_error",
        "arithmetic_error",
        "selected_fallback_rows",
        "fallback_bytes",
        "reference_value_summary",
    ),
    "T22": (
        "split",
        "prompt_domain",
        "context_bucket",
        "routing_frequency_bucket",
        "projection_metric",
        "rank",
        "precision",
        "unresolved_fraction",
        "complete_vector_seal_fraction",
        "total_bytes_per_occurrence",
        "sequences",
        "occurrences",
    ),
}


EXPECTED_FILENAMES = {
    table_id: f"{table_id}_{suffix}.csv"
    for table_id, suffix in {
        "T00": "environment",
        "T01": "tensor_inventory",
        "T02": "base_residual_validation",
        "T03": "trace_coverage",
        "T04": "reference_validation",
        "T05": "basis_quality",
        "T06": "unresolved_by_rank_precision",
        "T07": "first_seal_stage",
        "T08": "complete_seal_rates",
        "T09": "layer_difficulty",
        "T10": "expert_difficulty",
        "T11": "error_budget",
        "T12": "branch_occupancy",
        "T13": "selector_regret",
        "T14": "fallback_distribution",
        "T15": "traffic_pcie",
        "T16": "compute_timing",
        "T17": "action_break_even",
        "T18": "memory_footprint",
        "T19": "throughput_projection",
        "T20": "soundness_audit",
        "T21": "hard_cases",
        "T22": "generalization",
    }.items()
}


def complete_row(table_id: str, marker: str = "observed") -> dict[str, str]:
    return {column: f"{marker}:{column}" for column in EXPECTED_SCHEMAS[table_id]}


class SchemaDefinitionTests(unittest.TestCase):
    def test_all_t00_through_t22_schemas_are_exact(self) -> None:
        self.assertEqual(
            MANDATORY_TABLE_IDS,
            tuple(f"T{index:02d}" for index in range(23)),
        )
        self.assertEqual(set(TABLE_SCHEMAS), set(EXPECTED_SCHEMAS))
        self.assertEqual(dict(SCHEMAS), EXPECTED_SCHEMAS)
        self.assertEqual(dict(TABLE_FILENAMES), EXPECTED_FILENAMES)
        for table_id, expected_columns in EXPECTED_SCHEMAS.items():
            with self.subTest(table_id=table_id):
                schema = TABLE_SCHEMAS[table_id]
                self.assertEqual(schema.columns, expected_columns)
                self.assertEqual(schema.filename, EXPECTED_FILENAMES[table_id])

    def test_schema_resolution_accepts_id_filename_and_stem(self) -> None:
        expected = TABLE_SCHEMAS["T06"]
        self.assertIs(resolve_schema("T06"), expected)
        self.assertIs(
            resolve_schema("t06_unresolved_by_rank_precision.csv"), expected
        )
        self.assertIs(resolve_schema("T06_unresolved_by_rank_precision"), expected)
        self.assertIs(resolve_schema(expected), expected)
        with self.assertRaises(KeyError):
            resolve_schema("T99")

    def test_empty_table_has_header_but_no_rows(self) -> None:
        frame = empty_table("T21")
        self.assertEqual(tuple(frame.columns), EXPECTED_SCHEMAS["T21"])
        self.assertTrue(frame.empty)

    def test_validate_columns_rejects_missing_extra_duplicate_and_order(self) -> None:
        columns = EXPECTED_SCHEMAS["T20"]
        self.assertEqual(validate_columns("T20", columns), columns)
        with self.assertRaisesRegex(TableSchemaError, "missing"):
            validate_columns("T20", columns[:-1])
        with self.assertRaisesRegex(TableSchemaError, "extra"):
            validate_columns("T20", (*columns, "invented"))
        with self.assertRaisesRegex(TableSchemaError, "duplicates"):
            validate_columns("T20", (*columns, columns[-1]))
        with self.assertRaisesRegex(TableSchemaError, "specified order"):
            validate_columns("T20", tuple(reversed(columns)))
        self.assertEqual(
            validate_columns("T20", tuple(reversed(columns)), require_order=False),
            tuple(reversed(columns)),
        )

    def test_validate_table_does_not_reorder_a_dataframe(self) -> None:
        frame = pd.DataFrame(columns=list(reversed(EXPECTED_SCHEMAS["T07"])))
        with self.assertRaises(TableSchemaError):
            validate_table("T07", frame)

    def test_units_only_claim_unambiguous_schema_semantics(self) -> None:
        units = units_for_schema("T19")
        self.assertEqual(units["compute_ms"], "ms")
        self.assertEqual(units["projected_tokens_per_second"], "tokens/s")
        self.assertEqual(units["pcie_gbps"], "GB/s")
        self.assertNotIn("relative_to_cpu_repair", units)


class TableIoTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.tables_dir = Path(self.temporary_directory.name) / "tables"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_create_all_tables_writes_23_header_only_csvs(self) -> None:
        paths = create_all_tables(self.tables_dir)
        self.assertEqual(set(paths), set(EXPECTED_SCHEMAS))
        self.assertEqual(
            {path.name for path in self.tables_dir.iterdir()},
            set(EXPECTED_FILENAMES.values()),
        )
        for table_id, path in paths.items():
            with self.subTest(table_id=table_id):
                with path.open("r", encoding="utf-8", newline="") as stream:
                    header = next(csv.reader(stream))
                    remaining_rows = list(csv.reader(stream))
                self.assertEqual(tuple(header), EXPECTED_SCHEMAS[table_id])
                self.assertEqual(remaining_rows, [])

    def test_create_all_preserves_valid_existing_rows_by_default(self) -> None:
        write_rows_atomic(self.tables_dir, "T18", [complete_row("T18")])
        create_all_tables(self.tables_dir)
        self.assertEqual(len(read_table(self.tables_dir, "T18")), 1)

        create_all_tables(self.tables_dir, overwrite=True)
        self.assertTrue(read_table(self.tables_dir, "T18").empty)

    def test_mapping_rows_are_written_in_schema_order(self) -> None:
        unordered_row = dict(reversed(tuple(complete_row("T00").items())))
        path = write_rows_atomic(self.tables_dir, "T00", unordered_row)
        self.assertEqual(path.name, EXPECTED_FILENAMES["T00"])
        frame = read_table(self.tables_dir, "T00")
        self.assertEqual(tuple(frame.columns), EXPECTED_SCHEMAS["T00"])
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.loc[0, "run_id"], "observed:run_id")

    def test_table_first_writer_alias_is_supported(self) -> None:
        path = write_table("T04", [complete_row("T04")], self.tables_dir)
        self.assertEqual(path, self.tables_dir / EXPECTED_FILENAMES["T04"])
        self.assertEqual(len(read_table(self.tables_dir, "T04")), 1)

    def test_empty_inputs_never_create_placeholder_rows(self) -> None:
        write_rows_atomic(self.tables_dir, "T03", [])
        self.assertTrue(read_table(self.tables_dir, "T03").empty)
        write_rows_atomic(self.tables_dir, "T03", None)
        self.assertTrue(read_table(self.tables_dir, "T03").empty)

    def test_invalid_replacement_preserves_previous_table(self) -> None:
        original = complete_row("T01", marker="real")
        path = write_rows_atomic(self.tables_dir, "T01", [original])
        original_bytes = path.read_bytes()

        invalid = dict(original)
        invalid.pop("load_status")
        with self.assertRaises(TableSchemaError):
            write_rows_atomic(self.tables_dir, "T01", [invalid])

        self.assertEqual(path.read_bytes(), original_bytes)
        self.assertEqual(list(self.tables_dir.glob("*.tmp")), [])

    def test_dataframe_order_is_strict_for_writes(self) -> None:
        frame = pd.DataFrame(
            [complete_row("T13")],
            columns=list(reversed(EXPECTED_SCHEMAS["T13"])),
        )
        with self.assertRaises(TableSchemaError):
            write_rows_atomic(self.tables_dir, "T13", frame)
        self.assertFalse((self.tables_dir / EXPECTED_FILENAMES["T13"]).exists())

    def test_append_is_schema_checked_and_atomic(self) -> None:
        write_rows_atomic(
            self.tables_dir, "T20", [complete_row("T20", marker="first")]
        )
        append_rows_atomic(
            self.tables_dir, "T20", [complete_row("T20", marker="second")]
        )
        frame = read_table(self.tables_dir, "T20")
        self.assertEqual(len(frame), 2)
        self.assertEqual(frame["check"].tolist(), ["first:check", "second:check"])

    def test_availability_summary_does_not_invent_evidence(self) -> None:
        create_all_tables(self.tables_dir)
        write_rows_atomic(self.tables_dir, "T00", [complete_row("T00")])
        write_rows_atomic(self.tables_dir, "T02", [complete_row("T02")])

        summary = summarize_availability(
            self.tables_dir,
            evidence_kinds={"T00": "measured", "T01": "measured"},
            units={"T00": "bytes; GB/s; dimensionless provenance"},
        ).set_index("table_id")

        self.assertEqual(len(summary), 23)
        self.assertEqual(summary.loc["T00", "row_count"], 1)
        self.assertEqual(summary.loc["T00", "availability"], "available")
        self.assertEqual(summary.loc["T00", "evidence_kind"], "measured")
        self.assertEqual(
            summary.loc["T00", "units"],
            "bytes; GB/s; dimensionless provenance",
        )
        self.assertEqual(summary.loc["T02", "evidence_kind"], "unspecified")
        self.assertEqual(summary.loc["T01", "row_count"], 0)
        self.assertEqual(summary.loc["T01", "availability"], "unavailable")
        self.assertEqual(summary.loc["T01", "evidence_kind"], "unavailable")

    def test_missing_tables_are_not_available(self) -> None:
        summary = summarize_availability(self.tables_dir)
        self.assertEqual(set(summary["availability"]), {"missing"})
        self.assertEqual(set(summary["row_count"]), {0})
        self.assertEqual(set(summary["evidence_kind"]), {"unavailable"})

    def test_invalid_csv_can_be_reported_without_becoming_available(self) -> None:
        self.tables_dir.mkdir(parents=True)
        invalid_path = self.tables_dir / EXPECTED_FILENAMES["T05"]
        invalid_path.write_text("wrong,header\n1,2\n", encoding="utf-8")

        with self.assertRaises(TableSchemaError):
            summarize_availability(self.tables_dir)
        summary = summarize_availability(self.tables_dir, strict=False).set_index(
            "table_id"
        )
        self.assertEqual(summary.loc["T05", "availability"], "invalid")
        self.assertEqual(summary.loc["T05", "evidence_kind"], "unavailable")
        self.assertTrue(pd.isna(summary.loc["T05", "row_count"]))

        invalid_path.write_text("", encoding="utf-8")
        summary = summarize_availability(self.tables_dir, strict=False).set_index(
            "table_id"
        )
        self.assertEqual(summary.loc["T05", "availability"], "invalid")
        self.assertTrue(pd.isna(summary.loc["T05", "row_count"]))


if __name__ == "__main__":
    unittest.main()
