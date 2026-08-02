from __future__ import annotations

import unittest

from rankbounds_nvme.accounting import (
    ActionCost,
    MetadataSpec,
    account_exact_residual_rows,
    account_rank_metadata,
    choose_oracle_action,
    packed_bytes,
)


class ResidualRowAccountingTests(unittest.TestCase):
    def test_gate_up_and_down_row_payloads_are_exact(self) -> None:
        gate = account_exact_residual_rows(2048, [0])
        self.assertEqual(gate.logical_symbol_bits, 2048 * 6)
        self.assertEqual(gate.logical_packed_bytes, 1536)
        self.assertEqual(gate.actual_packed_payload_bytes, 1536)
        self.assertEqual(gate.scale_dependency_bytes, 64 * 2)
        self.assertEqual(gate.incremental_scale_bytes, 0)
        self.assertEqual(gate.contiguous_span_bytes, 1536)
        self.assertEqual(gate.page_rounded_bytes, 4096)

        down = account_exact_residual_rows(512, [0])
        self.assertEqual(down.logical_packed_bytes, 384)
        self.assertEqual(down.scale_dependency_bytes, 16 * 2)
        self.assertEqual(down.page_rounded_bytes, 4096)

    def test_sparse_rows_report_requested_span_and_page_union_separately(self) -> None:
        result = account_exact_residual_rows(
            512,
            [0, 20],
            alignment=64,
            artifact_offset=100,
        )
        self.assertEqual(result.row_stride_bytes, 384)
        self.assertEqual(result.actual_packed_payload_bytes, 2 * 384)
        self.assertEqual(
            result.contiguous_span_bytes,
            20 * 384 + 384,
        )
        # The two records touch disjoint 4-KiB pages, not the entire span.
        self.assertEqual(result.page_rounded_bytes, 2 * 4096)

    def test_scale_and_alignment_layouts_are_explicit(self) -> None:
        result = account_exact_residual_rows(
            512,
            [3, 4],
            scales_resident=False,
            scales_in_residual_stream=True,
            alignment=64,
        )
        self.assertEqual(result.scale_dependency_bytes, 64)
        self.assertEqual(result.incremental_scale_bytes, 64)
        self.assertEqual(result.record_payload_bytes, 2 * (384 + 32))
        self.assertEqual(result.row_stride_bytes, 448)
        self.assertEqual(result.alignment_padding_bytes, 2 * 32)

    def test_duplicate_or_non_block_aligned_rows_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            account_exact_residual_rows(512, [1, 1])
        with self.assertRaises(ValueError):
            account_exact_residual_rows(513, [0])


class MetadataAccountingTests(unittest.TestCase):
    def test_quantized_metadata_counts_payload_scales_masks_and_padding(self) -> None:
        spec = MetadataSpec(
            basis_shape=(4, 8),
            basis_dtype="float32",
            basis_scale_count=4,
            coefficient_shape=(6, 4),
            coefficient_mode="4-bit_quantized",
            radius_count=6,
            radius_dtype="float32",
            selector_bytes=3,
            row_mask_bits=6,
            row_index_count=2,
            row_index_dtype="uint16",
            header_bytes=17,
            alignment=16,
        )
        result = account_rank_metadata(spec)

        self.assertEqual(result.component("basis").payload_bytes, 32 * 4)
        self.assertEqual(result.component("basis_scales").payload_bytes, 8)
        self.assertEqual(result.component("coefficients").payload_bytes, 12)
        self.assertEqual(
            result.component("coefficient_row_scales").payload_bytes,
            6 * 2,
        )
        self.assertEqual(result.component("row_radii").payload_bytes, 24)
        self.assertEqual(result.component("selector").payload_bytes, 3)
        self.assertEqual(result.component("row_mask").payload_bytes, 1)
        self.assertEqual(result.component("row_indices").payload_bytes, 4)
        self.assertEqual(
            result.total_encoded_bytes % spec.alignment,
            0,
        )
        self.assertEqual(
            result.total_encoded_bytes,
            result.payload_bytes + result.total_padding_bytes,
        )

    def test_unquantized_coefficients_do_not_invent_row_scales(self) -> None:
        result = account_rank_metadata(
            MetadataSpec(
                basis_shape=(0, 8),
                coefficient_shape=(6, 0),
                coefficient_mode="exact_float64",
                radius_count=6,
                header_bytes=0,
                alignment=1,
            )
        )
        self.assertEqual(
            result.component("coefficient_row_scales").payload_bytes,
            0,
        )
        with self.assertRaises(ValueError):
            account_rank_metadata(
                MetadataSpec(
                    basis_shape=(1, 1),
                    coefficient_shape=(1, 1),
                    coefficient_mode="float32",
                    coefficient_row_scale_count=1,
                    radius_count=1,
                )
            )

    def test_packed_bytes_rounds_only_at_byte_boundary(self) -> None:
        self.assertEqual(packed_bytes(1, 4), 1)
        self.assertEqual(packed_bytes(3, 4), 2)
        self.assertEqual(packed_bytes(32, 6), 24)


class OracleAccountingTests(unittest.TestCase):
    def test_objective_is_explicit_and_resources_are_not_converted(self) -> None:
        costs = {
            "fetch_exact_residual_rows": ActionCost(
                bytes_transferred=200,
                host_macs=0,
                measured_seconds=0.001,
            ),
            "compute_unresolved_outputs_cpu": ActionCost(
                bytes_transferred=8,
                host_macs=1_000_000,
                measured_seconds=0.2,
                synchronization_required=True,
            ),
        }
        byte_oracle = choose_oracle_action(
            costs,
            chosen_action="fetch_exact_residual_rows",
            objective="bytes",
        )
        self.assertEqual(
            byte_oracle.oracle_action,
            "compute_unresolved_outputs_cpu",
        )
        self.assertEqual(byte_oracle.byte_regret, 192)
        self.assertEqual(byte_oracle.oracle_cost.host_macs, 1_000_000)

        time_oracle = choose_oracle_action(
            costs,
            chosen_action="compute_unresolved_outputs_cpu",
            objective="time",
        )
        self.assertEqual(
            time_oracle.oracle_action,
            "fetch_exact_residual_rows",
        )
        self.assertAlmostEqual(time_oracle.time_regret_seconds or 0.0, 0.199)
        self.assertEqual(time_oracle.chosen_cost.bytes_transferred, 8)

    def test_time_oracle_requires_a_measurement(self) -> None:
        costs = {
            "whole_projection_cpu_repair": ActionCost(
                bytes_transferred=0,
                host_macs=100,
            )
        }
        with self.assertRaises(ValueError):
            choose_oracle_action(
                costs,
                chosen_action="whole_projection_cpu_repair",
                objective="time",
            )


if __name__ == "__main__":
    unittest.main()
