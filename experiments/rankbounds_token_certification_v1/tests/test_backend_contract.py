from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from backend_contract import (
    AUTHORITATIVE_MODEL_SHA256,
    CConformance,
    FIRST_UNAUTHENTICATED_ASSUMPTION,
    build_conformance_library,
    evaluate_q8_0_rows_avx2,
    fma_float32_exact,
    quantize_row_q8_0_x86,
    reconstruct_dynamic_q8_0_x86,
)


WORK_DIR = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = WORK_DIR.parents[1]
UPSTREAM = WORK_DIR.parent / "rankbounds_nvme_sealing_v1"
GCC = UPSTREAM / "tools" / "w64devkit" / "bin" / "gcc.exe"
MODEL = REPOSITORY_ROOT / "Qwen3.6-35B-A3B-Q8_0.gguf"
CALIBRATION = (
    UPSTREAM
    / "traces"
    / "v2_stage_c_calibration_2seq_4tok"
    / "manifest.json"
)


class BackendContractTests(unittest.TestCase):
    conformance: CConformance | None = None

    @classmethod
    def setUpClass(cls) -> None:
        if GCC.is_file():
            library, _ = build_conformance_library(
                WORK_DIR / "build" / "backend_contract_test",
                gcc_path=GCC,
            )
            cls.conformance = CConformance(library)

    def test_x86_quantizer_uses_ties_to_even(self) -> None:
        values = np.zeros(32, dtype=np.float32)
        values[:8] = np.array(
            [127.0, -127.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5],
            dtype=np.float32,
        )

        quantized = quantize_row_q8_0_x86(values)

        self.assertEqual(int(quantized.scale_bits[0]), 0x3C00)
        np.testing.assert_array_equal(
            quantized.codes[0, :8],
            np.array([127, -127, 0, 0, 2, -2, 2, -2], dtype=np.int8),
        )

    def test_zero_block_is_canonical_zero(self) -> None:
        quantized = quantize_row_q8_0_x86(np.zeros(64, dtype=np.float32))

        np.testing.assert_array_equal(
            quantized.scale_bits, np.zeros(2, dtype=np.uint16)
        )
        np.testing.assert_array_equal(
            quantized.codes, np.zeros((2, 32), dtype=np.int8)
        )

    def test_dynamic_q8_reconstruction_is_exact_and_exposed(self) -> None:
        rng = np.random.default_rng(2026073010)
        source = rng.normal(size=96).astype(np.float32)

        reconstructed = reconstruct_dynamic_q8_0_x86(source)

        np.testing.assert_array_equal(
            reconstructed.values_float32.astype(np.float64),
            reconstructed.values_float64,
        )
        np.testing.assert_array_equal(
            reconstructed.values_float64,
            reconstructed.quantized.dequantize_float64(),
        )
        np.testing.assert_array_equal(
            reconstructed.reproduction_error_bound,
            np.zeros(source.size, dtype=np.float64),
        )
        self.assertGreater(
            int(np.count_nonzero(reconstructed.source_to_q8_error)), 0
        )

    @unittest.skipUnless(GCC.is_file(), "local pinned GCC is unavailable")
    def test_python_quantizer_matches_source_compatible_c(self) -> None:
        assert self.conformance is not None
        rng = np.random.default_rng(2026073001)
        controlled = rng.normal(size=32 * 19).astype(np.float32)
        controlled[0:8] = np.array(
            [127.0, -127.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5],
            dtype=np.float32,
        )
        controlled[32:64] = 0.0

        python = quantize_row_q8_0_x86(controlled)
        native = self.conformance.quantize(controlled)

        np.testing.assert_array_equal(python.scale_bits, native.scale_bits)
        np.testing.assert_array_equal(python.codes, native.codes)

    @unittest.skipUnless(GCC.is_file(), "local pinned GCC is unavailable")
    def test_fp16_scale_ties_match_pinned_conversion(self) -> None:
        assert self.conformance is not None
        # Include normals, half-way neighbourhoods, subnormals, and signs.
        bit_patterns = np.array(
            [
                0x00000000,
                0x80000000,
                0x33800000,
                0x38800000,
                0x3F800000,
                0x3F801000,
                0x3F803000,
                0x477FE000,
                0xC0000000,
            ],
            dtype=np.uint32,
        )
        values = bit_patterns.view(np.float32)
        numpy_bits = values.astype(np.float16).view(np.uint16)
        c_bits = np.array(
            [
                self.conformance.fp32_to_fp16_bits(value)
                for value in values
            ],
            dtype=np.uint16,
        )
        np.testing.assert_array_equal(numpy_bits, c_bits)

    @unittest.skipUnless(GCC.is_file(), "local pinned GCC is unavailable")
    def test_exact_fma_matches_avx2_fma_control(self) -> None:
        assert self.conformance is not None
        rng = np.random.default_rng(2026073002)
        a = rng.normal(scale=0.01, size=4000).astype(np.float32)
        b = rng.integers(-64516, 64517, size=4000).astype(np.float32)
        c = rng.normal(scale=10.0, size=4000).astype(np.float32)
        # Exact cancellation and signed inputs exercise the integer fallback.
        a[:4] = np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float32)
        b[:4] = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32)
        c[:4] = np.array([-1.0, 1.0, 1.0, -1.0], dtype=np.float32)

        python = fma_float32_exact(a, b, c)
        native = np.array(
            [
                self.conformance.fma(left, right, addend)
                for left, right, addend in zip(a, b, c, strict=True)
            ],
            dtype=np.float32,
        )

        np.testing.assert_array_equal(
            python.view(np.uint32), native.view(np.uint32)
        )

    @unittest.skipUnless(GCC.is_file(), "local pinned GCC is unavailable")
    def test_q8_dot_matches_source_compatible_c(self) -> None:
        assert self.conformance is not None
        rng = np.random.default_rng(2026073003)
        rows = 17
        blocks = 9
        activation = rng.normal(size=blocks * 32).astype(np.float32)
        qx = quantize_row_q8_0_x86(activation)
        weight_scales = (
            rng.uniform(2.0**-10, 2.0**-4, size=(rows, blocks))
            .astype(np.float16)
            .view(np.uint16)
        )
        weight_codes = rng.integers(
            -127, 128, size=(rows, blocks, 32), dtype=np.int16
        ).astype(np.int8)

        evaluation = evaluate_q8_0_rows_avx2(
            weight_scales, weight_codes, activation, quantized_activation=qx
        )
        native = self.conformance.dot_rows(
            weight_scales, weight_codes, qx
        )

        np.testing.assert_array_equal(
            evaluation.output.view(np.uint32), native.view(np.uint32)
        )

    def test_analytical_bounds_separate_shared_q8_from_raw_x(self) -> None:
        rng = np.random.default_rng(2026073004)
        rows = 23
        blocks = 7
        activation = rng.normal(scale=2.0, size=blocks * 32).astype(
            np.float32
        )
        weight_scales = (
            rng.uniform(2.0**-12, 2.0**-3, size=(rows, blocks))
            .astype(np.float16)
            .view(np.uint16)
        )
        weight_codes = rng.integers(
            -127, 128, size=(rows, blocks, 32), dtype=np.int16
        ).astype(np.int8)

        evaluation = evaluate_q8_0_rows_avx2(
            weight_scales, weight_codes, activation
        )
        raw_x_error = np.abs(
            evaluation.output.astype(np.float64)
            - evaluation.exact_dequantized_dot
        )
        shared_q8_error = np.abs(
            evaluation.output.astype(np.float64)
            - evaluation.exact_quantized_dot
        )

        self.assertTrue(
            np.all(
                shared_q8_error <= evaluation.shared_q8_backend_bound
            )
        )
        self.assertTrue(
            np.all(raw_x_error <= evaluation.raw_x_reference_bound)
        )
        np.testing.assert_array_equal(
            evaluation.total_bound, evaluation.raw_x_reference_bound
        )
        np.testing.assert_array_equal(
            evaluation.q8_reproduction_bound,
            np.zeros(rows, dtype=np.float64),
        )
        self.assertTrue(
            np.all(
                evaluation.scale_product_rounding_bound
                == np.float64(0.0)
            )
        )
        self.assertTrue(np.all(evaluation.fma_rounding_bound > 0.0))
        self.assertTrue(
            np.all(evaluation.horizontal_reduction_bound > 0.0)
        )
        self.assertTrue(
            np.all(
                evaluation.total_bound
                >= evaluation.activation_quantization_bound
            )
        )
        self.assertTrue(
            np.all(
                evaluation.raw_x_reference_bound
                >= evaluation.shared_q8_backend_bound
            )
        )

    def test_grade_c_blocker_is_explicit(self) -> None:
        self.assertIn("MXCSR", FIRST_UNAUTHENTICATED_ASSUMPTION)
        self.assertIn("kernel", FIRST_UNAUTHENTICATED_ASSUMPTION)

    @unittest.skipUnless(
        MODEL.is_file() and CALIBRATION.is_file(),
        "authoritative model or genuine calibration trace is unavailable",
    )
    def test_genuine_final_layer_gate_up_down_sample(self) -> None:
        from rankbounds_nvme.q8_store import Q8Store
        from rankbounds_nvme.trace_v2 import TraceDataset

        dataset = TraceDataset.open(
            CALIBRATION,
            expected_model_sha256=AUTHORITATIVE_MODEL_SHA256,
            allow_legacy_v1=False,
        )
        arrays = next(dataset.iter_shards())
        row = int(np.flatnonzero(arrays["layer"] == 39)[0])
        slot = 0
        expert = int(arrays["selected_experts"][row, slot])
        x_gu = np.asarray(arrays["x_gu"][row], dtype=np.float32)
        store = Q8Store(MODEL)

        for projection in ("gate", "up", "down"):
            with self.subTest(projection=projection):
                activation = (
                    x_gu
                    if projection in ("gate", "up")
                    else np.asarray(
                        arrays["x_down"][row, slot], dtype=np.float32
                    )
                )
                captured = np.asarray(
                    arrays[f"{projection}_reference"][row, slot],
                    dtype=np.float32,
                )
                routed = store.routed_tensor(39, projection)
                predicted_parts: list[np.ndarray] = []
                bounds: list[np.ndarray] = []
                exact_parts: list[np.ndarray] = []
                with store.expert(routed, expert) as view:
                    for start in range(0, view.output_size, 128):
                        stop = min(start + 128, view.output_size)
                        evaluation = evaluate_q8_0_rows_avx2(
                            np.asarray(view.scale_bits[start:stop]),
                            np.asarray(view.codes[start:stop]),
                            activation,
                        )
                        predicted_parts.append(evaluation.output)
                        bounds.append(evaluation.shared_q8_backend_bound)
                        exact_parts.append(evaluation.exact_quantized_dot)
                predicted = np.concatenate(predicted_parts)
                radius = np.concatenate(bounds)
                exact = np.concatenate(exact_parts)

                np.testing.assert_array_equal(
                    predicted.view(np.uint32), captured.view(np.uint32)
                )
                self.assertTrue(
                    np.all(
                        np.abs(captured.astype(np.float64) - exact) <= radius
                    )
                )


if __name__ == "__main__":
    unittest.main()
