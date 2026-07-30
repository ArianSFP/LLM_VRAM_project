from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rankbounds_nvme.backend_reference import (
    BACKEND_REFERENCE_FORMAT,
    compare_calibration_references,
)
from rankbounds_nvme.q8_store import Q8Store
from rankbounds_nvme.trace_v2 import TraceWriter, sha256_file
from tests import test_gguf_q8 as gguf_fixture


class BackendReferenceTests(unittest.TestCase):
    geometry = {
        "layers": 1,
        "experts": gguf_fixture._EXPERTS,
        "experts_per_token": gguf_fixture._EXPERTS,
        "hidden_size": gguf_fixture._HIDDEN,
        "expert_size": gguf_fixture._EXPERT_SIZE,
    }

    def _backend(self) -> dict[str, object]:
        return {
            "llama_cpp_commit": "1" * 40,
            "build_flags": ["synthetic-fixture"],
            "cpu_backend": "numpy-test-control",
            "gpu_backend": "disabled",
            "kernel_or_operation_identifiers": {
                "gate_up": "synthetic-matvec",
                "down": "synthetic-matvec",
                "router": "fixed",
            },
            "graph_tensor_names": {
                "x_gu": "fixture.x_gu",
                "selected_experts": "fixture.selected",
                "routing_weights": "fixture.routing",
                "x_down": "fixture.x_down",
                "gate_reference": "fixture.gate",
                "up_reference": "fixture.up",
                "swiglu_reference": "fixture.swiglu",
                "down_reference": "fixture.down",
                "aggregate_reference": "fixture.aggregate",
            },
            "callback_enabled_disabled_comparison": {
                "status": "pass",
                "committed_tokens_exact": True,
                "final_checksum_exact": True,
                "dropped_records": 0,
            },
            "used_for_timing": False,
        }

    def _semantics(
        self,
        arrays: dict[str, np.ndarray],
        *,
        reduction: str = "selected order fixture reduction",
    ) -> dict[str, object]:
        names = (
            "x_gu",
            "selected_experts",
            "routing_weights",
            "x_down",
            "gate_reference",
            "up_reference",
            "swiglu_reference",
            "down_reference",
            "aggregate_reference",
        )
        dimensions = {
            "x_gu": [gguf_fixture._HIDDEN],
            "selected_experts": [gguf_fixture._EXPERTS],
            "routing_weights": [gguf_fixture._EXPERTS],
            "x_down": [
                gguf_fixture._EXPERTS,
                gguf_fixture._EXPERT_SIZE,
            ],
            "gate_reference": [
                gguf_fixture._EXPERTS,
                gguf_fixture._EXPERT_SIZE,
            ],
            "up_reference": [
                gguf_fixture._EXPERTS,
                gguf_fixture._EXPERT_SIZE,
            ],
            "swiglu_reference": [
                gguf_fixture._EXPERTS,
                gguf_fixture._EXPERT_SIZE,
            ],
            "down_reference": [
                gguf_fixture._EXPERTS,
                gguf_fixture._HIDDEN,
            ],
            "aggregate_reference": [gguf_fixture._HIDDEN],
        }
        return {
            "target_output_dtype": "float32",
            "raw_array_dtypes": {
                name: arrays[name].dtype.str for name in names
            },
            "raw_array_byte_strides": {
                name: list(np.ascontiguousarray(arrays[name][0]).strides)
                for name in names
            },
            "dimensions": dimensions,
            "routing_weight_normalization_scaling_point": (
                "fixed normalized fixture weights before output scaling"
            ),
            "gate_up_fusion_semantics": (
                "fixture shares x_gu before separate projection references"
            ),
            "swiglu_materialization_semantics": (
                "x_down is the captured materialized swiglu reference"
            ),
            "down_reduction_semantics": reduction,
        }

    @staticmethod
    def _silu32(values: np.ndarray) -> np.ndarray:
        source = np.asarray(values, dtype=np.float32)
        return source / (
            np.float32(1.0) + np.exp(-source)
        )

    def _arrays(
        self,
        model: Path,
        *,
        sequence_id: str = "fixture-sequence",
    ) -> dict[str, np.ndarray]:
        store = Q8Store(model)
        x_gu = np.linspace(
            -0.02,
            0.025,
            gguf_fixture._HIDDEN,
            dtype=np.float32,
        )
        selected = np.arange(gguf_fixture._EXPERTS, dtype=np.int16)
        routing = np.asarray([0.375, 0.625], dtype=np.float32)
        gate = np.empty(
            (gguf_fixture._EXPERTS, gguf_fixture._EXPERT_SIZE),
            dtype=np.float32,
        )
        up = np.empty_like(gate)
        for slot, expert in enumerate(selected):
            gate[slot] = (
                store.dequantized_matrix(0, int(expert), "gate", np.float32)
                @ x_gu
            )
            up[slot] = (
                store.dequantized_matrix(0, int(expert), "up", np.float32)
                @ x_gu
            )
        swiglu = self._silu32(gate) * up
        down = np.empty(
            (gguf_fixture._EXPERTS, gguf_fixture._HIDDEN),
            dtype=np.float32,
        )
        for slot, expert in enumerate(selected):
            down[slot] = (
                store.dequantized_matrix(0, int(expert), "down", np.float32)
                @ swiglu[slot]
            )
        aggregate = np.zeros(gguf_fixture._HIDDEN, dtype=np.float32)
        for slot in range(gguf_fixture._EXPERTS):
            aggregate += routing[slot] * down[slot]
        return {
            "sample_id": np.asarray(["fixture-sample"], dtype="<U32"),
            "sequence_id": np.asarray([sequence_id], dtype="<U32"),
            "token_position": np.asarray([3], dtype=np.int64),
            "prompt_domain": np.asarray(["synthetic_test"], dtype="<U32"),
            "context_length": np.asarray([9], dtype=np.int64),
            "layer": np.asarray([0], dtype=np.int16),
            "x_gu": x_gu[np.newaxis, :].copy(order="C"),
            "selected_experts": selected[np.newaxis, :].copy(order="C"),
            "routing_weights": routing[np.newaxis, :].copy(order="C"),
            "x_down": swiglu[np.newaxis, :, :].copy(order="C"),
            "gate_reference": gate[np.newaxis, :, :].copy(order="C"),
            "up_reference": up[np.newaxis, :, :].copy(order="C"),
            "swiglu_reference": swiglu[np.newaxis, :, :].copy(order="C"),
            "down_reference": down[np.newaxis, :, :].copy(order="C"),
            "aggregate_reference": aggregate[np.newaxis, :].copy(order="C"),
            "final_output_checksum": np.asarray(
                [hashlib.sha256(sequence_id.encode("utf-8")).hexdigest()],
                dtype="<U64",
            ),
        }

    def _write_trace(
        self,
        directory: Path,
        model: Path,
        arrays: dict[str, np.ndarray],
        *,
        declared_model_sha: str | None = None,
        reduction: str = "selected order fixture reduction",
    ) -> Path:
        writer = TraceWriter(
            directory / "manifest.json",
            capture_mode="calibration_full",
            model_sha256=(
                sha256_file(model)
                if declared_model_sha is None
                else declared_model_sha
            ),
            model_path=model,
            geometry=self.geometry,
            backend=self._backend(),
            semantics=self._semantics(arrays, reduction=reduction),
        )
        writer.add_shard("calibration.npz", arrays)
        return writer.finalize()

    def test_writes_separate_projection_precision_and_aggregate_results(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "tiny.gguf"
            gguf_fixture._write_test_gguf(model)
            model_sha = sha256_file(model)
            arrays = self._arrays(model)
            manifest = self._write_trace(
                root / "trace", model, arrays
            )

            artifacts = compare_calibration_references(
                model,
                manifest,
                root / "output",
                expected_model_sha256=model_sha,
                row_chunk_size=7,
                hard_case_limit=12,
            )

            self.assertEqual(artifacts.records, 1)
            self.assertEqual(artifacts.projection_loads, 6)
            self.assertEqual(
                artifacts.semantic_checks,
                gguf_fixture._EXPERTS * gguf_fixture._EXPERT_SIZE,
            )
            self.assertTrue(artifacts.comparison_csv.is_file())
            self.assertTrue(artifacts.hard_cases_csv.is_file())
            summary = json.loads(
                artifacts.summary_json.read_text(encoding="utf-8")
            )
            self.assertEqual(summary["format"], BACKEND_REFERENCE_FORMAT)
            self.assertEqual(
                summary["fixture_status"], "explicit_synthetic_test_fixture"
            )
            self.assertFalse(
                summary["empirical_interpretation"][
                    "observed_maxima_are_proven_bounds"
                ]
            )
            resources = summary["resources"]
            self.assertFalse(resources["full_projection_materialized"])
            self.assertEqual(
                resources["maximum_simultaneously_open_projection_mmaps"], 1
            )
            self.assertEqual(resources["maximum_dequantized_rows"], 7)
            self.assertEqual(resources["q8_projection_loads"], 6)
            self.assertIsNone(resources["observed_physical_disk_read_bytes"])

            with artifacts.comparison_csv.open(
                encoding="utf-8", newline=""
            ) as stream:
                rows = list(csv.DictReader(stream))
            detail = [row for row in rows if row["scope"] == "occurrence"]
            summaries = [
                row for row in rows
                if row["scope"] == "projection_summary"
            ]
            self.assertTrue(detail)
            self.assertTrue(summaries)
            self.assertTrue(
                any(
                    row["projection"] == "gate"
                    and row["comparison"]
                    == "float64_reference_vs_captured_backend"
                    for row in detail
                )
            )
            self.assertTrue(
                any(
                    row["projection"] == "down_aggregate"
                    and row["comparison"]
                    == "float32_reference_vs_captured_backend"
                    for row in detail
                )
            )
            self.assertTrue(
                any(
                    row["projection"] == "down_reduction"
                    and row["comparison"]
                    == "captured_down_float32_ordered_reduction"
                    for row in detail
                )
            )
            self.assertTrue(
                all(
                    row["empirical_max_is_proven_bound"] == "False"
                    for row in rows
                )
            )
            with artifacts.hard_cases_csv.open(
                encoding="utf-8", newline=""
            ) as stream:
                hard_cases = list(csv.DictReader(stream))
            self.assertGreater(len(hard_cases), 0)
            self.assertLessEqual(len(hard_cases), 12)
            self.assertEqual(hard_cases[0]["hard_case_rank"], "1")

    def test_rejects_x_down_swiglu_semantic_mismatch_without_outputs(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "tiny.gguf"
            gguf_fixture._write_test_gguf(model)
            arrays = self._arrays(model)
            arrays["x_down"] = arrays["x_down"].copy()
            arrays["x_down"][0, 0, 0] += np.float32(1)
            manifest = self._write_trace(
                root / "trace", model, arrays
            )
            output = root / "output"
            with self.assertRaisesRegex(ValueError, "x_down"):
                compare_calibration_references(
                    model,
                    manifest,
                    output,
                    expected_model_sha256=sha256_file(model),
                )
            self.assertFalse(output.exists())

    def test_rejects_wrong_trace_model_hash_and_nonfinite_trace(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "tiny.gguf"
            gguf_fixture._write_test_gguf(model)
            actual_sha = sha256_file(model)
            wrong_arrays = self._arrays(model, sequence_id="wrong-hash")
            wrong_manifest = self._write_trace(
                root / "wrong",
                model,
                wrong_arrays,
                declared_model_sha="a" * 64,
            )
            with self.assertRaisesRegex(ValueError, "model SHA-256"):
                compare_calibration_references(
                    model,
                    wrong_manifest,
                    root / "wrong-output",
                    expected_model_sha256=actual_sha,
                )

            nonfinite_arrays = self._arrays(
                model, sequence_id="nonfinite"
            )
            nonfinite_arrays["gate_reference"] = (
                nonfinite_arrays["gate_reference"].copy()
            )
            nonfinite_arrays["gate_reference"][0, 0, 0] = np.nan
            nonfinite_manifest = self._write_trace(
                root / "nonfinite", model, nonfinite_arrays
            )
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                compare_calibration_references(
                    model,
                    nonfinite_manifest,
                    root / "nonfinite-output",
                    expected_model_sha256=actual_sha,
                )

    def test_rejects_incompatible_semantics_across_manifests(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "tiny.gguf"
            gguf_fixture._write_test_gguf(model)
            first = self._arrays(model, sequence_id="first")
            second = self._arrays(model, sequence_id="second")
            manifest_one = self._write_trace(
                root / "trace-one", model, first
            )
            manifest_two = self._write_trace(
                root / "trace-two",
                model,
                second,
                reduction="different ordered-reduction declaration",
            )
            with self.assertRaisesRegex(
                ValueError, "incompatible backend semantics"
            ):
                compare_calibration_references(
                    model,
                    (manifest_one, manifest_two),
                    root / "output",
                    expected_model_sha256=sha256_file(model),
                )


if __name__ == "__main__":
    unittest.main()
