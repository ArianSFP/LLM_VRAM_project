from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rankbounds_nvme.trace_v2 import (
    LEGACY_TRACE_FORMAT,
    TRACE_FORMAT,
    TraceDataset,
    TraceWriter,
    build_trace_index,
    sha256_file,
    write_trace_shard,
)


MODEL_SHA = "a" * 64


class CompactTraceV2Tests(unittest.TestCase):
    geometry = {
        "layers": 3,
        "experts": 7,
        "experts_per_token": 2,
        "hidden_size": 4,
        "expert_size": 3,
    }

    def _compact_arrays(self) -> dict[str, np.ndarray]:
        records = self.geometry["layers"]
        return {
            "sample_id": np.array(["sample-0"] * records, dtype="<U16"),
            "sequence_id": np.array(["sequence-0"] * records, dtype="<U16"),
            "token_position": np.array([5] * records, dtype=np.int64),
            "prompt_domain": np.array(["code"] * records, dtype="<U16"),
            "context_length": np.array([11] * records, dtype=np.int64),
            "layer": np.arange(records, dtype=np.int16),
            "x_gu": np.arange(records * 4, dtype=np.float32).reshape(
                records, 4
            ),
            "selected_experts": np.array(
                [[0, 1], [1, 2], [2, 3]], dtype=np.int16
            ),
            "routing_weights": np.array(
                [[0.75, 0.25], [0.6, 0.4], [0.55, 0.45]],
                dtype=np.float32,
            ),
            "x_down": (
                np.arange(records * 2 * 3, dtype=np.float16).reshape(
                    records, 2, 3
                )
                / np.float16(8)
            ),
        }

    def _backend(self, *, calibration: bool = False) -> dict[str, object]:
        names = {
            "x_gu": "blk.%d.ffn_gate_inp",
            "selected_experts": "blk.%d.ffn_moe_topk",
            "routing_weights": "blk.%d.ffn_moe_weights",
            "x_down": "blk.%d.ffn_moe_swiglu",
        }
        if calibration:
            names.update(
                {
                    "gate_reference": "blk.%d.ffn_moe_gate",
                    "up_reference": "blk.%d.ffn_moe_up",
                    "swiglu_reference": "blk.%d.ffn_moe_swiglu",
                    "down_reference": "blk.%d.ffn_moe_down",
                    "aggregate_reference": "blk.%d.ffn_moe_out",
                }
            )
        return {
            "llama_cpp_commit": "0123456789abcdef0123456789abcdef01234567",
            "build_flags": ["GGML_CUDA=OFF", "RANKTRACE=ON"],
            "cpu_backend": "ggml-cpu",
            "gpu_backend": "disabled",
            "kernel_or_operation_identifiers": {
                "router": "mul_mat",
                "gate_up": "mul_mat_id",
                "down": "mul_mat_id",
            },
            "graph_tensor_names": names,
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
        calibration: bool = False,
    ) -> dict[str, object]:
        tensor_names = [
            "x_gu",
            "selected_experts",
            "routing_weights",
            "x_down",
        ]
        dimensions: dict[str, list[int]] = {
            "x_gu": [4],
            "selected_experts": [2],
            "routing_weights": [2],
            "x_down": [2, 3],
        }
        if calibration:
            tensor_names.extend(
                [
                    "gate_reference",
                    "up_reference",
                    "swiglu_reference",
                    "down_reference",
                    "aggregate_reference",
                ]
            )
            dimensions.update(
                {
                    "gate_reference": [2, 3],
                    "up_reference": [2, 3],
                    "swiglu_reference": [2, 3],
                    "down_reference": [2, 4],
                    "aggregate_reference": [4],
                }
            )
        raw_dtypes = {
            name: arrays[name].dtype.str for name in tensor_names
        }
        raw_strides = {
            name: list(np.ascontiguousarray(arrays[name][0]).strides)
            for name in tensor_names
        }
        return {
            "target_output_dtype": "float32",
            "raw_array_dtypes": raw_dtypes,
            "raw_array_byte_strides": raw_strides,
            "dimensions": dimensions,
            "routing_weight_normalization_scaling_point": (
                "post-top-k softmax, before expert output scaling"
            ),
            "gate_up_fusion_semantics": (
                "fused backend op; x_gu is the shared pre-projection input"
            ),
            "swiglu_materialization_semantics": (
                "x_down is the owned silu(gate)*up value before down"
            ),
            "down_reduction_semantics": (
                "selected-expert outputs are multiplied by routing weights "
                "then reduced in selected-expert order"
            ),
        }

    def _write_compact(
        self,
        directory: Path,
        arrays: dict[str, np.ndarray] | None = None,
        *,
        model_sha: str = MODEL_SHA,
        semantics: dict[str, object] | None = None,
        backend: dict[str, object] | None = None,
    ) -> Path:
        data = self._compact_arrays() if arrays is None else arrays
        writer = TraceWriter(
            directory / "manifest.json",
            capture_mode="compact",
            model_sha256=model_sha,
            model_path=r"C:\read-only\model.gguf",
            geometry=self.geometry,
            backend=self._backend() if backend is None else backend,
            semantics=(
                self._semantics(data)
                if semantics is None
                else semantics
            ),
        )
        writer.add_shard("sequence-0.npz", data)
        return writer.finalize()

    def test_compact_round_trip_preserves_raw_dtypes_and_builds_index(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            manifest = self._write_compact(Path(temporary))
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(payload["format"], TRACE_FORMAT)
            self.assertEqual(
                payload["semantics"]["raw_array_dtypes"]["x_down"],
                np.dtype(np.float16).str,
            )
            self.assertEqual(
                sha256_file(Path(temporary) / "sequence-0.npz"),
                payload["shards"][0]["sha256"],
            )

            dataset = TraceDataset.open(
                manifest,
                expected_model_sha256=MODEL_SHA,
                expected_geometry=self.geometry,
            )
            validation = dataset.validate()
            self.assertEqual(validation.records, 3)
            self.assertEqual(validation.committed_tokens, 1)
            self.assertEqual(validation.layers, (0, 1, 2))
            shard = dataset.read_shard(0)
            self.assertEqual(shard["x_gu"].dtype, np.dtype(np.float32))
            self.assertEqual(shard["x_down"].dtype, np.dtype(np.float16))

            index = build_trace_index(dataset)
            self.assertEqual(
                index.by_key[("sequence-0", 5, 0)].row, 0
            )
            gate = index.occurrences(0, "gate", 0)
            self.assertEqual(len(gate), 1)
            self.assertEqual(gate[0].selected_slot, 0)
            self.assertEqual(
                len(index.occurrences(0, "up", 1)), 1
            )
            self.assertEqual(
                len(index.occurrences(0, "down", 6)), 0
            )

    def test_calibration_full_accepts_references_and_output_checksum(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            arrays = self._compact_arrays()
            records = arrays["layer"].size
            arrays.update(
                {
                    "gate_reference": np.ones(
                        (records, 2, 3), dtype=np.float32
                    ),
                    "up_reference": np.full(
                        (records, 2, 3), 2, dtype=np.float32
                    ),
                    "swiglu_reference": np.full(
                        (records, 2, 3), 3, dtype=np.float32
                    ),
                    "down_reference": np.full(
                        (records, 2, 4), 4, dtype=np.float32
                    ),
                    "aggregate_reference": np.full(
                        (records, 4), 5, dtype=np.float32
                    ),
                    "final_output_checksum": np.array(
                        [hashlib.sha256(f"row-{i}".encode()).hexdigest()
                         for i in range(records)],
                        dtype="<U64",
                    ),
                }
            )
            writer = TraceWriter(
                directory / "manifest.json",
                capture_mode="calibration_full",
                model_sha256=MODEL_SHA,
                model_path=r"C:\read-only\model.gguf",
                geometry=self.geometry,
                backend=self._backend(calibration=True),
                semantics=self._semantics(arrays, calibration=True),
            )
            writer.add_shard("calibration.npz", arrays)
            manifest = writer.finalize()
            result = TraceDataset.open(
                manifest, expected_model_sha256=MODEL_SHA
            ).validate()
            self.assertEqual(result.capture_mode, "calibration_full")
            self.assertEqual(result.finite_fraction, 1.0)

    def test_calibration_requires_all_references_and_final_output(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            arrays = self._compact_arrays()
            records = arrays["layer"].size
            arrays.update(
                {
                    "gate_reference": np.ones(
                        (records, 2, 3), dtype=np.float32
                    ),
                    "up_reference": np.ones(
                        (records, 2, 3), dtype=np.float32
                    ),
                    "swiglu_reference": np.ones(
                        (records, 2, 3), dtype=np.float32
                    ),
                    "down_reference": np.ones(
                        (records, 2, 4), dtype=np.float32
                    ),
                    "aggregate_reference": np.ones(
                        (records, 4), dtype=np.float32
                    ),
                }
            )
            writer = TraceWriter(
                directory / "manifest.json",
                capture_mode="calibration_full",
                model_sha256=MODEL_SHA,
                model_path=r"C:\read-only\model.gguf",
                geometry=self.geometry,
                backend=self._backend(calibration=True),
                semantics=self._semantics(arrays, calibration=True),
            )
            writer.add_shard("calibration.npz", arrays)
            manifest = writer.finalize()
            with self.assertRaisesRegex(ValueError, "final_logits"):
                TraceDataset.open(manifest).validate()

    def test_duplicate_record_key_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            arrays = self._compact_arrays()
            duplicate = {
                name: np.concatenate([value, value[:1]], axis=0)
                for name, value in arrays.items()
            }
            manifest = self._write_compact(Path(temporary), duplicate)
            with self.assertRaisesRegex(ValueError, "duplicate trace record"):
                TraceDataset.open(manifest).validate()

    def test_missing_layer_for_committed_token_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            arrays = {
                name: value[:2] for name, value in self._compact_arrays().items()
            }
            manifest = self._write_compact(Path(temporary), arrays)
            with self.assertRaisesRegex(ValueError, "missing layer records"):
                TraceDataset.open(manifest).validate()
            result = TraceDataset.open(manifest).validate(
                require_complete_layers=False
            )
            self.assertEqual(result.layers, (0, 1))

    def test_expert_range_and_per_record_uniqueness_are_enforced(self) -> None:
        for selected, message in (
            (np.array([[0, 0], [1, 2], [2, 3]], dtype=np.int16),
             "duplicate selected experts"),
            (np.array([[0, 7], [1, 2], [2, 3]], dtype=np.int16),
             "expert ID out of range"),
        ):
            with self.subTest(message=message):
                with tempfile.TemporaryDirectory() as temporary:
                    arrays = self._compact_arrays()
                    arrays["selected_experts"] = selected
                    semantics = self._semantics(arrays)
                    manifest = self._write_compact(
                        Path(temporary), arrays, semantics=semantics
                    )
                    with self.assertRaisesRegex(ValueError, message):
                        TraceDataset.open(manifest).validate()

    def test_nonfinite_shape_and_raw_dtype_mismatches_are_rejected(self) -> None:
        cases: list[tuple[str, dict[str, np.ndarray], str]] = []
        nonfinite = self._compact_arrays()
        nonfinite["x_gu"][0, 0] = np.nan
        cases.append(("nonfinite", nonfinite, "nonfinite"))

        wrong_shape = self._compact_arrays()
        wrong_shape["x_gu"] = np.ones((3, 5), dtype=np.float32)
        cases.append(("shape", wrong_shape, "shape"))

        wrong_dtype = self._compact_arrays()
        wrong_dtype["x_gu"] = wrong_dtype["x_gu"].astype(np.float16)
        cases.append(("dtype", wrong_dtype, "raw backend dtype"))

        for label, arrays, message in cases:
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as temporary:
                    # For the dtype case retain the original float32 declaration;
                    # the other cases use declarations matching their storage.
                    semantics = self._semantics(arrays)
                    if label == "dtype":
                        semantics["raw_array_dtypes"]["x_gu"] = np.dtype(
                            np.float32
                        ).str
                    manifest = self._write_compact(
                        Path(temporary), arrays, semantics=semantics
                    )
                    with self.assertRaisesRegex(ValueError, message):
                        TraceDataset.open(manifest).validate()

    def test_model_sha_and_shard_checksum_are_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            manifest = self._write_compact(directory)
            with self.assertRaisesRegex(ValueError, "authoritative GGUF"):
                TraceDataset.open(
                    manifest, expected_model_sha256="b" * 64
                )

            shard = directory / "sequence-0.npz"
            with shard.open("ab") as stream:
                stream.write(b"tamper")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                TraceDataset.open(manifest).validate()

    def test_callback_equivalence_can_be_pending_only_for_nonscientific_smoke(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            backend = self._backend()
            backend["callback_enabled_disabled_comparison"] = {
                "status": "not_run"
            }
            manifest = self._write_compact(
                Path(temporary), backend=backend
            )
            with self.assertRaisesRegex(ValueError, "has not passed"):
                TraceDataset.open(manifest).validate()
            result = TraceDataset.open(manifest).validate(
                require_callback_equivalence=False
            )
            self.assertEqual(result.records, 3)

    def test_writer_is_write_once_and_forbids_object_arrays(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            arrays = self._compact_arrays()
            destination = directory / "shard.npz"
            write_trace_shard(destination, arrays)
            with self.assertRaises(FileExistsError):
                write_trace_shard(destination, arrays)

            object_arrays = self._compact_arrays()
            object_arrays["sequence_id"] = np.array(
                ["sequence-0"] * 3, dtype=object
            )
            with self.assertRaisesRegex(ValueError, "allow_pickle=False"):
                write_trace_shard(directory / "object.npz", object_arrays)

    def test_v1_reader_maps_swiglu_reference_to_x_down(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            compact = self._compact_arrays()
            records = compact["layer"].size
            arrays = {
                name: value
                for name, value in compact.items()
                if name != "x_down"
            }
            arrays.update(
                {
                    "gate_reference": np.ones(
                        (records, 2, 3), dtype=np.float32
                    ),
                    "up_reference": np.ones(
                        (records, 2, 3), dtype=np.float32
                    ),
                    "swiglu_reference": np.full(
                        (records, 2, 3), 9, dtype=np.float32
                    ),
                    "down_reference": np.ones(
                        (records, 2, 4), dtype=np.float32
                    ),
                    "aggregate_reference": np.ones(
                        (records, 4), dtype=np.float32
                    ),
                }
            )
            shard = directory / "legacy.npz"
            np.savez(shard, **arrays)
            manifest = directory / "legacy.json"
            manifest.write_text(
                json.dumps(
                    {
                        "format": LEGACY_TRACE_FORMAT,
                        "model_sha256": MODEL_SHA,
                        "geometry": self.geometry,
                        "backend": {
                            "used_for_timing": False,
                            "instrumented_output_match": {"status": "pass"},
                        },
                        "semantics": {
                            "array_dtypes": {
                                name: value.dtype.str
                                for name, value in arrays.items()
                            }
                        },
                        "shards": [
                            {
                                "path": shard.name,
                                "sha256": sha256_file(shard),
                                "records": records,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            dataset = TraceDataset.open(
                manifest, expected_model_sha256=MODEL_SHA
            )
            result = dataset.validate()
            self.assertEqual(result.format, LEGACY_TRACE_FORMAT)
            loaded = dataset.read_shard(0)
            np.testing.assert_array_equal(
                loaded["x_down"], loaded["swiglu_reference"]
            )
            with self.assertRaisesRegex(ValueError, "legacy"):
                TraceDataset.open(manifest, allow_legacy_v1=False)


if __name__ == "__main__":
    unittest.main()
