from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rankbounds_nvme.raw_capture import (
    AssemblyContract,
    PINNED_LLAMA_COMMIT,
    assemble_raw_capture,
    load_raw_capture,
)
from rankbounds_nvme.trace_v2 import TraceDataset


MODEL_SHA = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)


class RawCaptureTests(unittest.TestCase):
    geometry = {
        "layers": 2,
        "experts": 7,
        "experts_per_token": 2,
        "hidden_size": 4,
        "expert_size": 3,
    }

    def _write_raw(self, root: Path) -> None:
        payload = bytearray()
        records = []
        roles = {
            "x_gu": np.arange(4, dtype=np.float32),
            "selected_experts": np.array([1, 3], dtype=np.int32),
            "routing_weights": np.array([0.75, 0.25], dtype=np.float32),
            # Raw GGML dimension order is [width, active].
            "x_down": np.arange(6, dtype=np.float32).reshape(2, 3).T,
        }
        names = {
            "x_gu": "attn_post_norm",
            "selected_experts": "ffn_moe_topk",
            "routing_weights": "ffn_moe_weights_norm",
            "x_down": "ffn_moe_swiglu",
        }
        for layer in range(2):
            for role, value in roles.items():
                value = np.ascontiguousarray(value)
                data = value.tobytes()
                offset = len(payload)
                payload.extend(data)
                shape = list(value.shape) + [1] * (4 - value.ndim)
                strides = list(value.strides)
                next_stride = value.nbytes
                while len(strides) < 4:
                    strides.append(next_stride)
                records.append(
                    {
                        "sample_id": "s",
                        "sequence_id": "sequence",
                        "prompt_domain": "code",
                        "token_position": 0,
                        "absolute_position": 4,
                        "context_length": 5,
                        "token_id": 9,
                        "semantic_role": role,
                        "callback_ask_ordinal": len(records),
                        "name": f"{names[role]}-{layer}",
                        "operation": "MUL_MAT_ID",
                        "operation_description": "op",
                        "dtype": "i32" if role == "selected_experts" else "f32",
                        "shape": shape,
                        "byte_strides": strides,
                        "byte_count": len(data),
                        "flags": 0,
                        "layer": layer,
                        "layer_association": "tensor_name_layer_suffix",
                        "contiguous": True,
                        "contiguous_rows": True,
                        "is_view": False,
                        "fusion": {},
                        "source_tensors": [],
                        "payload_file": "tensors.bin",
                        "payload_offset": offset,
                        "payload_length": len(data),
                        "payload_sha256": hashlib.sha256(data).hexdigest(),
                    }
                )
        binary = root / "tensors.bin"
        binary.write_bytes(payload)
        metadata = root / "tensors.jsonl"
        metadata.write_text(
            "".join(json.dumps(row) + "\n" for row in records),
            encoding="utf-8",
        )
        manifest = {
            "format": "llama-ranktrace-raw-v1",
            "scientific_trace_format": False,
            "mode": "capture",
            "llama_cpp_commit": PINNED_LLAMA_COMMIT,
            "model_path": r"C:\model.gguf",
            "expected_model_sha256": MODEL_SHA,
            "observed_model_sha256": MODEL_SHA,
            "model_sha256_verified_by_tool": True,
            "model_open_policy": {
                "read_only": True,
                "mmap": True,
                "mlock": False,
            },
            "backend": {"cpu_description": "test-cpu"},
            "execution": {
                "teacher_forced": True,
                "free_generation": False,
                "warmup": False,
                "n_batch": 1,
                "n_ubatch": 1,
            },
            "sequence_id": "sequence",
            "committed_token_ids": [9],
            "final_logits_raw_f32_sha256": ["a" * 64],
            "queue": {"dropped_record_count": 0},
            "records_written": len(records),
            "payload_bytes_written": len(payload),
            "output_files": {
                "tensors.jsonl": {
                    "bytes": metadata.stat().st_size,
                    "sha256": hashlib.sha256(metadata.read_bytes()).hexdigest(),
                },
                "tensors.bin": {
                    "bytes": binary.stat().st_size,
                    "sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
                },
            },
        }
        (root / "manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )

    def _contract(self, status: str = "pass") -> AssemblyContract:
        return AssemblyContract(
            callback_comparison={
                "status": status,
                "dropped_records": 0,
                "committed_tokens_exact": True,
                "final_checksum_exact": True,
            },
            routing_weight_normalization_scaling_point="post top-k normalization",
            gate_up_fusion_semantics="separate logical projections",
            swiglu_materialization_semantics="materialized before down",
            down_reduction_semantics="selected order weighted sum",
            target_output_dtype="float32",
            build_flags=("GGML_CUDA=OFF",),
        )

    def test_raw_payload_authentication_and_compact_assembly(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw_dir = root / "raw"
            raw_dir.mkdir()
            self._write_raw(raw_dir)
            raw = load_raw_capture(
                raw_dir, require_tool_hash_verification=True
            )
            manifest = assemble_raw_capture(
                raw,
                root / "v2",
                capture_mode="compact",
                contract=self._contract(),
                geometry=self.geometry,
                scientific=True,
            )
            dataset = TraceDataset.open(
                manifest,
                expected_model_sha256=MODEL_SHA,
                expected_geometry=self.geometry,
            )
            validation = dataset.validate()
            self.assertEqual(validation.records, 2)
            arrays = dataset.read_shard(0)
            self.assertEqual(arrays["x_down"].shape, (2, 2, 3))
            np.testing.assert_array_equal(
                arrays["selected_experts"][0], [1, 3]
            )

    def test_scientific_assembly_requires_equivalence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_raw(root)
            raw = load_raw_capture(
                root, require_tool_hash_verification=True
            )
            with self.assertRaisesRegex(ValueError, "equivalence"):
                assemble_raw_capture(
                    raw,
                    root / "v2",
                    capture_mode="compact",
                    contract=self._contract("pending"),
                    geometry=self.geometry,
                    scientific=True,
                )

    def test_tampered_payload_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_raw(root)
            binary = root / "tensors.bin"
            data = bytearray(binary.read_bytes())
            data[0] ^= 1
            binary.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "checksum|byte-size"):
                load_raw_capture(
                    root, require_tool_hash_verification=True
                )


if __name__ == "__main__":
    unittest.main()
