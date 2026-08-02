from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rankbounds_nvme.traces import TRACE_FORMAT, TraceDataset


class TraceTests(unittest.TestCase):
    def _make_trace(self, directory: Path) -> tuple[Path, str]:
        records, hidden, expert_width, active = 2, 6, 3, 2
        shard = directory / "shard.npz"
        np.savez(
            shard,
            sample_id=np.array(["a", "b"]),
            sequence_id=np.array(["s1", "s2"]),
            token_position=np.array([0, 0], dtype=np.int64),
            prompt_domain=np.array(["code", "prose"]),
            context_length=np.array([1, 1], dtype=np.int64),
            layer=np.array([0, 1], dtype=np.int64),
            x_gu=np.ones((records, hidden), dtype=np.float32),
            selected_experts=np.array([[0, 1], [2, 3]], dtype=np.int32),
            routing_weights=np.full((records, active), 0.5, dtype=np.float32),
            gate_reference=np.ones(
                (records, active, expert_width), dtype=np.float32
            ),
            up_reference=np.ones(
                (records, active, expert_width), dtype=np.float32
            ),
            swiglu_reference=np.ones(
                (records, active, expert_width), dtype=np.float32
            ),
            down_reference=np.ones(
                (records, active, hidden), dtype=np.float32
            ),
            aggregate_reference=np.ones((records, hidden), dtype=np.float32),
        )
        digest = hashlib.sha256(shard.read_bytes()).hexdigest()
        with np.load(shard, allow_pickle=False) as archive:
            array_dtypes = {
                name: str(archive[name].dtype) for name in archive.files
            }
        model_hash = "a" * 64
        manifest = directory / "manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "format": TRACE_FORMAT,
                    "model_sha256": model_hash,
                    "backend": {
                        "name": "test",
                        "commit": "test",
                        "build_flags": ["TRACE_ONLY=1"],
                        "kernel_identifiers": {
                            "gate": "test_gate",
                            "up": "test_up",
                            "down": "test_down",
                        },
                        "arithmetic_contract": "controlled-test-float32",
                        "used_for_timing": False,
                        "instrumented_output_match": {
                            "status": "pass",
                            "cases": 2,
                        },
                    },
                    "semantics": {
                        "target_dtype": "float32",
                        "array_dtypes": array_dtypes,
                        "tensor_semantics": {
                            name: f"controlled test semantics for {name}"
                            for name in (
                                "x_gu",
                                "selected_experts",
                                "routing_weights",
                                "gate_reference",
                                "up_reference",
                                "swiglu_reference",
                                "down_reference",
                                "aggregate_reference",
                            )
                        },
                        "routing_weight_stage": "normalized",
                        "gate_up_materialization": "separate outputs",
                        "swiglu_materialization": "silu(gate)*up",
                    },
                    "geometry": {
                        "layers": 2,
                        "experts": 4,
                        "experts_per_token": active,
                        "hidden_size": hidden,
                        "expert_size": expert_width,
                    },
                    "shards": [
                        {
                            "path": shard.name,
                            "sha256": digest,
                            "records": records,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        return manifest, model_hash

    def test_valid_trace(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest, model_hash = self._make_trace(Path(directory))
            dataset = TraceDataset.open(
                manifest, expected_model_sha256=model_hash
            )
            validation = dataset.validate()
            self.assertEqual(validation.records, 2)
            self.assertEqual(validation.sequences, 2)
            self.assertEqual(validation.layers, (0, 1))

    def test_model_hash_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest, _ = self._make_trace(Path(directory))
            with self.assertRaises(ValueError):
                TraceDataset.open(manifest, expected_model_sha256="b" * 64)

    def test_missing_backend_contract_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest, _ = self._make_trace(Path(directory))
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            payload["backend"] = {}
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                TraceDataset.open(manifest).validate()

    def test_expected_geometry_and_declared_dtype_are_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest, _ = self._make_trace(Path(directory))
            with self.assertRaises(ValueError):
                TraceDataset.open(
                    manifest,
                    expected_geometry={
                        "layers": 40,
                        "experts": 256,
                        "experts_per_token": 8,
                        "hidden_size": 2048,
                        "expert_size": 512,
                    },
                ).validate()

            payload = json.loads(manifest.read_text(encoding="utf-8"))
            payload["semantics"]["array_dtypes"]["x_gu"] = "float16"
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                TraceDataset.open(manifest).validate()


if __name__ == "__main__":
    unittest.main()
