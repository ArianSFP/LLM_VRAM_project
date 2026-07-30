from __future__ import annotations

from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from rankbounds_nvme.down_aggregate_screen import (
    SYNTHETIC_EVIDENCE_GRADE,
    DownAggregateScreenConfig,
    RecordKey,
    run_down_aggregate_screen,
)
from rankbounds_nvme.out_of_core import GroupKey
from rankbounds_nvme.streaming_basis import write_basis_checkpoint
from rankbounds_nvme.trace_v2 import TraceWriter


WORK_ROOT = Path(__file__).resolve().parents[1]
MODEL_BYTES = b"controlled down aggregate synthetic fixture\n"
MODEL_SHA = hashlib.sha256(MODEL_BYTES).hexdigest()
GEOMETRY = {
    "layers": 1,
    "experts": 16,
    "experts_per_token": 8,
    "hidden_size": 32,
    "expert_size": 32,
}
METHODS = ("activation_pca", "random_control")
RANKS = (0, 1, 2, 4)
PRECISIONS = (64, 16)
VALIDATION_ORDERS = (
    (7, 2, 5, 0, 6, 1, 4, 3),
    (3, 6, 1, 7, 0, 4, 2, 5),
)


def _backend() -> dict[str, object]:
    return {
        "llama_cpp_commit": "2" * 40,
        "build_flags": ["SYNTHETIC_DOWN_AGGREGATE_FIXTURE=ON"],
        "cpu_backend": "controlled-test-cpu",
        "gpu_backend": "disabled",
        "kernel_or_operation_identifiers": {
            "fixture": "ordered-numpy-control"
        },
        "graph_tensor_names": {
            "x_gu": "fixture.x_gu",
            "selected_experts": "fixture.selected_experts",
            "routing_weights": "fixture.routing_weights",
            "x_down": "fixture.x_down",
        },
        "callback_enabled_disabled_comparison": {
            "status": "pass",
            "committed_tokens_exact": True,
            "final_checksum_exact": True,
            "dropped_records": 0,
            "queue_stalls": 0,
        },
        "used_for_timing": False,
    }


def _semantics(arrays: dict[str, np.ndarray]) -> dict[str, object]:
    tensor_names = (
        "x_gu",
        "selected_experts",
        "routing_weights",
        "x_down",
    )
    return {
        "target_output_dtype": "float16",
        "raw_array_dtypes": {
            name: arrays[name].dtype.str for name in tensor_names
        },
        "raw_array_byte_strides": {
            name: list(np.ascontiguousarray(arrays[name][0]).strides)
            for name in tensor_names
        },
        "dimensions": {
            "x_gu": [32],
            "selected_experts": [8],
            "routing_weights": [8],
            "x_down": [8, 32],
        },
        "routing_weight_normalization_scaling_point": (
            "post-top-k normalized fixture weights"
        ),
        "gate_up_fusion_semantics": (
            "fixture x_gu is the shared pre-projection input"
        ),
        "swiglu_materialization_semantics": (
            "fixture x_down is materialized before down projection"
        ),
        "down_reduction_semantics": (
            "fixture multiplies and sums slots zero through seven in "
            "captured selected-expert order"
        ),
    }


def _trace_arrays() -> dict[str, np.ndarray]:
    coordinates = np.arange(32, dtype=np.float32) / np.float32(64)
    selected = np.asarray(
        (
            (8, 9, 10, 11, 12, 13, 14, 15),
            VALIDATION_ORDERS[0],
            VALIDATION_ORDERS[1],
        ),
        dtype=np.int16,
    )
    weights = np.asarray(
        (
            (0.20, 0.15, 0.14, 0.13, 0.12, 0.10, 0.09, 0.07),
            (0.31, 0.17, 0.14, 0.12, 0.09, 0.07, 0.06, 0.04),
            (0.04, 0.07, 0.10, 0.12, 0.14, 0.15, 0.17, 0.21),
        ),
        dtype=np.float32,
    )
    x_down = np.empty((3, 8, 32), dtype=np.float32)
    for record in range(3):
        for slot in range(8):
            if slot % 2:
                vector = coordinates[::-1]
            else:
                vector = coordinates
            x_down[record, slot] = (
                vector
                + np.float32((record + 1) / 8)
                + np.float32(slot / 64)
            )
    return {
        "sample_id": np.asarray(
            ("train-sample", "validation-a", "validation-b"),
            dtype="<U32",
        ),
        "sequence_id": np.asarray(
            ("train-sequence", "validation-sequence", "validation-sequence"),
            dtype="<U32",
        ),
        "token_position": np.asarray((0, 1, 2), dtype=np.int64),
        "prompt_domain": np.asarray(
            ("prose", "code", "code"), dtype="<U16"
        ),
        "context_length": np.asarray((4, 8, 9), dtype=np.int64),
        "layer": np.zeros(3, dtype=np.int16),
        "x_gu": np.stack(
            (
                coordinates + np.float32(0.125),
                coordinates + np.float32(0.250),
                coordinates + np.float32(0.375),
            )
        ),
        "selected_experts": selected,
        "routing_weights": weights,
        "x_down": x_down,
    }


def _synthetic_matrices(
    key: GroupKey,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    row, column = np.indices((32, 32))
    base = (
        ((row * 3 + column * 5 + key.expert * 7) % 13) - 6
    ).astype(np.float64) / 256.0
    residual = (
        ((row * 11 + column * 2 + key.expert * 3) % 9) - 4
    ).astype(np.float64) / 1024.0
    authoritative = base + residual
    for values in (authoritative, base, residual):
        values.flags.writeable = False
    return authoritative, base, residual


class _SyntheticLoaderFactory:
    def __init__(self) -> None:
        self.loader_calls: list[list[GroupKey]] = []

    def __call__(self, codec: str):
        loaded: list[GroupKey] = []
        self.loader_calls.append(loaded)

        @contextmanager
        def load(key: GroupKey):
            loaded.append(key)
            authoritative, base, residual = _synthetic_matrices(key)
            yield SimpleNamespace(
                key=key,
                codec=codec,
                authoritative=authoritative,
                base=base,
                residual=residual,
                input_size=32,
                output_size=32,
            )

        return load


def _array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _ordered_reference(
    selected: np.ndarray,
    weights: np.ndarray,
    x_down: np.ndarray,
) -> np.ndarray:
    total = np.zeros(32, dtype=np.float64)
    for slot in range(8):
        key = GroupKey(0, "down", int(selected[slot]))
        authoritative, _, _ = _synthetic_matrices(key)
        output = authoritative @ np.asarray(x_down[slot], dtype=np.float64)
        total = np.asarray(
            total + float(weights[slot]) * output, dtype=np.float64
        )
    return total


class DownAggregateScreenTests(unittest.TestCase):
    def setUp(self) -> None:
        (WORK_ROOT / "tmp").mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(
            prefix="down-aggregate-", dir=WORK_ROOT / "tmp"
        )
        self.root = Path(self.temporary.name)
        self.model_path = self.root / "synthetic-model.fixture"
        self.model_path.write_bytes(MODEL_BYTES)
        self.arrays = _trace_arrays()
        writer = TraceWriter(
            self.root / "trace" / "manifest.json",
            capture_mode="compact",
            model_sha256=MODEL_SHA,
            model_path=self.model_path,
            geometry=GEOMETRY,
            backend=_backend(),
            semantics=_semantics(self.arrays),
            compressed=False,
        )
        writer.add_shard("screening.npz", self.arrays)
        self.manifest = writer.finalize()
        self.basis_root = self.root / "bases"
        identity = np.eye(32, dtype=np.float64)
        for method in METHODS:
            basis = identity[:, : max(RANKS)]
            if method == "random_control":
                basis = basis[:, ::-1]
            write_basis_checkpoint(
                self.basis_root / "high2_centered",
                basis,
                method=method,
                layer=0,
                projection="down",
                training_sequences=("train-sequence",),
                seed=29,
                approximation="controlled orthonormal fixture",
                source_hashes=("3" * 64,),
            )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _config(self, output: Path) -> DownAggregateScreenConfig:
        return DownAggregateScreenConfig(
            model_path=self.model_path,
            compact_manifest=self.manifest,
            basis_root=self.basis_root,
            output_directory=output,
            sequence_splits={
                "train-sequence": "train",
                "validation-sequence": "validation",
            },
            split="validation",
            codecs=("high2_centered",),
            methods=METHODS,
            ranks=RANKS,
            coefficient_precisions=PRECISIONS,
            target_dtype="float16",
            expected_model_sha256=MODEL_SHA,
            expected_geometry=GEOMETRY,
            run_id="synthetic-down-aggregate",
            synthetic_fixture=True,
        )

    def test_containment_order_and_resume_identity(self) -> None:
        resumed_output = self.root / "resumed"
        first_loader = _SyntheticLoaderFactory()
        partial = run_down_aggregate_screen(
            self._config(resumed_output),
            group_loader_factory=first_loader,
            max_new_records=1,
            resume_command="resume-synthetic-down-aggregate",
        )
        self.assertFalse(partial.complete)
        self.assertEqual(partial.status, "awaiting_resume")
        self.assertEqual(partial.completed_records, 1)
        self.assertEqual(partial.soundness_failures, 0)
        self.assertEqual(
            first_loader.loader_calls[0],
            [
                GroupKey(0, "down", expert)
                for expert in VALIDATION_ORDERS[0]
            ],
        )

        resume_loader = _SyntheticLoaderFactory()
        resumed = run_down_aggregate_screen(
            self._config(resumed_output),
            group_loader_factory=resume_loader,
        )
        self.assertTrue(resumed.complete)
        self.assertEqual(resumed.status, "complete")
        self.assertEqual(resumed.newly_completed_records, 1)
        self.assertEqual(resumed.skipped_completed_records, 1)
        self.assertEqual(resumed.soundness_failures, 0)
        self.assertEqual(
            resume_loader.loader_calls[0],
            [
                GroupKey(0, "down", expert)
                for expert in VALIDATION_ORDERS[1]
            ],
        )

        clean_loader = _SyntheticLoaderFactory()
        clean = run_down_aggregate_screen(
            self._config(self.root / "clean"),
            group_loader_factory=clean_loader,
        )
        self.assertTrue(clean.complete)
        self.assertEqual(clean.soundness_failures, 0)
        self.assertEqual(resumed.scientific_sha256, clean.scientific_sha256)
        self.assertEqual(resumed.reference_hashes, clean.reference_hashes)
        self.assertEqual(
            clean_loader.loader_calls[0],
            [
                GroupKey(0, "down", expert)
                for order in VALIDATION_ORDERS
                for expert in order
            ],
        )
        self.assertTrue(
            all(key.expert < 8 for key in clean_loader.loader_calls[0])
        )

        for row, token_position in ((1, 1), (2, 2)):
            expected = _ordered_reference(
                self.arrays["selected_experts"][row],
                self.arrays["routing_weights"][row],
                self.arrays["x_down"][row],
            )
            key = RecordKey(
                "validation-sequence", token_position, 0
            ).checkpoint_key
            self.assertEqual(
                resumed.reference_hashes[key], _array_sha256(expected)
            )

        with resumed.soundness_table.open(
            "r", newline="", encoding="utf-8"
        ) as stream:
            audit = list(csv.DictReader(stream))
        self.assertTrue(audit)
        self.assertEqual({row["status"] for row in audit}, {"pass"})
        self.assertEqual(
            sum(int(row["failures"]) for row in audit), 0
        )
        self.assertEqual(
            {row["evidence_grade"] for row in audit},
            {SYNTHETIC_EVIDENCE_GRADE},
        )

        checkpoint = json.loads(
            (resumed_output / "checkpoint.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(len(checkpoint["completed"]), 2)
        for entry in checkpoint["completed"].values():
            result_path = resumed_output / entry["path"]
            record = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertEqual(
                record["routing_order_semantics"],
                "selected_experts/routing_weights/x_down consumed by slot "
                "0 through 7 without sorting",
            )
            for item in record["configurations"]:
                fallback = item["fallback"]
                unresolved = item["aggregate_unresolved_rows"]
                self.assertEqual(
                    fallback["exact_residual_rows"], 8 * unresolved
                )
                self.assertEqual(item["soundness_failures"], 0)
                geometry = item["unresolved_row_geometry"]
                self.assertEqual(
                    geometry["schema"],
                    "rankbounds-unresolved-row-geometry-v1",
                )
                self.assertEqual(
                    geometry["unresolved_rows"], unresolved
                )
                if int(item["rank"]) == min(RANKS):
                    self.assertIsNone(
                        geometry["progress_from_previous_rank"]
                    )
                else:
                    self.assertIsNotNone(
                        geometry["progress_from_previous_rank"]
                    )

        with resumed.down_aggregate_table.open(
            "r", newline="", encoding="utf-8"
        ) as stream:
            aggregate_rows = list(csv.DictReader(stream))
        self.assertEqual(
            len(aggregate_rows),
            len(METHODS) * len(RANKS) * len(PRECISIONS),
        )
        self.assertEqual(
            {row["split"] for row in aggregate_rows}, {"validation"}
        )
        self.assertEqual(
            {row["evidence_grade"] for row in aggregate_rows},
            {SYNTHETIC_EVIDENCE_GRADE},
        )


if __name__ == "__main__":
    unittest.main()
