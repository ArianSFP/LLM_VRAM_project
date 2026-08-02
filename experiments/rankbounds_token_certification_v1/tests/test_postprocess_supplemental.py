from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import tempfile
import tracemalloc
import unittest
from unittest import mock

import numpy as np

from rankbounds_nvme.postprocess_supplemental import (
    CUSTOM_OUTPUT_TABLES,
    HARD_WORKING_SET_LIMIT_BYTES,
    MEMORY_SCENARIO_IDS,
    OUTPUT_TABLES,
    SEAL_DEFICIT_OVERALL_COLUMNS,
    SupplementalPostprocessError,
    TWELVE_GIB,
    _Completed,
    _ObservationStore,
    _ScratchResources,
    _context,
    _guard_working_set,
    _normalise_observations,
    _seal_deficit_overall_rows,
    _validate_deficit_stats,
    postprocess_supplemental,
)
from rankbounds_nvme.pilot import _unresolved_row_geometry
from rankbounds_nvme.rounding import seal_intervals
from rankbounds_nvme.trace_v2 import TraceWriter


MODEL_BYTES = b"supplemental post-processing synthetic model\n"
MODEL_SHA = hashlib.sha256(MODEL_BYTES).hexdigest()
EVIDENCE_GRADE = "controlled_synthetic_fixture"
GEOMETRY = {
    "layers": 1,
    "experts": 4,
    "experts_per_token": 2,
    "hidden_size": 32,
    "expert_size": 32,
}


def _backend() -> dict[str, object]:
    return {
        "llama_cpp_commit": "1" * 40,
        "build_flags": ["SYNTHETIC_SUPPLEMENTAL_FIXTURE=ON"],
        "cpu_backend": "controlled-test-cpu",
        "gpu_backend": "disabled",
        "kernel_or_operation_identifiers": {
            "fixture": "numpy-controlled"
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
    tensors = ("x_gu", "selected_experts", "routing_weights", "x_down")
    return {
        "target_output_dtype": "float32",
        "raw_array_dtypes": {
            name: arrays[name].dtype.str for name in tensors
        },
        "raw_array_byte_strides": {
            name: list(np.ascontiguousarray(arrays[name][0]).strides)
            for name in tensors
        },
        "dimensions": {
            "x_gu": [32],
            "selected_experts": [2],
            "routing_weights": [2],
            "x_down": [2, 32],
        },
        "routing_weight_normalization_scaling_point": (
            "post-top-k normalized synthetic fixture weights"
        ),
        "gate_up_fusion_semantics": "shared pre-projection fixture input",
        "swiglu_materialization_semantics": (
            "fixture down inputs materialized before projection"
        ),
        "down_reduction_semantics": (
            "fixture sums the two captured slots in captured order"
        ),
    }


def _trace_arrays() -> dict[str, np.ndarray]:
    first = np.linspace(0.0, 1.0, 32, dtype=np.float32)
    second = np.linspace(1.0, 2.0, 32, dtype=np.float32)
    x_down = np.stack(
        (
            np.stack((first + 0.1, first + 0.2)),
            np.stack((second + 0.3, second + 0.4)),
        )
    ).astype(np.float32)
    return {
        "sample_id": np.asarray(("sample-a", "sample-b"), dtype="<U16"),
        "sequence_id": np.asarray(("validation-a", "validation-b"), dtype="<U32"),
        "token_position": np.asarray((0, 40), dtype=np.int64),
        "prompt_domain": np.asarray(("fixture", "fixture"), dtype="<U16"),
        "context_length": np.asarray((8, 80), dtype=np.int64),
        "layer": np.zeros(2, dtype=np.int16),
        "x_gu": np.stack((first, second)).astype(np.float32),
        "selected_experts": np.asarray(((1, 2), (3, 1)), dtype=np.int16),
        "routing_weights": np.asarray(
            ((0.7, 0.3), (0.2, 0.8)), dtype=np.float32
        ),
        "x_down": x_down,
    }


def _ranges(indices: tuple[int, ...]) -> list[list[int]]:
    if not indices:
        return []
    output: list[list[int]] = []
    start = indices[0]
    stop = start + 1
    for index in indices[1:]:
        if index == stop:
            stop += 1
        else:
            output.append([start, stop])
            start = index
            stop = index + 1
    output.append([start, stop])
    return output


def _fallback(
    indices: tuple[int, ...], *, stride: int, ranged: bool
) -> dict[str, object]:
    result: dict[str, object] = {
        "row_count": len(indices),
        "row_stride_bytes": stride,
        "requested_aligned_bytes": len(indices) * stride,
    }
    if ranged:
        result.update(
            {
                "row_index_encoding": "half_open_ranges",
                "row_ranges": _ranges(indices),
                "row_indices_sha256": hashlib.sha256(
                    np.asarray(indices, dtype="<i8").tobytes()
                ).hexdigest(),
            }
        )
    else:
        result["row_indices"] = list(indices)
    return result


def _configuration(
    indices: tuple[int, ...],
    *,
    rank: int,
    precision: int,
    stride: int,
    ranged: bool,
) -> dict[str, object]:
    fallback = _fallback(indices, stride=stride, ranged=ranged)
    ideal_indices = indices[:-1] if indices else ()
    ideal = None
    if precision == 64:
        ideal = {
            "bound_grade": "ideal_geometry",
            "definition": (
                "exact float64 coefficients; tail-only radius; fixture"
            ),
            "rows": 4,
            "rows_sealed": 4 - len(ideal_indices),
            "rows_unresolved": len(ideal_indices),
            "complete_vector_sealed": not ideal_indices,
            "interval_misses_against_float64_reference": 0,
            "sealed_value_mismatches": 0,
            "fallback": _fallback(
                ideal_indices, stride=32, ranged=True
            ),
            "total_repair_bytes": 100 + 32 * len(ideal_indices),
        }
    return {
        "bound_grade": "mathematical_sound",
        "metadata_grade": (
            "exact_float64_research_control"
            if precision == 64
            else "deployable_metadata"
        ),
        "basis_method": "activation_pca",
        "selector": "flat_cumulative",
        "rank": rank,
        "coefficient_precision": precision,
        "target_dtype": "float32",
        "rows": 4,
        "rows_sealed": 4 - len(indices),
        "rows_unresolved": len(indices),
        "complete_vector_sealed": not indices,
        "soundness_failures": 0,
        "fallback": fallback,
        "complete_residual": {"requested_aligned_bytes": 128},
        "metadata": {
            "total_encoded_bytes": 200,
            "components": [
                {"name": "header", "payload_bytes": 5},
                {"name": "basis", "payload_bytes": 20},
                {"name": "basis_scales", "payload_bytes": 5},
                {"name": "coefficients", "payload_bytes": 30},
                {
                    "name": "coefficient_row_scales",
                    "payload_bytes": 10,
                },
                {"name": "row_radii", "payload_bytes": 15},
                {"name": "selector", "payload_bytes": 5},
                {"name": "row_mask", "payload_bytes": 5},
                {"name": "row_indices", "payload_bytes": 5},
            ],
        },
        "total_repair_bytes": 200 + int(
            fallback["requested_aligned_bytes"]
        ),
        "ideal_geometry": ideal,
    }


UNRESOLVED = {
    "gate": {
        "validation-a": {0: (0, 1), 4: ()},
        "validation-b": {0: (0,), 4: ()},
    },
    "up": {
        "validation-a": {0: (1, 2), 4: ()},
        "validation-b": {0: (0, 2, 3), 4: ()},
    },
    "down": {
        "validation-a": {0: (0, 2), 4: (2,)},
        "validation-b": {0: (1,), 4: ()},
    },
}


class SupplementalPostprocessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.run_dir = Path(self.temporary.name) / "synthetic-run"
        self.run_dir.mkdir()
        self.checkpoints = self.run_dir / "checkpoints"
        self.checkpoints.mkdir()

        self.model_path = self.run_dir / "synthetic-model.fixture"
        self.model_path.write_bytes(MODEL_BYTES)
        arrays = _trace_arrays()
        writer = TraceWriter(
            self.run_dir / "trace" / "manifest.json",
            capture_mode="compact",
            model_sha256=MODEL_SHA,
            model_path=self.model_path,
            geometry=GEOMETRY,
            backend=_backend(),
            semantics=_semantics(arrays),
            compressed=False,
        )
        self.trace_shard = writer.add_shard("screening.npz", arrays).path
        self.trace_manifest = writer.finalize()

        self.resolved = {
            "run_id": "synthetic-run",
            "expected_model_sha256": MODEL_SHA,
            "evidence_grade": EVIDENCE_GRADE,
            "target_dtype": "float32",
            "compact_manifest": "trace/manifest.json",
            "geometry": GEOMETRY,
            "split_config": {
                "train": [],
                "validation": ["validation-a", "validation-b"],
                "test": [],
            },
            "nested": {"preserve": ["all", "source", "fields"]},
        }
        self.provenance = {
            "evidence_grade": EVIDENCE_GRADE,
            "model": {"sha256": MODEL_SHA},
            "traces": {
                "compact_manifest_sha256": hashlib.sha256(
                    self.trace_manifest.read_bytes()
                ).hexdigest()
            },
        }
        self.summary = {
            "run_id": "synthetic-run",
            "model_sha256": MODEL_SHA,
            "evidence_grade": EVIDENCE_GRADE,
            "complete": True,
            "validation_complete": True,
            "test_finalized_after_validation_selection": True,
        }
        self._write_json(self.run_dir / "resolved_config.json", self.resolved)
        self._write_json(self.run_dir / "provenance.json", self.provenance)
        self._write_json(self.run_dir / "summary.json", self.summary)
        self.memory_assumptions_path = (
            self.run_dir / "memory_residency_assumptions.json"
        )
        self._write_json(
            self.memory_assumptions_path,
            self._memory_assumptions(),
        )

        self.result_paths: list[Path] = []
        completed: dict[str, object] = {}
        for projection in ("gate", "up", "down"):
            payload = self._group_payload(projection)
            relative = (
                f"validation_codec_groups/group-L000-{projection}-E0001.json"
            )
            result_path = self.checkpoints / relative
            encoded = self._write_json(result_path, payload)
            self.result_paths.append(result_path)
            completed[f"000:{projection}:0001"] = {
                "layer": 0,
                "projection": projection,
                "expert": 1,
                "result_path": relative.replace("/", "\\"),
                "sha256": hashlib.sha256(encoded).hexdigest(),
            }
        self.checkpoint_manifest = self.checkpoints / "validation_codec.json"
        self._write_json(
            self.checkpoint_manifest,
            {"run_fingerprint": "synthetic", "completed": completed},
        )

    @staticmethod
    def _memory_assumptions() -> dict[str, object]:
        return {
            "schema": "rankbounds-memory-residency-assumptions-v1",
            "purpose": "controlled supplemental post-processing fixture",
            "byte_unit": "binary bytes",
            "fixed_components": {
                "q8fp2_routed_base_bytes": 100,
                "q8fp2_routed_base_source": "fixture measured base",
                "non_expert_backbone_bytes": 200,
                "non_expert_backbone_source": "fixture measured backbone",
                "kv_cache_bytes": 64,
                "kv_cache_assumption": (
                    "2 tokens * 1 layer * 1 KV head * "
                    "(8 key + 8 value elements) * binary16"
                ),
                "runtime_scratch_bytes": 10,
                "runtime_scratch_assumption": "fixture conservative scratch",
                "safety_allowance_bytes": 5,
                "safety_allowance_assumption": "fixture safety allowance",
                "host_staging_cache_bytes": 20,
                "host_staging_cache_assumption": "fixture host staging",
            },
            "gguf_metadata_evidence": {
                "context_length_max": 16,
                "attention_head_count": 2,
                "attention_head_count_kv": 1,
                "attention_key_length": 8,
                "attention_value_length": 8,
                "kv_cache_dtype": "float16",
                "accounted_context_length": 2,
            },
            "cache_policy": {
                "measured_hot_experts_per_layer": 1,
                "hot_expert_selection": (
                    "top routing-frequency expert per fixture layer"
                ),
                "prefetched_experts_per_current_layer": 2,
                "all_routed_experts_per_layer": 4,
                "layers": 1,
            },
            "scenarios": [
                {
                    "id": "all_metadata_streamed_cold",
                    "resident_layer_shared_basis": False,
                    "resident_expert_metadata": "none",
                    "streamed_expert_metadata": "all selected cold experts",
                },
                {
                    "id": "measured_hot_expert_cache",
                    "resident_layer_shared_basis": False,
                    "resident_expert_metadata": "top one expert",
                    "streamed_expert_metadata": "cold selected experts",
                },
                {
                    "id": "currently_prefetched_experts_only",
                    "resident_layer_shared_basis": False,
                    "resident_expert_metadata": "two selected experts",
                    "streamed_expert_metadata": "none",
                },
                {
                    "id": (
                        "layer_shared_basis_resident_"
                        "expert_coefficients_streamed"
                    ),
                    "resident_layer_shared_basis": True,
                    "resident_expert_metadata": "none",
                    "streamed_expert_metadata": "selected expert metadata",
                },
                {
                    "id": (
                        "layer_shared_basis_and_hot_expert_"
                        "coefficients_resident"
                    ),
                    "resident_layer_shared_basis": True,
                    "resident_expert_metadata": "top one expert",
                    "streamed_expert_metadata": "cold selected experts",
                },
            ],
            "fit_limit_bytes": TWELVE_GIB,
            "fit_policy": (
                "Unknown components make fit indeterminate, never true."
            ),
        }

    def _postprocess(
        self,
        *,
        allow_partial: bool = False,
        memory_assumptions: str | Path | None = None,
        down_aggregate_dir: str | Path | None = None,
    ) -> dict[str, Path]:
        return postprocess_supplemental(
            self.run_dir,
            allow_partial=allow_partial,
            memory_assumptions=(
                self.memory_assumptions_path
                if memory_assumptions is None
                else memory_assumptions
            ),
            down_aggregate_dir=down_aggregate_dir,
        )

    def _group_payload(self, projection: str) -> dict[str, object]:
        occurrences: list[dict[str, object]] = []
        for occurrence_number, sequence_id in enumerate(
            ("validation-a", "validation-b")
        ):
            configurations: list[dict[str, object]] = []
            for rank in (0, 4):
                for precision in (16, 64):
                    stride = (
                        64
                        if (
                            projection == "up"
                            and sequence_id == "validation-b"
                            and rank == 0
                            and precision == 16
                        )
                        else 32
                    )
                    configurations.append(
                        _configuration(
                            UNRESOLVED[projection][sequence_id][rank],
                            rank=rank,
                            precision=precision,
                            stride=stride,
                            ranged=(
                                occurrence_number + rank + precision
                            )
                            % 2
                            == 0,
                        )
                    )
            occurrences.append(
                {
                    "active_slot": 0 if sequence_id == "validation-a" else 1,
                    "context_length": 8 if sequence_id == "validation-a" else 80,
                    "prompt_domain": "fixture",
                    "routing_weight": (
                        0.7 if sequence_id == "validation-a" else 0.8
                    ),
                    "sample_id": (
                        "sample-a"
                        if sequence_id == "validation-a"
                        else "sample-b"
                    ),
                    "sequence_id": sequence_id,
                    "token_position": (
                        0 if sequence_id == "validation-a" else 40
                    ),
                    "rank_results": {"configurations": configurations},
                }
            )
        return {
            "group": {"layer": 0, "projection": projection, "expert": 1},
            "occurrence_count": 2,
            "occurrences": occurrences,
        }

    @staticmethod
    def _write_json(path: Path, value: object) -> bytes:
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded = (
            json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode()
        path.write_bytes(encoded)
        return encoded

    @staticmethod
    def _read_csv(path: Path) -> list[dict[str, str]]:
        with path.open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    def _source_paths(self) -> list[Path]:
        return [
            self.run_dir / "resolved_config.json",
            self.run_dir / "provenance.json",
            self.run_dir / "summary.json",
            self.trace_manifest,
            self.trace_shard,
            self.memory_assumptions_path,
            self.checkpoint_manifest,
            *self.result_paths,
        ]

    def _promote_checkpoint_to_test(self) -> None:
        resolved = json.loads(
            (self.run_dir / "resolved_config.json").read_text(
                encoding="utf-8"
            )
        )
        resolved["split_config"] = {
            "train": [],
            "validation": [],
            "test": ["validation-a", "validation-b"],
        }
        self._write_json(self.run_dir / "resolved_config.json", resolved)
        test_manifest = self.checkpoints / "test_selected_codec.json"
        self.checkpoint_manifest.replace(test_manifest)
        self.checkpoint_manifest = test_manifest

    def _add_remaining_selected_expert_groups(self) -> None:
        checkpoint = json.loads(
            self.checkpoint_manifest.read_text(encoding="utf-8")
        )
        for projection in ("gate", "up", "down"):
            source = self._group_payload(projection)
            for expert, occurrence_number, active_slot, routing_weight in (
                (2, 0, 1, 0.3),
                (3, 1, 0, 0.2),
            ):
                occurrence = json.loads(
                    json.dumps(source["occurrences"][occurrence_number])
                )
                occurrence["active_slot"] = active_slot
                occurrence["routing_weight"] = routing_weight
                payload = {
                    "group": {
                        "layer": 0,
                        "projection": projection,
                        "expert": expert,
                    },
                    "occurrence_count": 1,
                    "occurrences": [occurrence],
                }
                relative = (
                    "validation_codec_groups/"
                    f"group-L000-{projection}-E{expert:04d}.json"
                )
                result_path = self.checkpoints / relative
                encoded = self._write_json(result_path, payload)
                self.result_paths.append(result_path)
                checkpoint["completed"][
                    f"000:{projection}:{expert:04d}"
                ] = {
                    "layer": 0,
                    "projection": projection,
                    "expert": expert,
                    "result_path": relative.replace("/", "\\"),
                    "sha256": hashlib.sha256(encoded).hexdigest(),
                }
        self._write_json(self.checkpoint_manifest, checkpoint)

    @staticmethod
    def _deficit_payload(
        unresolved_count: int,
        *,
        radius: float,
        wrong_centre_index: int | None = None,
        previous_deficit_ulps: np.ndarray | None = None,
        previous_rank: int | None = None,
    ) -> tuple[dict[str, object], np.ndarray]:
        centres = np.ones(4, dtype=np.float64)
        radii = np.zeros(4, dtype=np.float64)
        radii[:unresolved_count] = radius
        if wrong_centre_index is not None:
            centres[wrong_centre_index] = float(
                np.nextafter(
                    np.asarray(1.0, dtype=np.float32),
                    np.asarray(np.inf, dtype=np.float32),
                    dtype=np.float32,
                )
            )
        seal = seal_intervals(centres, radii, "float32")
        self_unresolved = int(np.count_nonzero(~seal.sealed))
        if self_unresolved != unresolved_count:
            raise AssertionError(
                f"fixture expected {unresolved_count} unresolved, "
                f"observed {self_unresolved}"
            )
        payload, deficits = _unresolved_row_geometry(
            centre=centres,
            radius=radii,
            seal=seal,
            reference_rounded=np.ones(4, dtype=np.float32),
            target="float32",
            previous_deficit_ulps=previous_deficit_ulps,
            previous_rank=previous_rank,
        )
        return payload, deficits

    def _write_down_aggregate_fixture(self) -> tuple[Path, Path]:
        output = self.run_dir / "down-aggregate"
        result_path = output / "checkpoint_records" / "record.json"
        checkpoint_key = "12:validation-a:0:0"
        prior_deficits: np.ndarray | None = None
        prior_rank: int | None = None
        configurations: list[dict[str, object]] = []
        for rank, unresolved, radius in (
            (0, 2, 2.0e-7),
            (4, 1, 1.5e-7),
            (8, 0, 0.0),
            (16, 0, 0.0),
            (32, 0, 0.0),
            (64, 0, 0.0),
        ):
            geometry, deficits = self._deficit_payload(
                unresolved,
                radius=radius,
                previous_deficit_ulps=prior_deficits,
                previous_rank=prior_rank,
            )
            configurations.append(
                {
                    "run_id": "synthetic-down-aggregate",
                    "model_sha256": MODEL_SHA,
                    "trace_manifest_sha256": hashlib.sha256(
                        self.trace_manifest.read_bytes()
                    ).hexdigest(),
                    "split": "test",
                    "evidence_grade": EVIDENCE_GRADE,
                    "codec": "codec",
                    "basis_method": "activation_pca",
                    "rank": rank,
                    "coefficient_precision": 16,
                    "target_dtype": "float32",
                    "bound_grade": "mathematical_sound",
                    "metadata_grade": "deployable_metadata",
                    "rows": 4,
                    "aggregate_unresolved_rows": unresolved,
                    "unresolved_row_geometry": geometry,
                    "soundness_failures": 0,
                }
            )
            prior_deficits = deficits
            prior_rank = rank
        record = {
            "record": {
                "sequence_id": "validation-a",
                "token_position": 0,
                "layer": 0,
            },
            "authoritative_ordered_sum_sha256": "a" * 64,
            "configurations": configurations,
        }
        encoded = self._write_json(result_path, record)
        checkpoint = {
            "format": "rankbounds-down-aggregate-checkpoint-v1",
            "fingerprint": "fixture-fingerprint",
            "completed": {
                checkpoint_key: {
                    "record": record["record"],
                    "path": "checkpoint_records/record.json",
                    "sha256": hashlib.sha256(encoded).hexdigest(),
                }
            },
        }
        self._write_json(output / "checkpoint.json", checkpoint)
        scientific_sha = hashlib.sha256(
            (
                json.dumps(
                    {checkpoint_key: record},
                    allow_nan=False,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                )
                + "\n"
            ).encode("utf-8")
        ).hexdigest()
        summary = {
            "format": "rankbounds-down-aggregate-summary-v1",
            "status": "complete",
            "complete": True,
            "run_id": "synthetic-down-aggregate",
            "split": "test",
            "evidence_grade": EVIDENCE_GRADE,
            "synthetic_fixture": True,
            "model_sha256": MODEL_SHA,
            "trace_manifest_sha256": hashlib.sha256(
                self.trace_manifest.read_bytes()
            ).hexdigest(),
            "eligible_records": 1,
            "completed_records": 1,
            "newly_completed_records": 1,
            "skipped_completed_records": 0,
            "soundness_failures": 0,
            "scientific_sha256": scientific_sha,
            "reference_hashes": {checkpoint_key: "a" * 64},
            "resume_command": None,
            "bounded_memory_order": "fixture",
            "bound_evaluator": (
                "prepared_bounds_norm_identity_exact_zero_ideal_control_v4"
            ),
            "seal_deficit_diagnostic": (
                "target_cell_endpoint_deficit_loghist_v1"
            ),
        }
        self._write_json(output / "summary.json", summary)
        return output, result_path

    def test_derives_exact_tables_grades_and_explicit_memory(self) -> None:
        before = {path: path.read_bytes() for path in self._source_paths()}

        emitted = self._postprocess()

        self.assertEqual(
            set(emitted),
            {
                *OUTPUT_TABLES,
                *CUSTOM_OUTPUT_TABLES,
                "evidence_availability_supplemental.csv",
            },
        )
        self.assertEqual(
            before, {path: path.read_bytes() for path in self._source_paths()}
        )

        waterfall = self._read_csv(emitted["first_seal_waterfall.csv"])
        gate = [
            row
            for row in waterfall
            if row["projection"] == "gate"
            and row["coefficient_precision"] == "16"
        ]
        self.assertEqual(
            {row["first_seal_rank"]: int(row["rows"]) for row in gate},
            {"0": 5, "4": 3, "exact_residual_row": 0},
        )
        self.assertEqual(float(gate[-1]["cumulative_fraction"]), 1.0)

        joint = self._read_csv(emitted["gate_up_joint_sealing.csv"])
        rank_zero = next(
            row
            for row in joint
            if row["rank"] == "0" and row["coefficient_precision"] == "16"
        )
        self.assertEqual(int(rank_zero["occurrences"]), 2)
        self.assertEqual(int(rank_zero["union_unresolved_rows"]), 6)
        self.assertEqual(int(rank_zero["gate_up_fallback_rows"]), 8)
        self.assertEqual(int(rank_zero["gate_up_fallback_bytes"]), 352)
        self.assertEqual(rank_zero["first_both_complete_rank"], "4")
        self.assertEqual(rank_zero["limiting_projection"], "up")
        self.assertAlmostEqual(
            float(rank_zero["difficulty_correlation"]), -1.0
        )

        down = self._read_csv(emitted["down_expert_sealing.csv"])
        down_rank_four = next(
            row
            for row in down
            if row["rank"] == "4" and row["coefficient_precision"] == "16"
        )
        self.assertEqual(int(down_rank_four["rows_unresolved"]), 1)
        self.assertAlmostEqual(
            float(down_rank_four["unresolved_fraction"]), 1 / 8
        )
        self.assertAlmostEqual(
            float(down_rank_four["routing_weight_mean"]), 0.75, places=6
        )
        self.assertEqual(int(down_rank_four["fallback_bytes"]), 32)

        routing = self._read_csv(emitted["routing_weight_strata.csv"])
        self.assertTrue(routing)
        self.assertEqual(
            sum(
                int(row["occurrences"])
                for row in routing
                if row["rank"] == "0"
                and row["coefficient_precision"] == "16"
                and row["projection"] == "gate"
            ),
            2,
        )
        activation = self._read_csv(emitted["activation_norm_strata.csv"])
        self.assertTrue(activation)
        context = self._read_csv(emitted["context_strata.csv"])
        self.assertEqual(
            {
                row["context_length_bucket"]
                for row in context
                if row["rank"] == "0"
                and row["coefficient_precision"] == "16"
            },
            {"1-32", "65-128"},
        )

        oracle = self._read_csv(emitted["oracle_actions.csv"])
        expensive = next(
            row
            for row in oracle
            if row["sequence_id"] == "validation-b"
            and row["projection"] == "up"
            and row["rank"] == "0"
            and row["coefficient_precision"] == "16"
        )
        self.assertEqual(
            expensive["chosen_action"], "fetch_exact_residual_rows"
        )
        self.assertEqual(
            expensive["oracle_action"],
            "fetch_complete_residual_projection",
        )
        self.assertEqual(int(expensive["byte_regret"]), 64)
        self.assertEqual(expensive["action_time_seconds"], "")

        memory = self._read_csv(emitted["memory_footprint.csv"])
        self.assertEqual(
            tuple(row["residency_scenario"] for row in memory),
            MEMORY_SCENARIO_IDS,
        )
        self.assertTrue(
            all(row["total_eventual_vram_bytes"] == "" for row in memory)
        )
        self.assertTrue(
            all(row["fits_12gib"] == "indeterminate" for row in memory)
        )
        memory_evidence = self._read_csv(
            emitted["memory_footprint_evidence.csv"]
        )
        self.assertTrue(memory_evidence)
        self.assertTrue(
            all(
                row["assumptions_sha256"]
                == hashlib.sha256(
                    self.memory_assumptions_path.read_bytes()
                ).hexdigest()
                for row in memory_evidence
            )
        )

        grades = self._read_csv(emitted["configuration_grades.csv"])
        self.assertEqual(len(grades), 24)
        self.assertTrue(
            all(row["evidence_grade"] == EVIDENCE_GRADE for row in grades)
        )
        self.assertEqual(
            {row["bound_grade"] for row in grades},
            {"mathematical_sound"},
        )
        self.assertEqual(
            {row["metadata_grade"] for row in grades},
            {"deployable_metadata", "exact_float64_research_control"},
        )

        comparisons = self._read_csv(emitted["ideal_vs_deployable.csv"])
        self.assertEqual(len(comparisons), 12)
        comparison = next(
            row
            for row in comparisons
            if row["sequence_id"] == "validation-b"
            and row["projection"] == "up"
            and row["rank"] == "0"
        )
        self.assertEqual(comparison["ideal_bound_grade"], "ideal_geometry")
        self.assertEqual(
            comparison["deployable_metadata_grade"], "deployable_metadata"
        )
        self.assertEqual(int(comparison["unresolved_row_delta"]), 1)
        self.assertEqual(
            self._read_csv(emitted["seal_deficit_detail.csv"]), []
        )
        self.assertEqual(
            self._read_csv(emitted["seal_deficit_by_rank.csv"]), []
        )
        availability = self._read_csv(
            emitted["evidence_availability_supplemental.csv"]
        )
        deficit = next(
            row
            for row in availability
            if row["artifact"] == "seal_deficit_by_rank.csv"
        )
        self.assertEqual(deficit["status"], "unavailable")
        self.assertIn("test_payloads=0", deficit["reason"])

    def test_disjoint_gate_up_masks_keep_union_and_projection_costs_distinct(
        self,
    ) -> None:
        up_result = self.result_paths[1]
        payload = json.loads(up_result.read_text(encoding="utf-8"))
        configuration = next(
            item
            for item in payload["occurrences"][0]["rank_results"][
                "configurations"
            ]
            if item["rank"] == 0 and item["coefficient_precision"] == 16
        )
        configuration["fallback"] = _fallback(
            (2, 3), stride=32, ranged=True
        )
        encoded = self._write_json(up_result, payload)
        manifest = json.loads(
            self.checkpoint_manifest.read_text(encoding="utf-8")
        )
        manifest["completed"]["000:up:0001"]["sha256"] = hashlib.sha256(
            encoded
        ).hexdigest()
        self._write_json(self.checkpoint_manifest, manifest)

        emitted = self._postprocess()

        joint = self._read_csv(emitted["gate_up_joint_sealing.csv"])
        rank_zero = next(
            row
            for row in joint
            if row["rank"] == "0" and row["coefficient_precision"] == "16"
        )
        # validation-a is disjoint (four union rows); validation-b overlaps
        # on row zero (three union rows). Projection-specific repair still
        # transfers all eight gate/up rows independently.
        self.assertEqual(int(rank_zero["union_unresolved_rows"]), 7)
        self.assertEqual(int(rank_zero["gate_up_fallback_rows"]), 8)
        self.assertEqual(int(rank_zero["gate_up_fallback_bytes"]), 352)

    def test_merges_authenticated_held_out_seal_deficit_histograms(self) -> None:
        self._promote_checkpoint_to_test()
        gate_result = self.result_paths[0]
        payload = json.loads(gate_result.read_text(encoding="utf-8"))
        source_deficits: list[float] = []
        source_payloads: list[dict[str, object]] = []
        for occurrence_number, occurrence in enumerate(
            payload["occurrences"]
        ):
            configurations = occurrence["rank_results"]["configurations"]
            rank_zero = next(
                item
                for item in configurations
                if item["rank"] == 0
                and item["coefficient_precision"] == 16
            )
            rank_four = next(
                item
                for item in configurations
                if item["rank"] == 4
                and item["coefficient_precision"] == 16
            )
            unresolved_zero = 2 if occurrence_number == 0 else 1
            geometry_zero, deficits_zero = self._deficit_payload(
                unresolved_zero,
                radius=2.0e-7 if occurrence_number == 0 else 1.0e-7,
                wrong_centre_index=1 if occurrence_number == 0 else None,
            )
            rank_zero["unresolved_row_geometry"] = geometry_zero
            source_payloads.append(geometry_zero)
            source_deficits.extend(
                float(value) for value in deficits_zero[:unresolved_zero]
            )

            unresolved_four = 1 if occurrence_number == 0 else 0
            if unresolved_four:
                rank_four["rows_unresolved"] = 1
                rank_four["rows_sealed"] = 3
                rank_four["complete_vector_sealed"] = False
                rank_four["fallback"] = _fallback(
                    (1,), stride=32, ranged=True
                )
                rank_four["total_repair_bytes"] = 232
            geometry_four, _ = self._deficit_payload(
                unresolved_four,
                radius=8.0e-8,
                previous_deficit_ulps=deficits_zero,
                previous_rank=0,
            )
            rank_four["unresolved_row_geometry"] = geometry_four

        encoded = self._write_json(gate_result, payload)
        checkpoint = json.loads(
            self.checkpoint_manifest.read_text(encoding="utf-8")
        )
        checkpoint["completed"]["000:gate:0001"][
            "sha256"
        ] = hashlib.sha256(encoded).hexdigest()
        self._write_json(self.checkpoint_manifest, checkpoint)

        emitted = self._postprocess()

        rows = self._read_csv(emitted["seal_deficit_by_rank.csv"])
        rank_zero = next(
            row
            for row in rows
            if row["split"] == "test"
            and row["projection"] == "gate"
            and row["rank"] == "0"
            and row["coefficient_precision"] == "16"
            and row["bound_grade"] == "mathematical_sound"
        )
        self.assertEqual(int(rank_zero["occurrences"]), 2)
        self.assertEqual(int(rank_zero["unresolved_rows"]), 3)
        self.assertEqual(int(rank_zero["centre_correct_cell_count"]), 2)
        self.assertEqual(int(rank_zero["centre_wrong_cell_count"]), 1)
        self.assertAlmostEqual(
            float(rank_zero["centre_wrong_fraction"]), 1 / 3
        )
        expected_mean = sum(
            float(item["endpoint_deficit_local_ulps"]["mean"])
            * int(item["endpoint_deficit_local_ulps"]["finite_count"])
            for item in source_payloads
        ) / 3
        self.assertAlmostEqual(
            float(rank_zero["endpoint_deficit_local_ulps_mean"]),
            expected_mean,
        )
        ordered = sorted(source_deficits)
        p90_order_statistic = ordered[math.ceil(0.90 * len(ordered)) - 1]
        self.assertLessEqual(
            float(
                rank_zero[
                    "endpoint_deficit_local_ulps_p90_lower_bound"
                ]
            ),
            p90_order_statistic,
        )
        self.assertGreaterEqual(
            float(rank_zero["endpoint_deficit_local_ulps_p90"]),
            p90_order_statistic,
        )
        exact_within_one = sum(
            int(item["within_local_ulp_threshold_counts"]["1"])
            for item in source_payloads
        )
        self.assertEqual(
            int(rank_zero["within_1_ulp_count"]), exact_within_one
        )
        self.assertAlmostEqual(
            float(rank_zero["fraction_within_1_ulp"]),
            exact_within_one / 3,
        )
        self.assertEqual(
            rank_zero["quantile_kind"],
            "conservative_fixed_log2_histogram_upper_bound",
        )

        rank_four = next(
            row
            for row in rows
            if row["split"] == "test"
            and row["projection"] == "gate"
            and row["rank"] == "4"
            and row["coefficient_precision"] == "16"
            and row["bound_grade"] == "mathematical_sound"
        )
        self.assertEqual(rank_four["previous_rank"], "0")
        self.assertEqual(int(rank_four["comparable_unresolved_rows"]), 1)
        self.assertEqual(
            int(rank_four["improved_count"])
            + int(rank_four["unchanged_count"])
            + int(rank_four["worsened_count"]),
            1,
        )
        self.assertEqual(
            self._read_csv(emitted["seal_deficit_detail.csv"]), []
        )
        availability = self._read_csv(
            emitted["evidence_availability_supplemental.csv"]
        )
        detail = next(
            row
            for row in availability
            if row["artifact"] == "seal_deficit_detail.csv"
        )
        self.assertEqual(detail["status"], "unavailable")
        self.assertIn("not raw unresolved-row", detail["reason"])

    def test_pools_raw_deficit_histograms_across_layers_and_gate_up(self) -> None:
        context = _context(self.run_dir, allow_partial=False)
        records: list[dict[str, object]] = []
        rank_zero_payloads: list[dict[str, object]] = []
        exact_rank_zero_deficits: list[float] = []
        for layer, projection, unresolved, radius, wrong_index in (
            (0, "gate", 2, 2.0e-7, 1),
            (1, "gate", 1, 1.0e-7, None),
            (0, "up", 1, 1.5e-7, None),
            (1, "up", 2, 2.5e-7, None),
        ):
            geometry_zero, deficits_zero = self._deficit_payload(
                unresolved,
                radius=radius,
                wrong_centre_index=wrong_index,
            )
            rank_zero_payloads.append(geometry_zero)
            exact_rank_zero_deficits.extend(
                float(value) for value in deficits_zero[:unresolved]
            )
            geometry_four, _ = self._deficit_payload(
                1,
                radius=8.0e-8,
                previous_deficit_ulps=deficits_zero,
                previous_rank=0,
            )
            for rank, rows_unresolved, geometry in (
                (0, unresolved, geometry_zero),
                (4, 1, geometry_four),
            ):
                records.append(
                    {
                        "split": "test",
                        "codec": "codec",
                        "basis_method": "activation_pca",
                        "rank": rank,
                        "coefficient_precision": 16,
                        "target_dtype": "float32",
                        "bound_grade": "mathematical_sound",
                        "metadata_grade": "deployable_metadata",
                        "layer": layer,
                        "projection": projection,
                        "rows": 4,
                        "rows_unresolved": rows_unresolved,
                        "unresolved_row_geometry": geometry,
                    }
                )

        rows, info = _seal_deficit_overall_rows(
            context,
            (),
            extra_candidates=records,
        )

        self.assertEqual(int(info["omitted_groups"]), 0)
        self.assertEqual(len(rows), 6)
        self.assertTrue(
            all(set(row) == set(SEAL_DEFICIT_OVERALL_COLUMNS) for row in rows)
        )
        pooled_zero = next(
            row
            for row in rows
            if row["projection"] == "gate_up_pooled_rows"
            and row["rank"] == 0
        )
        self.assertEqual(
            pooled_zero["projection_rollup"],
            "concatenated_projection_row_populations",
        )
        self.assertEqual(pooled_zero["source_projections"], "gate+up")
        self.assertEqual(int(pooled_zero["layers"]), 2)
        self.assertEqual(int(pooled_zero["occurrences"]), 4)
        self.assertEqual(int(pooled_zero["unresolved_rows"]), 6)
        self.assertEqual(int(pooled_zero["centre_wrong_cell_count"]), 1)
        self.assertAlmostEqual(
            float(pooled_zero["centre_wrong_fraction"]), 1 / 6
        )
        ordered = sorted(exact_rank_zero_deficits)
        exact_p90 = ordered[math.ceil(0.90 * len(ordered)) - 1]
        self.assertLessEqual(
            float(
                pooled_zero[
                    "endpoint_deficit_local_ulps_p90_lower_bound"
                ]
            ),
            exact_p90,
        )
        self.assertGreaterEqual(
            float(pooled_zero["endpoint_deficit_local_ulps_p90"]),
            exact_p90,
        )
        within_one = sum(
            int(payload["within_local_ulp_threshold_counts"]["1"])
            for payload in rank_zero_payloads
        )
        self.assertEqual(
            int(pooled_zero["within_1_ulp_count"]), within_one
        )
        self.assertAlmostEqual(
            float(pooled_zero["fraction_within_1_ulp"]),
            within_one / 6,
        )
        pooled_four = next(
            row
            for row in rows
            if row["projection"] == "gate_up_pooled_rows"
            and row["rank"] == 4
        )
        self.assertEqual(pooled_four["previous_rank"], 0)
        self.assertEqual(
            int(pooled_four["comparable_unresolved_rows"]), 4
        )
        self.assertEqual(
            int(pooled_four["improved_count"])
            + int(pooled_four["unchanged_count"])
            + int(pooled_four["worsened_count"]),
            4,
        )

    def test_appends_authenticated_down_aggregate_deficit_rows(self) -> None:
        self._promote_checkpoint_to_test()
        down_directory, result_path = self._write_down_aggregate_fixture()
        sources = [
            down_directory / "summary.json",
            down_directory / "checkpoint.json",
            result_path,
        ]
        before = {path: path.read_bytes() for path in sources}

        emitted = self._postprocess(down_aggregate_dir=down_directory)

        self.assertEqual(before, {path: path.read_bytes() for path in sources})
        deficit = self._read_csv(emitted["seal_deficit_by_rank.csv"])
        aggregate = [
            row for row in deficit if row["projection"] == "down_aggregate"
        ]
        self.assertEqual(len(aggregate), 6)
        self.assertEqual(
            {int(row["rank"]) for row in aggregate},
            {0, 4, 8, 16, 32, 64},
        )
        self.assertTrue(
            all(
                row["bound_grade"] == "mathematical_sound"
                for row in aggregate
            )
        )
        self.assertTrue(
            all(
                row["metadata_grade"] == "deployable_metadata"
                for row in aggregate
            )
        )
        availability = self._read_csv(
            emitted["evidence_availability_supplemental.csv"]
        )
        routed = next(
            row
            for row in availability
            if row["artifact"] == "down_aggregate_sealing.csv"
        )
        self.assertEqual(
            routed["status"], "available_external_authenticated"
        )
        self.assertIn("payloads=6", routed["reason"])

        result_path.write_bytes(result_path.read_bytes() + b"tamper")
        with self.assertRaisesRegex(
            SupplementalPostprocessError,
            "down-aggregate result SHA-256 mismatch",
        ):
            self._postprocess(down_aggregate_dir=down_directory)

    def test_emits_exact_grouped_held_out_traffic_distributions(self) -> None:
        self._add_remaining_selected_expert_groups()
        self._promote_checkpoint_to_test()

        emitted = self._postprocess()

        detail = self._read_csv(
            emitted["traffic_distribution_detail.csv"]
        )
        selected = [
            row
            for row in detail
            if row["rank"] == "0"
            and row["coefficient_precision"] == "16"
        ]
        self.assertEqual(
            {
                level: sum(
                    row["aggregation_level"] == level for row in selected
                )
                for level in (
                    "projection_occurrence",
                    "selected_expert_occurrence",
                    "layer",
                    "token",
                )
            },
            {
                "projection_occurrence": 12,
                "selected_expert_occurrence": 4,
                "layer": 2,
                "token": 2,
            },
        )
        self.assertTrue(
            all(
                int(row["metadata_bytes"])
                + int(row["fallback_only_bytes"])
                == int(row["metadata_plus_fallback_bytes"])
                for row in selected
            )
        )

        summary = self._read_csv(
            emitted["traffic_distribution_summary.csv"]
        )
        token_summary = next(
            row
            for row in summary
            if row["rank"] == "0"
            and row["coefficient_precision"] == "16"
            and row["aggregation_level"] == "token"
        )
        token_detail = [
            int(row["fallback_only_bytes"])
            for row in selected
            if row["aggregation_level"] == "token"
        ]
        self.assertEqual(int(token_summary["groups"]), 2)
        self.assertAlmostEqual(
            float(token_summary["fallback_only_bytes_p50"]),
            float(np.percentile(token_detail, 50)),
        )
        self.assertAlmostEqual(
            float(token_summary["fallback_only_bytes_p99"]),
            float(np.percentile(token_detail, 99)),
        )
        per_token = self._read_csv(
            emitted["fallback_bytes_per_token.csv"]
        )
        selected_tokens = [
            row
            for row in per_token
            if row["rank"] == "0"
            and row["coefficient_precision"] == "16"
        ]
        self.assertEqual(len(selected_tokens), 2)
        self.assertTrue(
            all(int(row["projection_occurrences"]) == 6 for row in selected_tokens)
        )

    def test_rejects_internally_inconsistent_deficit_histogram(self) -> None:
        geometry, _ = self._deficit_payload(2, radius=2.0e-7)
        geometry["endpoint_deficit_local_ulps_histogram"]["counts"][0] += 1
        gate_result = self.result_paths[0]
        payload = json.loads(gate_result.read_text(encoding="utf-8"))
        configuration = next(
            item
            for item in payload["occurrences"][0]["rank_results"][
                "configurations"
            ]
            if item["rank"] == 0 and item["coefficient_precision"] == 16
        )
        configuration["unresolved_row_geometry"] = geometry
        encoded = self._write_json(gate_result, payload)
        checkpoint = json.loads(
            self.checkpoint_manifest.read_text(encoding="utf-8")
        )
        checkpoint["completed"]["000:gate:0001"][
            "sha256"
        ] = hashlib.sha256(encoded).hexdigest()
        self._write_json(self.checkpoint_manifest, checkpoint)

        with self.assertRaisesRegex(
            SupplementalPostprocessError,
            "component counts do not equal",
        ):
            self._postprocess()

    def test_allows_only_small_mean_extrema_roundoff(self) -> None:
        extrema = 1.0188679245283019
        rounded_mean = extrema
        for _ in range(3):
            rounded_mean = math.nextafter(rounded_mean, math.inf)
        statistics = {
            "count": 128,
            "finite_count": 128,
            "mean": rounded_mean,
            "p10": extrema,
            "p50": extrema,
            "p90": extrema,
            "p95": extrema,
            "p99": extrema,
            "maximum": extrema,
            "minimum": extrema,
        }

        validated = _validate_deficit_stats(
            statistics,
            name="legitimate_float_summary",
            expected_count=128,
        )

        self.assertEqual(validated["mean"], rounded_mean)
        material_mean = extrema
        for _ in range(5):
            material_mean = math.nextafter(material_mean, math.inf)
        statistics["mean"] = material_mean
        with self.assertRaisesRegex(
            SupplementalPostprocessError,
            "mean lies outside its extrema",
        ):
            _validate_deficit_stats(
                statistics,
                name="materially_inconsistent_summary",
                expected_count=128,
            )

    def test_closes_all_scratch_spools_on_downstream_exception(self) -> None:
        captured: list[_ScratchResources] = []

        def resources_factory() -> _ScratchResources:
            resources = _ScratchResources()
            captured.append(resources)
            return resources

        with (
            mock.patch(
                "rankbounds_nvme.postprocess_supplemental."
                "_ScratchResources",
                side_effect=resources_factory,
            ),
            mock.patch(
                "rankbounds_nvme.postprocess_supplemental."
                "_seal_deficit_rows",
                side_effect=RuntimeError("controlled downstream failure"),
            ),
            self.assertRaisesRegex(
                RuntimeError, "controlled downstream failure"
            ),
        ):
            self._postprocess()

        self.assertEqual(len(captured), 1)
        resources = captured[0]
        self.assertTrue(resources.closed)
        self.assertGreaterEqual(len(resources.stores), 4)
        self.assertFalse(resources.path.exists())
        for store in resources.stores:
            with self.assertRaises(sqlite3.ProgrammingError):
                store.connection.execute("SELECT 1")

    def test_rejects_inner_row_digest_even_with_updated_outer_hash(self) -> None:
        result_path = self.result_paths[0]
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        ranged = next(
            configuration
            for occurrence in payload["occurrences"]
            for configuration in occurrence["rank_results"]["configurations"]
            if configuration["fallback"].get("row_index_encoding")
        )
        ranged["fallback"]["row_indices_sha256"] = "f" * 64
        encoded = self._write_json(result_path, payload)
        manifest = json.loads(
            self.checkpoint_manifest.read_text(encoding="utf-8")
        )
        manifest["completed"]["000:gate:0001"]["sha256"] = hashlib.sha256(
            encoded
        ).hexdigest()
        self._write_json(self.checkpoint_manifest, manifest)

        with self.assertRaisesRegex(
            SupplementalPostprocessError, "row_indices_sha256"
        ):
            self._postprocess()

    def test_accounts_external_five_scenario_memory_contract(self) -> None:
        self._promote_checkpoint_to_test()
        self._add_remaining_selected_expert_groups()
        summary_path = self.run_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["selection"] = {
            "chosen": {
                "codec": "codec",
                "basis_method": "activation_pca",
                "rank": 4,
                "coefficient_precision": 16,
            }
        }
        self._write_json(summary_path, summary)
        before = {path: path.read_bytes() for path in self._source_paths()}

        emitted = self._postprocess()

        self.assertEqual(
            before,
            {path: path.read_bytes() for path in self._source_paths()},
        )
        memory = self._read_csv(emitted["memory_footprint.csv"])
        self.assertEqual(
            tuple(row["residency_scenario"] for row in memory),
            MEMORY_SCENARIO_IDS,
        )
        by_scenario = {
            row["residency_scenario"]: row for row in memory
        }
        expected = {
            "all_metadata_streamed_cold": (20, 240, 90, 30, 720, 1120, 1479),
            "measured_hot_expert_cache": (20, 240, 90, 30, 720, 580, 1479),
            "currently_prefetched_experts_only": (
                20,
                240,
                90,
                30,
                720,
                20,
                1479,
            ),
            (
                "layer_shared_basis_resident_"
                "expert_coefficients_streamed"
            ): (60, 240, 90, 30, 720, 1100, 1519),
            (
                "layer_shared_basis_and_hot_expert_"
                "coefficients_resident"
            ): (60, 240, 90, 30, 720, 560, 1519),
        }
        for scenario, values in expected.items():
            row = by_scenario[scenario]
            self.assertEqual(
                (
                    int(row["basis_bytes"]),
                    int(row["coefficient_bytes"]),
                    int(row["radius_bytes"]),
                    int(row["selector_bytes"]),
                    int(row["mask_index_bytes"]),
                    int(row["total_ram_bytes"]),
                    int(row["total_eventual_vram_bytes"]),
                ),
                values,
            )
            self.assertEqual(int(row["q8fp2_base_bytes"]), 100)
            self.assertEqual(int(row["non_expert_backbone_bytes"]), 200)
            self.assertEqual(int(row["kv_cache_bytes"]), 64)
            self.assertEqual(int(row["scratch_bytes"]), 15)
            self.assertEqual(row["fits_12gib"], "True")

        evidence = self._read_csv(
            emitted["memory_footprint_evidence.csv"]
        )
        self.assertEqual(len(evidence), 13 * len(MEMORY_SCENARIO_IDS))
        assumptions_sha = hashlib.sha256(
            self.memory_assumptions_path.read_bytes()
        ).hexdigest()
        self.assertEqual(
            {row["assumptions_sha256"] for row in evidence},
            {assumptions_sha},
        )
        self.assertEqual(
            {
                row["evidence_kind"]
                for row in evidence
                if row["component"] == "q8fp2_base_bytes"
            },
            {"user_supplied_measured"},
        )
        self.assertTrue(
            all(
                row["residency"] == "vram"
                for row in evidence
                if row["component"]
                in {"q8fp2_base_bytes", "non_expert_backbone_bytes"}
            )
        )
        availability = self._read_csv(
            emitted["evidence_availability_supplemental.csv"]
        )
        memory_availability = next(
            row
            for row in availability
            if row["artifact"] == "memory_footprint.csv"
        )
        self.assertEqual(
            memory_availability["status"],
            "available_with_external_assumptions",
        )
        self.assertIn(
            "selected_metadata_complete=True",
            memory_availability["reason"],
        )

    def test_rejects_absent_explicit_memory_assumptions(self) -> None:
        with self.assertRaisesRegex(
            SupplementalPostprocessError,
            "memory assumptions file is absent",
        ):
            self._postprocess(
                memory_assumptions=self.run_dir / "absent-memory.json"
            )

    def test_normalisation_spills_large_row_sets_between_groups(self) -> None:
        context = _context(self.run_dir, allow_partial=False)
        completed: list[_Completed] = []
        rows = 8192
        configurations_per_group = 32
        groups = 12
        for group_number in range(groups):
            configurations = []
            for config_number in range(configurations_per_group):
                fallback = {
                    "row_count": rows,
                    "row_stride_bytes": 1,
                    "requested_aligned_bytes": rows,
                    "row_index_encoding": "half_open_ranges",
                    "row_ranges": [[0, rows]],
                }
                configurations.append(
                    {
                        "bound_grade": "mathematical_sound",
                        "metadata_grade": "deployable_metadata",
                        "basis_method": f"stress-{config_number:03d}",
                        "rank": 0,
                        "coefficient_precision": 16,
                        "target_dtype": "float32",
                        "rows": rows,
                        "rows_sealed": 0,
                        "rows_unresolved": rows,
                        "complete_vector_sealed": False,
                        "soundness_failures": 0,
                        "fallback": fallback,
                        "complete_residual": {
                            "requested_aligned_bytes": rows
                        },
                        "total_repair_bytes": rows,
                        "ideal_geometry": None,
                    }
                )
            payload = {
                "group": {
                    "layer": 0,
                    "projection": "gate",
                    "expert": 1,
                },
                "occurrence_count": 1,
                "occurrences": [
                    {
                        "active_slot": 0,
                        "context_length": 8,
                        "prompt_domain": "fixture",
                        "routing_weight": 0.7,
                        "sample_id": "sample-a",
                        "sequence_id": "validation-a",
                        "token_position": 0,
                        "rank_results": {
                            "configurations": configurations
                        },
                    }
                ],
            }
            result_path = (
                self.run_dir
                / "stress-groups"
                / f"group-{group_number:03d}.json"
            )
            self._write_json(result_path, payload)
            completed.append(
                _Completed(
                    split="validation",
                    codec=f"stress-codec-{group_number:03d}",
                    manifest_path=self.checkpoint_manifest,
                    checkpoint_key=f"stress-{group_number:03d}",
                    result_path=result_path,
                    result_relative_path=result_path.relative_to(
                        self.run_dir
                    ).as_posix(),
                    entry={
                        "layer": 0,
                        "projection": "gate",
                        "expert": 1,
                    },
                )
            )

        store = _ObservationStore(
            self.run_dir / "stress-observations.sqlite3"
        )
        tracemalloc.start()
        try:
            normalized = _normalise_observations(
                context,
                completed,
                store=store,
            )
            _, peak = tracemalloc.get_traced_memory()
            self.assertIs(normalized, store)
            self.assertEqual(
                len(normalized), groups * configurations_per_group
            )
            self.assertLess(peak, 128 * 1024**2)
        finally:
            tracemalloc.stop()
            store.close()

    def test_working_set_guard_fails_before_22_gib(self) -> None:
        with mock.patch(
            "rankbounds_nvme.postprocess_supplemental._working_set_bytes",
            return_value=HARD_WORKING_SET_LIMIT_BYTES,
        ):
            with self.assertRaisesRegex(
                SupplementalPostprocessError,
                "working set reached",
            ):
                _guard_working_set("controlled guard test")

    def test_requires_complete_summary_unless_diagnostic_override(self) -> None:
        summary_path = self.run_dir / "summary.json"
        incomplete = {
            **self.summary,
            "complete": False,
            "test_finalized_after_validation_selection": False,
        }
        encoded = self._write_json(summary_path, incomplete)

        with self.assertRaisesRegex(
            SupplementalPostprocessError,
            "authoritative post-processing requires summary.json",
        ):
            self._postprocess()
        self.assertFalse((self.run_dir / "tables").exists())
        self.assertEqual(summary_path.read_bytes(), encoded)

        emitted = self._postprocess(allow_partial=True)

        self.assertEqual(summary_path.read_bytes(), encoded)
        for filename in (*OUTPUT_TABLES, *CUSTOM_OUTPUT_TABLES):
            for row in self._read_csv(emitted[filename]):
                self.assertEqual(
                    row["evidence_grade"],
                    "diagnostic_partial_non_efficacy",
                )
        availability = self._read_csv(
            emitted["evidence_availability_supplemental.csv"]
        )
        self.assertTrue(availability)
        self.assertTrue(
            all(
                row["status"] == "diagnostic_partial_non_efficacy"
                for row in availability
            )
        )
        self.assertTrue(
            all("allow_partial" in row["reason"] for row in availability)
        )

    def test_rejects_authenticated_manifest_with_corrupt_shard(self) -> None:
        self.trace_shard.write_bytes(self.trace_shard.read_bytes() + b"tamper")

        with self.assertRaisesRegex(
            SupplementalPostprocessError, "trace validation failed"
        ):
            self._postprocess()


if __name__ == "__main__":
    unittest.main()
