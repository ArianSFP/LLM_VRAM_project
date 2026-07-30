from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from rankbounds_nvme.out_of_core import GroupKey, ResourceSnapshot
from rankbounds_nvme.pilot import (
    GENUINE_EVIDENCE_GRADE,
    GENUINE_SOURCE,
    SYNTHETIC_EVIDENCE_GRADE,
    SYNTHETIC_SOURCE,
    PilotConfig,
    PilotPreflightError,
    ResidualGramArtifact,
    _unresolved_row_geometry,
    preflight_sealing_pilot,
    run_sealing_pilot,
)
from rankbounds_nvme.rounding import local_ulp, seal_intervals
from rankbounds_nvme.streaming_basis import StreamingGram
from rankbounds_nvme.trace_v2 import TraceWriter


# This is the verbatim upstream suite nested one directory deeper than the
# primary copy; keep its synthetic run fixture under this experiment's runs/
# root so the production preflight isolation check remains exercised.
WORK_ROOT = Path(__file__).resolve().parents[2]
MODEL_BYTES = b"controlled synthetic model fixture; not a GGUF\n"
MODEL_SHA = hashlib.sha256(MODEL_BYTES).hexdigest()
GEOMETRY = {
    "layers": 2,
    "experts": 3,
    "experts_per_token": 2,
    "hidden_size": 32,
    "expert_size": 32,
}


def _backend(*, calibration: bool) -> dict[str, object]:
    names = {
        "x_gu": "synthetic.x_gu",
        "selected_experts": "synthetic.selected_experts",
        "routing_weights": "synthetic.routing_weights",
        "x_down": "synthetic.x_down",
    }
    if calibration:
        names.update(
            {
                "gate_reference": "synthetic.gate_reference",
                "up_reference": "synthetic.up_reference",
                "swiglu_reference": "synthetic.swiglu_reference",
                "down_reference": "synthetic.down_reference",
                "aggregate_reference": "synthetic.aggregate_reference",
            }
        )
    return {
        "llama_cpp_commit": "1" * 40,
        "build_flags": ["SYNTHETIC_FIXTURE=ON"],
        "cpu_backend": "controlled-test-cpu",
        "gpu_backend": "disabled",
        "kernel_or_operation_identifiers": {"fixture": "numpy-control"},
        "graph_tensor_names": names,
        "callback_enabled_disabled_comparison": {
            "status": "pass",
            "committed_tokens_exact": True,
            "final_checksum_exact": True,
            "dropped_records": 0,
            "queue_stalls": 0,
        },
        "used_for_timing": False,
    }


def _semantics(
    arrays: dict[str, np.ndarray],
    *,
    calibration: bool,
) -> dict[str, object]:
    names = [
        "x_gu",
        "selected_experts",
        "routing_weights",
        "x_down",
    ]
    dimensions: dict[str, list[int]] = {
        "x_gu": [32],
        "selected_experts": [2],
        "routing_weights": [2],
        "x_down": [2, 32],
    }
    if calibration:
        names.extend(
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
                "gate_reference": [2, 32],
                "up_reference": [2, 32],
                "swiglu_reference": [2, 32],
                "down_reference": [2, 32],
                "aggregate_reference": [32],
            }
        )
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
            "post-top-k normalized fixture weights"
        ),
        "gate_up_fusion_semantics": (
            "fixture x_gu is the shared pre-projection input"
        ),
        "swiglu_materialization_semantics": (
            "fixture x_down is materialized before down projection"
        ),
        "down_reduction_semantics": (
            "fixture selected-expert order is preserved"
        ),
    }


def _compact_arrays(
    sequence_id: str,
    domain: str,
    *,
    base: float,
) -> dict[str, np.ndarray]:
    layers = GEOMETRY["layers"]
    coordinates = np.arange(32, dtype=np.float32) / np.float32(64)
    x_gu = np.stack(
        [coordinates + np.float32(base + layer / 8) for layer in range(layers)]
    )
    x_down = np.stack(
        [
            np.stack(
                (
                    coordinates + np.float32(base + layer / 16),
                    coordinates[::-1] + np.float32(base + layer / 32),
                )
            )
            for layer in range(layers)
        ]
    ).astype(np.float32)
    return {
        "sample_id": np.array([f"sample-{sequence_id}"] * layers, dtype="<U32"),
        "sequence_id": np.array([sequence_id] * layers, dtype="<U32"),
        "token_position": np.array([0] * layers, dtype=np.int64),
        "prompt_domain": np.array([domain] * layers, dtype="<U32"),
        "context_length": np.array([4] * layers, dtype=np.int64),
        "layer": np.arange(layers, dtype=np.int16),
        "x_gu": x_gu,
        "selected_experts": np.array([[0, 1], [1, 2]], dtype=np.int16),
        "routing_weights": np.array(
            [[0.625, 0.375], [0.75, 0.25]], dtype=np.float32
        ),
        "x_down": x_down,
    }


def _calibration_arrays() -> dict[str, np.ndarray]:
    arrays = _compact_arrays("train-sequence", "prose", base=0.25)
    records = GEOMETRY["layers"]
    arrays.update(
        {
            "gate_reference": np.zeros((records, 2, 32), np.float32),
            "up_reference": np.zeros((records, 2, 32), np.float32),
            "swiglu_reference": np.zeros((records, 2, 32), np.float32),
            "down_reference": np.zeros((records, 2, 32), np.float32),
            "aggregate_reference": np.zeros((records, 32), np.float32),
            "final_output_checksum": np.array(
                [
                    hashlib.sha256(f"calibration-{row}".encode()).hexdigest()
                    for row in range(records)
                ],
                dtype="<U64",
            ),
        }
    )
    return arrays


def _synthetic_matrices(
    key: GroupKey,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    row, column = np.indices((32, 32))
    offset = (
        key.layer * 5
        + key.expert * 3
        + {"gate": 1, "up": 2, "down": 4}[key.projection]
    )
    authoritative = (
        ((row * 3 + column * 5 + offset) % 17) - 8
    ).astype(np.float64) / 128.0
    base = np.zeros_like(authoritative)
    residual = authoritative.copy()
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
            source_codes = np.zeros((32, 1, 32), dtype=np.int8)
            scale_bits = np.zeros((32, 1), dtype=np.uint16)
            source_codes.flags.writeable = False
            scale_bits.flags.writeable = False
            yield SimpleNamespace(
                key=key,
                codec=codec,
                metadata={"file_offset": 0},
                source_codes=source_codes,
                source_scale_bits=scale_bits,
                authoritative=authoritative,
                base=base,
                residual=residual,
                output_size=32,
                input_size=32,
            )

        return load


def _residual_provider(
    layer: int,
    projection: str,
    codec: str,
    width: int,
) -> ResidualGramArtifact:
    del codec
    gram = StreamingGram.create(width)
    for expert in range(GEOMETRY["experts"]):
        _, _, residual = _synthetic_matrices(
            GroupKey(layer, projection, expert)
        )
        gram.update(residual)
    return ResidualGramArtifact(
        gram=gram,
        approximation="exact synthetic fixture residual Gram",
        source_hashes=(gram.state_sha256(),),
    )


class _DeterministicSampler:
    def __init__(self) -> None:
        self.counter = 0

    def sample(self) -> ResourceSnapshot:
        self.counter += 1
        return ResourceSnapshot(
            captured_unix_ns=self.counter * 1_000_000,
            process_id=123,
            working_set_bytes=2_000_000,
            peak_working_set_bytes=3_000_000,
            committed_virtual_bytes=4_000_000,
            peak_committed_virtual_bytes=5_000_000,
            system_available_bytes=24 * 1024**3,
            system_total_bytes=32 * 1024**3,
            page_fault_count=self.counter * 2,
            process_io_read_bytes=self.counter * 4096,
            process_io_write_bytes=self.counter * 512,
            process_cpu_seconds=self.counter / 1000,
        )


class PilotWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        (WORK_ROOT / "tmp").mkdir(exist_ok=True)
        (WORK_ROOT / "runs").mkdir(exist_ok=True)
        self.fixture_temporary = tempfile.TemporaryDirectory(
            prefix="pilot-fixture-", dir=WORK_ROOT / "tmp"
        )
        self.run_temporary = tempfile.TemporaryDirectory(
            prefix="pilot-run-", dir=WORK_ROOT / "runs"
        )
        self.clean_run_temporary = tempfile.TemporaryDirectory(
            prefix="pilot-clean-", dir=WORK_ROOT / "runs"
        )
        self.fixture_root = Path(self.fixture_temporary.name)
        self.run_dir = Path(self.run_temporary.name)
        self.clean_run_dir = Path(self.clean_run_temporary.name)
        self.model_path = self.fixture_root / "synthetic-model.fixture"
        self.model_path.write_bytes(MODEL_BYTES)
        self.corpus_path = self.fixture_root / "corpus.jsonl"
        self.corpus_path.write_text(
            "\n".join(
                (
                    '{"sequence_id":"train-sequence","prompt_domain":"prose",'
                    '"prompt_text":"Train prompt","continuation_text":"Train",'
                    '"split":"train"}',
                    '{"sequence_id":"validation-sequence",'
                    '"prompt_domain":"code","prompt_text":"Validation prompt",'
                    '"continuation_text":"Validate","split":"validation"}',
                    '{"sequence_id":"test-sequence","prompt_domain":"math",'
                    '"prompt_text":"Test prompt","continuation_text":"Test",'
                    '"split":"test"}',
                )
            )
            + "\n",
            encoding="utf-8",
        )
        self.compact_manifest = self._write_compact()
        self.calibration_manifest = self._write_calibration()

    def tearDown(self) -> None:
        self.clean_run_temporary.cleanup()
        self.run_temporary.cleanup()
        self.fixture_temporary.cleanup()

    def _write_compact(self) -> Path:
        directory = self.fixture_root / "compact"
        writer = TraceWriter(
            directory / "manifest.json",
            capture_mode="compact",
            model_sha256=MODEL_SHA,
            model_path=self.model_path,
            geometry=GEOMETRY,
            backend=_backend(calibration=False),
            semantics=_semantics(
                _compact_arrays("train-sequence", "prose", base=0.25),
                calibration=False,
            ),
            compressed=False,
        )
        writer.add_shard(
            "train-sequence.npz",
            _compact_arrays("train-sequence", "prose", base=0.25),
        )
        writer.add_shard(
            "validation-sequence.npz",
            _compact_arrays(
                "validation-sequence", "code", base=0.75
            ),
        )
        writer.add_shard(
            "test-sequence.npz",
            _compact_arrays("test-sequence", "math", base=1.25),
        )
        return writer.finalize()

    def _write_calibration(self) -> Path:
        directory = self.fixture_root / "calibration"
        arrays = _calibration_arrays()
        writer = TraceWriter(
            directory / "manifest.json",
            capture_mode="calibration_full",
            model_sha256=MODEL_SHA,
            model_path=self.model_path,
            geometry=GEOMETRY,
            backend=_backend(calibration=True),
            semantics=_semantics(arrays, calibration=True),
            compressed=False,
        )
        writer.add_shard("train-calibration.npz", arrays)
        return writer.finalize()

    def _config(self, run_dir: Path) -> PilotConfig:
        return PilotConfig(
            run_dir=run_dir,
            model_path=self.model_path,
            compact_manifest=self.compact_manifest,
            calibration_manifest=self.calibration_manifest,
            corpus_path=self.corpus_path,
            split_config={
                "train": ["train-sequence"],
                "validation": ["validation-sequence"],
                "test": ["test-sequence"],
            },
            ranks=(0, 1, 2),
            coefficient_precisions=(64, 16),
            basis_methods=(
                "activation_pca",
                "residual_svd",
                "random_control",
            ),
            codecs=("high2_centered",),
            target_dtype="float32",
            seed=17,
            source_kind=SYNTHETIC_SOURCE,
            synthetic_model_sha256=MODEL_SHA,
            synthetic_geometry=GEOMETRY,
            working_set_budget_bytes=64 * 1024**2,
            minimum_system_available_bytes=1024,
            run_id=run_dir.name,
            resume_command="synthetic-resume-command",
        )

    def test_resumed_and_clean_runs_match_without_split_leakage(self) -> None:
        events: list[tuple[str, dict[str, object]]] = []

        def audit(event: str, payload: object) -> None:
            events.append((event, dict(payload)))

        loader = _SyntheticLoaderFactory()
        partial = run_sealing_pilot(
            self._config(self.run_dir),
            residual_gram_provider=_residual_provider,
            group_loader_factory=loader,
            resource_sampler=_DeterministicSampler(),
            audit_hook=audit,
            max_new_groups=2,
        )
        self.assertFalse(partial.complete)
        self.assertEqual(partial.status, "validation_incomplete")
        self.assertEqual(
            [
                payload
                for event, payload in events
                if event == "occurrence_evaluation"
                and payload["phase"] == "test"
            ],
            [],
        )
        first_validation_groups = set(loader.loader_calls[0])

        resumed = run_sealing_pilot(
            self._config(self.run_dir),
            residual_gram_provider=_residual_provider,
            group_loader_factory=loader,
            resource_sampler=_DeterministicSampler(),
            audit_hook=audit,
        )
        self.assertTrue(resumed.complete)
        self.assertEqual(resumed.status, "synthetic_fixture_complete")
        self.assertEqual(resumed.summary["soundness_failures"], 0)
        self.assertEqual(
            resumed.summary["evidence_grade"],
            SYNTHETIC_EVIDENCE_GRADE,
        )
        self.assertNotEqual(
            resumed.summary["evidence_grade"], GENUINE_EVIDENCE_GRADE
        )
        self.assertFalse(resumed.summary["genuine_qwen_efficacy_result"])
        self.assertFalse(resumed.summary["efficacy_claim_allowed"])
        diagnostic = resumed.summary["held_out_rank_diagnostic"]
        self.assertFalse(diagnostic["used_for_operating_point_selection"])
        self.assertEqual(diagnostic["ranks"], [0, 1, 2])
        self.assertEqual(diagnostic["coefficient_precisions"], [16, 64])
        self.assertEqual(resumed.summary["test_candidate_count"], 6)

        test_manifest = next(
            (self.run_dir / "checkpoints").glob("test_selected_*.json")
        )
        manifest_payload = json.loads(
            test_manifest.read_text(encoding="utf-8")
        )
        first_entry = next(iter(manifest_payload["completed"].values()))
        result_path = test_manifest.parent / first_entry["result_path"]
        result_payload = json.loads(
            result_path.read_text(encoding="utf-8")
        )
        configurations = result_payload["occurrences"][0][
            "rank_results"
        ]["configurations"]
        self.assertEqual(
            sorted(
                {
                    (
                        int(item["rank"]),
                        int(item["coefficient_precision"]),
                    )
                    for item in configurations
                }
            ),
            [
                (0, 16),
                (0, 64),
                (1, 16),
                (1, 64),
                (2, 16),
                (2, 64),
            ],
        )
        self.assertTrue(
            all(
                item["unresolved_row_geometry"][
                    "schema"
                ]
                == "rankbounds-unresolved-row-geometry-v1"
                for item in configurations
            )
        )

        # The second loader is the resumed validation pass.  Atomically
        # completed groups from the first pass must not be reopened.
        self.assertTrue(first_validation_groups)
        self.assertTrue(first_validation_groups.isdisjoint(loader.loader_calls[1]))

        basis_events = [
            payload
            for event, payload in events
            if event == "basis_training_layer"
        ]
        self.assertTrue(basis_events)
        self.assertTrue(
            all(
                payload["sequence_ids"] == ["train-sequence"]
                for payload in basis_events
            )
        )
        selection_index = next(
            index
            for index, (event, _) in enumerate(events)
            if event == "operating_point_selected"
        )
        test_event_indices = [
            index
            for index, (event, payload) in enumerate(events)
            if event == "occurrence_evaluation"
            and payload["phase"] == "test"
        ]
        self.assertTrue(test_event_indices)
        self.assertTrue(
            all(index > selection_index for index in test_event_indices)
        )
        self.assertTrue(
            all(
                events[index][1]["sequence_id"] == "test-sequence"
                for index in test_event_indices
            )
        )
        self.assertTrue(
            all(
                payload["sequence_id"] == "validation-sequence"
                for event, payload in events[:selection_index]
                if event == "occurrence_evaluation"
            )
        )

        clean = run_sealing_pilot(
            self._config(self.clean_run_dir),
            residual_gram_provider=_residual_provider,
            group_loader_factory=_SyntheticLoaderFactory(),
            resource_sampler=_DeterministicSampler(),
        )
        self.assertTrue(clean.complete)
        self.assertEqual(
            resumed.summary["scientific_result_sha256"],
            clean.summary["scientific_result_sha256"],
        )
        for relative in (
            "resolved_config.json",
            "provenance.json",
            "summary.json",
            "STATUS.md",
            "REPORT.md",
            "tables/trace_coverage.csv",
            "tables/traffic_pareto.csv",
            "tables/soundness_audit.csv",
            "tables/failure_reproductions.csv",
            "tables/resume_manifest.csv",
        ):
            self.assertTrue((self.run_dir / relative).is_file(), relative)

    def test_genuine_mode_rejects_fixture_geometry_and_loader(self) -> None:
        synthetic = self._config(self.run_dir)
        genuine = PilotConfig(
            run_dir=synthetic.run_dir,
            model_path=synthetic.model_path,
            compact_manifest=synthetic.compact_manifest,
            calibration_manifest=synthetic.calibration_manifest,
            corpus_path=synthetic.corpus_path,
            split_config=synthetic.split_config,
            source_kind=GENUINE_SOURCE,
            synthetic_model_sha256=MODEL_SHA,
            synthetic_geometry=GEOMETRY,
        )
        with self.assertRaises(PilotPreflightError):
            preflight_sealing_pilot(genuine)

    def test_unresolved_geometry_distinguishes_radius_gap_and_wrong_centre(
        self,
    ) -> None:
        target = np.array([1.0, 1.0], dtype=np.float32)
        ulp = local_ulp(np.float32(1.0), np.float32)
        centres = np.array(
            [
                1.0,
                float(
                    np.nextafter(
                        np.float32(1.0),
                        np.float32(np.inf),
                        dtype=np.float32,
                    )
                ),
            ],
            dtype=np.float64,
        )
        radii = np.array([0.75 * ulp, 2.0 * ulp], dtype=np.float64)
        seal = seal_intervals(centres, radii, np.float32)
        self.assertFalse(np.any(seal.sealed))
        payload, deficits = _unresolved_row_geometry(
            centre=centres,
            radius=radii,
            seal=seal,
            reference_rounded=target,
            target="float32",
            previous_deficit_ulps=None,
            previous_rank=None,
        )
        self.assertEqual(payload["unresolved_rows"], 2)
        self.assertEqual(payload["centre_correct_cell_count"], 1)
        self.assertEqual(payload["centre_wrong_cell_count"], 1)
        self.assertEqual(
            payload[
                "not_rescuable_by_same_centre_radius_shrink_count"
            ],
            1,
        )
        self.assertTrue(np.all(np.isfinite(deficits)))
        histogram = payload["endpoint_deficit_local_ulps_histogram"]
        self.assertEqual(histogram["finite_nonnegative_count"], 2)


if __name__ == "__main__":
    unittest.main()
