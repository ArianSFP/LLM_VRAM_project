from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from rankbounds_nvme.postprocess_screening import (
    BOOTSTRAP_REPLICATES,
    OUTPUT_TABLES,
    PARTIAL_DIAGNOSTIC_GRADE,
    PostprocessError,
    postprocess_run,
)
from rankbounds_nvme.statistics import sequence_cluster_bootstrap
from rankbounds_nvme.study_tables import COMMON_KEYS


MODEL_SHA = "a" * 64
TRACE_SHA = "b" * 64
EVIDENCE = "controlled_screening_fixture"


def _stats(value: float) -> dict[str, float | int]:
    return {
        "count": 1,
        "finite_count": 1,
        "minimum": value,
        "maximum": value,
        "mean": value,
        "p10": value,
        "p50": value,
        "p90": value,
        "p95": value,
        "p99": value,
    }


def _failure(sequence_id: str) -> dict[str, object]:
    return {
        "sequence_id": sequence_id,
        "token_position": 0,
        "context_length": 8,
        "layer": 0,
        "expert": 1,
        "projection": "gate",
        "selector": "flat_cumulative",
        "row_index": 3,
        "check_name": "cauchy_schwarz_interval",
        "w0_hash": "w0",
        "residual_hash": "residual",
        "activation_hash": "activation",
        "centre": 0.0,
        "radius": 0.5,
        "lower_endpoint": -0.5,
        "upper_endpoint": 0.5,
        "exact_reference": 0.75,
        "rounded_reference": 0.75,
        "sealed_prediction": 0.5,
        "coefficient_error": 0.1,
        "residual_tail_error": 0.2,
        "arithmetic_error": 0.3,
        "backend_error": 0.0,
    }


def _configuration(
    *,
    sequence_id: str,
    rows: int,
    unresolved: int,
    rank: int,
    ranged_encoding: bool,
    failing: bool = False,
) -> dict[str, object]:
    fallback_bytes = unresolved * 4
    fallback: dict[str, object] = {
        "row_count": unresolved,
        "logical_packed_bytes": fallback_bytes,
        "actual_packed_payload_bytes": fallback_bytes,
        "contiguous_span_bytes": fallback_bytes,
        "page_rounded_bytes": 0 if unresolved == 0 else 4096,
        "requested_aligned_bytes": fallback_bytes,
        "alignment_padding_bytes": 0,
    }
    if ranged_encoding:
        ranges = [] if unresolved == 0 else [[0, unresolved]]
        fallback.update(
            {
                "row_index_encoding": "half_open_ranges",
                "row_ranges": ranges,
                "row_indices_sha256": hashlib.sha256(
                    json.dumps(ranges).encode()
                ).hexdigest(),
            }
        )
    else:
        fallback["row_indices"] = list(range(unresolved))

    metadata_bytes = 100 + rank
    failures = [_failure(sequence_id)] if failing else []
    return {
        "basis_method": "activation_pca",
        "selector": "flat_cumulative",
        "rank": rank,
        "coefficient_precision": 16,
        "target_dtype": "float32",
        "rows": rows,
        "rows_sealed": rows - unresolved,
        "rows_unresolved": unresolved,
        "complete_vector_sealed": unresolved == 0,
        "interval_failures": int(failing),
        "sealed_failures": 0,
        "fallback_failures": 0,
        "tail_monotonicity_failures": 0,
        "reconstruction_failures": 0,
        "soundness_failures": int(failing),
        "metadata": {
            "total_encoded_bytes": metadata_bytes,
            "inter_component_padding_bytes": 0,
            "final_padding_bytes": 0,
            "components": [
                {"name": "header", "payload_bytes": 8},
                {"name": "basis", "payload_bytes": rank * 2},
                {"name": "coefficients", "payload_bytes": rank},
                {"name": "coefficient_row_scales", "payload_bytes": rank},
                {"name": "row_radii", "payload_bytes": 16},
                {"name": "selector", "payload_bytes": 2},
                {"name": "row_mask", "payload_bytes": 2},
                {"name": "row_indices", "payload_bytes": unresolved * 2},
            ],
        },
        "fallback": fallback,
        "complete_residual": {"requested_aligned_bytes": rows * 100},
        "total_repair_bytes": metadata_bytes + fallback_bytes,
        "radius_ulps": _stats(2.0 + rank),
        "rounding_clearance": _stats(0.25),
        "rho": _stats(0.5),
        "x_perp_norm": 1.0 + rank,
        "coefficient_error_mean": 0.01,
        "residual_tail_mean": 0.02,
        "arithmetic_error_mean": 0.03,
        "backend_error_mean": 0.0,
        "failures": failures,
    }


def _occurrence(
    sequence_id: str,
    *,
    rows: int,
    unresolved_by_rank: dict[int, int],
    ranged_encoding: bool,
    failing_rank: int | None = None,
) -> dict[str, object]:
    return {
        "active_slot": 0,
        "context_length": 8,
        "prompt_domain": "shared_domain",
        "routing_weight": 0.5,
        "sample_id": f"sample-{sequence_id}",
        "sequence_id": sequence_id,
        "token_position": 0,
        "rank_results": {
            "configurations": [
                _configuration(
                    sequence_id=sequence_id,
                    rows=rows,
                    unresolved=unresolved,
                    rank=rank,
                    ranged_encoding=ranged_encoding,
                    failing=rank == failing_rank,
                )
                for rank, unresolved in sorted(unresolved_by_rank.items())
            ]
        },
    }


def _resource_usage(offset: int) -> dict[str, object]:
    return {
        "before": {
            "working_set_bytes": 1000 + offset,
            "nested": {"preserved": True},
        },
        "after": {
            "peak_working_set_bytes": 2000 + offset,
            "committed_virtual_bytes": 3000 + offset,
            "system_available_bytes": 4000 + offset,
        },
        "delta": {
            "page_faults": 5 + offset,
            "process_io_read_bytes": 123 + offset,
            "process_io_write_bytes": 7 + offset,
            "elapsed_seconds": 2.0 + offset,
        },
        "process_io_note": (
            "OS process transfer counters; not asserted to be physical NVMe"
        ),
        "timing_label": "fixture_timing",
    }


class PostprocessScreeningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.run_dir = Path(self.temporary.name) / "fixture_run"
        self.checkpoints = self.run_dir / "checkpoints"
        self.checkpoints.mkdir(parents=True)

        self.resolved = {
            "schema": "fixture-config-v1",
            "run_id": "fixture_run",
            "expected_model_sha256": MODEL_SHA,
            "evidence_grade": EVIDENCE,
            "target_dtype": "float32",
            "seed": 123,
            "ranks": [0, 4],
            "split_config": {
                "train": ["train"],
                "validation": ["v_short", "v_long"],
                "test": ["t"],
            },
            "nested": {"must": {"remain": ["unchanged"]}},
        }
        self.provenance = {
            "schema": "fixture-provenance-v1",
            "evidence_grade": EVIDENCE,
            "model": {"sha256": MODEL_SHA, "nested": {"read_only": True}},
            "traces": {
                "compact_manifest_sha256": TRACE_SHA,
                "compact_validation": {"layers": [0], "records": 3},
            },
        }
        self._write_json(self.run_dir / "resolved_config.json", self.resolved)
        self._write_json(self.run_dir / "provenance.json", self.provenance)
        self._write_json(
            self.run_dir / "summary.json",
            {
                "complete": True,
                "validation_complete": True,
                "test_finalized_after_validation_selection": True,
            },
        )

        validation = {
            "group": {"layer": 0, "projection": "gate", "expert": 1},
            "occurrence_count": 2,
            "occurrences": [
                _occurrence(
                    "v_short",
                    rows=10,
                    unresolved_by_rank={0: 5, 4: 0},
                    ranged_encoding=False,
                ),
                _occurrence(
                    "v_long",
                    rows=90,
                    unresolved_by_rank={0: 90, 4: 45},
                    ranged_encoding=True,
                    failing_rank=4,
                ),
            ],
            "ranks": [0, 4],
            "resource_usage": _resource_usage(0),
        }
        test = {
            "group": {"layer": 0, "projection": "gate", "expert": 1},
            "occurrence_count": 1,
            "occurrences": [
                _occurrence(
                    "t",
                    rows=10,
                    unresolved_by_rank={4: 1},
                    ranged_encoding=True,
                )
            ],
            "ranks": [4],
            "resource_usage": _resource_usage(10),
        }
        self.validation_result = self._write_completed(
            "validation_codec.json",
            "validation_codec_groups/group-L000-gate-E0001.json",
            validation,
        )
        self.test_result = self._write_completed(
            "test_selected_codec.json",
            "test_selected_codec_groups/group-L000-gate-E0001.json",
            test,
        )

    @staticmethod
    def _write_json(path: Path, value: object) -> bytes:
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded = (
            json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode()
        path.write_bytes(encoded)
        return encoded

    def _write_completed(
        self, manifest_name: str, relative: str, payload: object
    ) -> Path:
        result = self.checkpoints / relative
        encoded = self._write_json(result, payload)
        manifest = {
            "run_fingerprint": "fixture",
            "completed": {
                "000:gate:0001": {
                    "layer": 0,
                    "projection": "gate",
                    "expert": 1,
                    "result_path": relative.replace("/", "\\"),
                    "sha256": hashlib.sha256(encoded).hexdigest(),
                }
            },
        }
        self._write_json(self.checkpoints / manifest_name, manifest)
        return result

    @staticmethod
    def _read_csv(path: Path) -> list[dict[str, str]]:
        with path.open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    def test_emits_tables_with_clustered_cis_and_explicit_gaps(self) -> None:
        source_paths = [
            self.run_dir / "resolved_config.json",
            self.run_dir / "provenance.json",
            self.checkpoints / "validation_codec.json",
            self.checkpoints / "test_selected_codec.json",
            self.validation_result,
            self.test_result,
        ]
        before = {path: path.read_bytes() for path in source_paths}

        emitted = postprocess_run(self.run_dir)

        self.assertEqual(
            set(emitted),
            {*OUTPUT_TABLES, "evidence_availability.csv"},
        )
        self.assertTrue(all(path.is_file() for path in emitted.values()))
        self.assertEqual(
            before, {path: path.read_bytes() for path in source_paths}
        )
        self.assertEqual(
            json.loads((self.run_dir / "resolved_config.json").read_text())[
                "nested"
            ],
            {"must": {"remain": ["unchanged"]}},
        )

        row_sealing = self._read_csv(emitted["row_sealing_by_rank.csv"])
        selected = next(
            row
            for row in row_sealing
            if row["split"] == "validation" and row["rank"] == "4"
        )
        expected_ci = sequence_cluster_bootstrap(
            [
                {"sequence_id": "v_short", "u": 0, "n": 10},
                {"sequence_id": "v_long", "u": 45, "n": 90},
            ],
            numerator_col="u",
            denominator_col="n",
            replicates=BOOTSTRAP_REPLICATES,
            seed=123,
        )
        self.assertAlmostEqual(float(selected["ci95_low"]), expected_ci.low)
        self.assertAlmostEqual(float(selected["ci95_high"]), expected_ci.high)
        self.assertEqual(selected["model_sha256"], MODEL_SHA)
        self.assertEqual(selected["trace_manifest_sha256"], TRACE_SHA)
        self.assertEqual(selected["evidence_grade"], EVIDENCE)
        # A pooled percentile cannot be reconstructed from two stored
        # per-occurrence percentiles, so the postprocessor leaves it blank.
        self.assertEqual(selected["radius_ulps_p50"], "")

        requirements = self._read_csv(
            emitted["layer_rank_requirements.csv"]
        )
        validation_requirement = next(
            row for row in requirements if row["split"] == "validation"
        )
        self.assertEqual(
            validation_requirement["rank_for_90_percent"], ">max_rank"
        )
        self.assertEqual(
            validation_requirement["rank_for_99_percent"], ">max_rank"
        )
        self.assertEqual(
            validation_requirement["rank_for_99_9_percent"], ">max_rank"
        )

        traffic = self._read_csv(emitted["traffic_pareto.csv"])
        self.assertEqual(
            {row["residency_scenario"] for row in traffic},
            {"all_metadata_streamed_cold"},
        )
        resources = self._read_csv(emitted["resource_usage.csv"])
        validation_resource = next(
            row for row in resources if row["split"] == "validation"
        )
        self.assertEqual(validation_resource["storage_read_bytes"], "123")
        nvme = self._read_csv(emitted["nvme_io.csv"])
        self.assertTrue(all(row["observed_read_bytes"] == "" for row in nvme))
        self.assertTrue(
            all(row["observed_write_bytes"] == "" for row in nvme)
        )
        failures = self._read_csv(emitted["failure_reproductions.csv"])
        self.assertEqual(len(failures), 1)
        self.assertIn(
            "check=cauchy_schwarz_interval",
            failures[0]["reproduction_path"],
        )

        for name in OUTPUT_TABLES:
            with emitted[name].open(newline="", encoding="utf-8") as stream:
                header = next(csv.reader(stream))
            self.assertEqual(tuple(header[: len(COMMON_KEYS)]), COMMON_KEYS)

        availability = self._read_csv(
            emitted["evidence_availability.csv"]
        )
        by_artifact = {row["artifact"]: row for row in availability}
        for unavailable in (
            "gate_up_joint_sealing.csv",
            "down_aggregate_sealing.csv",
            "first_seal_waterfall.csv",
            "observed_physical_nvme_bytes",
            "plots",
        ):
            self.assertEqual(by_artifact[unavailable]["status"], "unavailable")
        self.assertIn(
            "2000 replicates",
            by_artifact["clustered_confidence_intervals"]["reason"],
        )
        self.assertEqual(by_artifact["nvme_io.csv"]["status"], "partial")
        self.assertFalse(
            (self.run_dir / "tables" / "gate_up_joint_sealing.csv").exists()
        )

    def test_rejects_mutated_completed_checkpoint(self) -> None:
        self.validation_result.write_text(
            self.validation_result.read_text(encoding="utf-8") + " ",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(PostprocessError, "SHA-256 mismatch"):
            postprocess_run(self.run_dir)

    def test_requires_finalized_summary_before_any_table_write(self) -> None:
        self._write_json(
            self.run_dir / "summary.json",
            {
                "complete": False,
                "validation_complete": True,
                "test_finalized_after_validation_selection": False,
            },
        )
        with self.assertRaisesRegex(
            PostprocessError, "refusing to emit efficacy tables"
        ):
            postprocess_run(self.run_dir)
        self.assertFalse((self.run_dir / "tables").exists())

        emitted = postprocess_run(self.run_dir, allow_partial=True)
        for name in OUTPUT_TABLES:
            rows = self._read_csv(emitted[name])
            self.assertTrue(rows, name)
            self.assertTrue(
                all(
                    row["evidence_grade"] == PARTIAL_DIAGNOSTIC_GRADE
                    for row in rows
                ),
                name,
            )
        availability = self._read_csv(
            emitted["evidence_availability.csv"]
        )
        self.assertTrue(availability)
        self.assertTrue(
            all(
                row["status"] == PARTIAL_DIAGNOSTIC_GRADE
                and row["evidence_grade"] == PARTIAL_DIAGNOSTIC_GRADE
                for row in availability
            )
        )


if __name__ == "__main__":
    unittest.main()
