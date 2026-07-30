from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


WORK_DIR = Path(__file__).resolve().parents[1]
MODULE_PATH = WORK_DIR / "scripts" / "build_main_assembly_manifest.py"
SPEC = importlib.util.spec_from_file_location(
    "build_main_assembly_manifest", MODULE_PATH
)
assert SPEC is not None and SPEC.loader is not None
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class MainAssemblyManifestFixture:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        (self.root / "config").mkdir(parents=True)
        self.capture_root = self.root / "traces" / "capture"
        self.capture_root.mkdir(parents=True)
        self.sequence_metadata: dict[str, dict[str, str]] = {}
        self.parts: list[dict[str, object]] = []
        split_sequences = {
            "train": [f"domain_train_{index:02d}" for index in range(8)],
            "validation": [f"domain_val_{index:02d}" for index in range(4)],
            "test": [f"domain_test_{index:02d}" for index in range(4)],
        }
        for split, sequence_ids in split_sequences.items():
            for sequence_id in sequence_ids:
                self._write_part(sequence_id, split)
        self.capture_set = self.capture_root / "capture_set.json"
        _write_json(
            self.capture_set,
            {
                "schema": builder.CAPTURE_SET_SCHEMA,
                "run_status": "complete",
                "model_sha256": builder.MODEL_SHA256,
                "sequence_count_target": 16,
                "committed_positions_target": 128,
                "committed_positions_observed": 128,
                "committed_positions_per_sequence_target": 8,
                "whole_sequence_split_isolation": True,
                "immutable_parts": self.parts,
            },
        )
        self.capture_sha = _sha(self.capture_set)
        self.callback = self.root / "traces" / "callback" / "backend_equivalence.csv"
        _write_csv(
            self.callback,
            ["status", "exact_byte_match", "committed_token_ids_match"],
            [
                {
                    "status": "pass",
                    "exact_byte_match": "True",
                    "committed_token_ids_match": "True",
                }
            ],
        )
        self.backend = self.root / "runs" / "backend" / "backend_equivalence.csv"
        _write_csv(
            self.backend,
            [
                "evidence_grade",
                "mismatches",
                "shared_q8_backend_bound_violations",
            ],
            [
                {
                    "evidence_grade": "empirical_capture_backend_certificate",
                    "mismatches": 0,
                    "shared_q8_backend_bound_violations": 0,
                }
            ],
        )
        self.validation_csv = self._write_grade_a("validation")
        self.test_csv = self._write_grade_a("test")

    def _write_part(self, sequence_id: str, split: str) -> None:
        part_dir = self.capture_root / f"{sequence_id}__offset_000"
        part_dir.mkdir()
        declarations = [
            {
                "path": name,
                "bytes": index + 1,
                "sha256": hashlib.sha256(
                    f"{sequence_id}:{name}".encode("utf-8")
                ).hexdigest(),
            }
            for index, name in enumerate(sorted(builder.MANDATORY_RAW_DECLARATIONS))
        ]
        manifest = part_dir / "manifest.json"
        _write_json(
            manifest,
            {
                "sequence_id": sequence_id,
                "run_status": "complete",
                "observed_model_sha256": builder.MODEL_SHA256,
                "model_sha256_verified_by_tool": True,
                "final_logits_written": True,
                "raw_files": declarations,
            },
        )
        manifest_sha = _sha(manifest)
        level0 = part_dir / "level0_validation.json"
        _write_json(
            level0,
            {
                "schema": builder.LEVEL0_SCHEMA,
                "status": "pass",
                "sequence_id": sequence_id,
                "model_sha256": builder.MODEL_SHA256,
                "trace_manifest_sha256": manifest_sha,
                "soundness_failures": 0,
                "committed_tokens": 8,
                "full_logits_records": 8,
                "raw_file_checksums_verified": {
                    item["path"]: item["sha256"] for item in declarations
                },
            },
        )
        coverage = part_dir / "trace_coverage.csv"
        coverage.write_text("coverage_complete\nTrue\n", encoding="utf-8")
        self.sequence_metadata[sequence_id] = {
            "split": split,
            "manifest_sha": manifest_sha,
            "manifest_path": str(manifest),
        }
        self.parts.append(
            {
                "sequence_id": sequence_id,
                "split": split,
                "run_status": "complete",
                "capture_token_offset": 0,
                "committed_token_count": 8,
                "resume_capture_token_offset": 8,
                "part_directory": str(part_dir),
                "manifest_sha256": manifest_sha,
                "level0_validation_sha256": _sha(level0),
            }
        )

    def _write_grade_a(self, split: str) -> Path:
        run_dir = self.root / "runs" / f"frozen_main_{split}"
        csv_path = run_dir / "candidate_agreement.csv"
        rows = []
        for sequence_id, metadata in sorted(self.sequence_metadata.items()):
            if metadata["split"] != split:
                continue
            rows.append(
                {
                    "run_id": f"frozen_main_{split}",
                    "trace_sha": metadata["manifest_sha"],
                    "split": split,
                    "evidence_grade": "empirical_shadow_agreement",
                    "sequence_id": sequence_id,
                    "candidate_source": "q8fp2_progressive_shadow",
                }
            )
        _write_csv(
            csv_path,
            [
                "run_id",
                "trace_sha",
                "split",
                "evidence_grade",
                "sequence_id",
                "candidate_source",
            ],
            rows,
        )
        _write_json(
            run_dir / "summary.json",
            {
                "status": "complete",
                "evidence_grade": "empirical_shadow_agreement",
                "certificate_claim": False,
            },
        )
        _write_json(
            run_dir / "resolved_config.json",
            {"command": "empirical", "split": split},
        )
        _write_json(
            run_dir / "frozen_selection_provenance.json",
            {
                "split": split,
                "mode": "empirical",
                "capture_set_manifest_sha256": self.capture_sha,
                "test_configuration_changed": False,
            },
        )
        return csv_path

    def build(self, **overrides: object) -> dict[str, object]:
        arguments: dict[str, object] = {
            "capture_set": self.capture_set,
            "callback_equivalence": self.callback,
            "backend_equivalence": self.backend,
            "grade_a_validation_csvs": [self.validation_csv],
            "grade_a_test_csvs": [self.test_csv],
        }
        arguments.update(overrides)
        return builder.build_manifest(self.root, **arguments)


class BuildMainAssemblyManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.fixture = MainAssemblyManifestFixture(self.root)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_builds_all_inputs_without_opening_raw_tensor_or_logit_files(self) -> None:
        for part in self.fixture.parts:
            part_dir = Path(str(part["part_directory"]))
            for raw_name in builder.MANDATORY_RAW_DECLARATIONS:
                self.assertFalse((part_dir / raw_name).exists())

        manifest = self.fixture.build()
        inputs = manifest["inputs"]
        self.assertEqual(manifest["schema"], builder.ASSEMBLY_SCHEMA)
        self.assertEqual(len(inputs), 36)
        self.assertEqual(
            sum(item["kind"] == "level0_trace" for item in inputs), 16
        )
        for item in inputs:
            if item["kind"] in {"level0_trace", "resource_manifest"}:
                self.assertEqual(
                    item["identity"]["evidence_grade"],
                    "empirical_capture_backend_certificate",
                )
        self.assertEqual(
            sum(item["kind"] == "resource_manifest" for item in inputs), 16
        )
        self.assertEqual(
            sum(item["kind"] == "backend_equivalence" for item in inputs), 2
        )
        grade_a = [
            item for item in inputs if item["kind"] == "grade_a_candidates"
        ]
        self.assertEqual(len(grade_a), 2)
        self.assertFalse(
            any(item["kind"] == "grade_b_nominal" for item in inputs)
        )
        expected_dataset_path = self.fixture.capture_set.relative_to(
            self.root
        ).as_posix()
        for item in grade_a:
            self.assertEqual(
                item["identity"]["trace_sha256"], self.fixture.capture_sha
            )
            self.assertEqual(item["dataset_manifest_path"], expected_dataset_path)
            self.assertEqual(len(item["trace_manifest_paths"]), 4)

    def test_rejects_part_metadata_tampering(self) -> None:
        manifest_path = Path(str(self.fixture.parts[0]["part_directory"])) / "manifest.json"
        manifest_path.write_text(
            manifest_path.read_text(encoding="utf-8") + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(
            builder.MainAssemblyManifestError,
            "Part manifest/Level-0 SHA mismatch",
        ):
            self.fixture.build()

    def test_requires_both_completed_grade_a_splits(self) -> None:
        with self.assertRaisesRegex(
            builder.MainAssemblyManifestError,
            "validation and test CSV is required",
        ):
            self.fixture.build(grade_a_test_csvs=[])

    def test_rejects_historical_grade_b_local_error_definition(self) -> None:
        run_dir = self.root / "runs" / "historical_nominal"
        nominal_csv = run_dir / "nominal_vjp_oracle.csv"
        _write_csv(
            nominal_csv,
            ["split", "sequence_id", "evidence_grade", "trace_sha"],
            [
                {
                    "split": "validation",
                    "sequence_id": sequence_id,
                    "evidence_grade": "nominal_vjp_oracle",
                    "trace_sha": metadata["manifest_sha"],
                }
                for sequence_id, metadata in sorted(
                    self.fixture.sequence_metadata.items()
                )
                if metadata["split"] == "validation"
            ],
        )
        _write_json(
            run_dir / "resolved_config.json",
            {"nominal_local_error_definition": "historical_local_error_v1"},
        )
        _write_json(
            run_dir / "summary.json",
            {
                "status": "complete",
                "evidence_grade": "nominal_vjp_oracle",
                "certificate_claim": False,
                "nominal_local_error_definition": "historical_local_error_v1",
            },
        )
        with self.assertRaisesRegex(
            builder.MainAssemblyManifestError,
            "historical nominal rows are forbidden",
        ):
            self.fixture.build(grade_b_csvs=[nominal_csv])

    def test_writes_config_atomically_and_never_executes_assembly(self) -> None:
        manifest = self.fixture.build()
        result = builder.write_manifest(
            self.root,
            "config/main_result_assembly_inputs.json",
            manifest,
        )
        self.assertEqual(result["input_count"], 36)
        self.assertEqual(result["level0_count"], 16)
        self.assertEqual(result["resource_manifest_count"], 16)
        self.assertEqual(result["grade_a_count"], 2)
        self.assertEqual(result["grade_b_count"], 0)
        self.assertFalse(result["assembly_executed"])
        self.assertFalse(result["raw_tensor_or_logit_files_opened"])
        self.assertFalse(
            (self.root / "config" / "main_result_assembly_inputs.json.partial").exists()
        )
        with self.assertRaisesRegex(
            builder.MainAssemblyManifestError,
            "already exists",
        ):
            builder.write_manifest(
                self.root,
                "config/main_result_assembly_inputs.json",
                manifest,
            )


if __name__ == "__main__":
    unittest.main()
