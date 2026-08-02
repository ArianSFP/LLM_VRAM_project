from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import tempfile
import unittest


WORK_DIR = Path(__file__).resolve().parents[1]
MODULE_PATH = WORK_DIR / "scripts" / "build_final_research_report.py"
SPEC = importlib.util.spec_from_file_location(
    "build_final_research_report", MODULE_PATH
)
assert SPEC is not None and SPEC.loader is not None
reporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reporter)


def _json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class FinalReportFixture:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        for directory in ("config", "provenance", "runs", "traces", "src"):
            (self.root / directory).mkdir(parents=True, exist_ok=True)
        (self.root / "src" / "reporting_schema.mjs").write_bytes(
            (WORK_DIR / "src" / "reporting_schema.mjs").read_bytes()
        )
        (self.root / "POST_UPGRADE_RECERTIFICATION.md").write_text(
            "# Post-upgrade recertification\n", encoding="utf-8"
        )
        self._write_model_verification()
        self._write_frozen_files()
        self._write_capture()
        self.validation_csv = self._write_candidate_run("validation")
        self.test_csv = self._write_candidate_run(
            "test",
            validation_selection=(
                self.validation_csv.parent / "frozen_selection_provenance.json"
            ),
        )
        self._write_assembly_manifest()
        self.run_dir = self.root / "runs" / "main_assembled"
        self._write_assembled_tables()
        self._write_upstream_snapshots()

    def _write_model_verification(self) -> None:
        _json(
            self.root / "provenance" / "model_verification.json",
            {
                "schema": "rankbounds_token_certification.model_verification.v1",
                "status": "verified",
                "model": {
                    "observed_sha256": reporter.MODEL_SHA256,
                    "expected_sha256": reporter.MODEL_SHA256,
                    "sha256_verified": True,
                    "dequantisation_performed": False,
                },
                "gguf": {
                    "access_mode": "read_only_file_backed_mmap",
                    "geometry": {
                        "observed": {
                            "expert_intermediate_width": 512,
                            "experts": 256,
                            "layers": 40,
                            "residual_width": 2048,
                            "selected_experts": 8,
                        },
                        "logical_projection_shapes": {
                            "gate": [512, 2048],
                            "up": [512, 2048],
                            "down": [2048, 512],
                        },
                    },
                },
            },
        )

    def _write_frozen_files(self) -> None:
        self.frozen_path = self.root / "config" / "frozen_operating_point.json"
        _json(
            self.frozen_path,
            {
                "schema": "rankbounds-token-certification-frozen-operating-point-v1",
                "model_sha256": reporter.MODEL_SHA256,
                "candidate_source": reporter.EXPECTED_CANDIDATE_SOURCE,
                "approximation_scope": reporter.EXPECTED_SCOPE,
                "codec": reporter.EXPECTED_CODEC,
                "basis_method": reporter.EXPECTED_BASIS,
                "rank_schedule": list(reporter.RANKS),
                "coefficient_precision_bits": 16,
                "coefficient_precision_kind": reporter.EXPECTED_PRECISION,
                "competitor_k": reporter.EXPECTED_COMPETITOR_K,
                "target_dtype": reporter.EXPECTED_TARGET_DTYPE,
                "test_policy": "configuration immutable before any test-result analysis",
                "rigorous_whole_token_execution_enabled": False,
                "rigorous_blocker": "controlled fixture unsupported RMSNorm contract",
                "stop_rule_decision": "retain Grade A; no Grade C",
            },
        )
        self.implementation_path = (
            self.root / "config" / "evaluation_implementation_freeze.json"
        )
        _json(
            self.implementation_path,
            {
                "schema": "rankbounds-token-certification-implementation-freeze-v1",
                "work_dir": str(self.root),
                "code_tree_sha256": "a" * 64,
                "python": {"executable_sha256": "b" * 64},
                "numpy": {"tree_sha256": "c" * 64, "version": "fixture"},
            },
        )

    def _write_capture(self) -> None:
        capture_root = self.root / "traces" / "capture"
        capture_root.mkdir()
        self.sequence_metadata: dict[str, dict[str, object]] = {}
        immutable_parts: list[dict[str, object]] = []
        split_sequences = {
            "train": [f"domain_train_{index:02d}" for index in range(8)],
            "validation": [f"domain_val_{index:02d}" for index in range(4)],
            "test": [f"domain_test_{index:02d}" for index in range(4)],
        }
        for split, sequences in split_sequences.items():
            for sequence_index, sequence_id in enumerate(sequences):
                domain = f"{split}_domain_{sequence_index}"
                part_dir = capture_root / f"{sequence_id}__offset_000"
                part_dir.mkdir()
                declarations = [
                    {
                        "path": name,
                        "bytes": index + 1,
                        "sha256": hashlib.sha256(
                            f"{sequence_id}:{name}".encode()
                        ).hexdigest(),
                    }
                    for index, name in enumerate(
                        sorted(reporter.MANDATORY_RAW_DECLARATIONS)
                    )
                ]
                manifest_path = part_dir / "manifest.json"
                _json(
                    manifest_path,
                    {
                        "sequence_id": sequence_id,
                        "prompt_domain": domain,
                        "run_status": "complete",
                        "observed_model_sha256": reporter.MODEL_SHA256,
                        "model_sha256_verified_by_tool": True,
                        "final_logits_written": True,
                        "raw_files": declarations,
                    },
                )
                manifest_sha = _sha(manifest_path)
                level0_path = part_dir / "level0_validation.json"
                _json(
                    level0_path,
                    {
                        "schema": reporter.LEVEL0_SCHEMA,
                        "status": "pass",
                        "sequence_id": sequence_id,
                        "model_sha256": reporter.MODEL_SHA256,
                        "trace_manifest_sha256": manifest_sha,
                        "soundness_failures": 0,
                        "committed_tokens": 8,
                        "full_logits_records": 8,
                        "raw_file_checksums_verified": {
                            item["path"]: item["sha256"] for item in declarations
                        },
                    },
                )
                coverage_path = part_dir / "trace_coverage.csv"
                coverage_path.write_text(
                    "coverage_complete\nTrue\n", encoding="utf-8"
                )
                immutable_parts.append(
                    {
                        "sequence_id": sequence_id,
                        "split": split,
                        "prompt_domain": domain,
                        "capture_token_offset": 0,
                        "committed_token_count": 8,
                        "resume_capture_token_offset": 8,
                        "run_status": "complete",
                        "part_directory": str(part_dir),
                        "manifest_sha256": manifest_sha,
                        "level0_validation_sha256": _sha(level0_path),
                    }
                )
                self.sequence_metadata[sequence_id] = {
                    "split": split,
                    "domain": domain,
                    "manifest_sha": manifest_sha,
                    "manifest_path": manifest_path,
                    "level0_path": level0_path,
                    "coverage_path": coverage_path,
                }
        self.capture_path = capture_root / "capture_set.json"
        _json(
            self.capture_path,
            {
                "schema": reporter.CAPTURE_SET_SCHEMA,
                "run_status": "complete",
                "model_sha256": reporter.MODEL_SHA256,
                "sequence_count_target": 16,
                "committed_positions_target": 128,
                "committed_positions_observed": 128,
                "committed_positions_per_sequence_target": 8,
                "whole_sequence_split_isolation": True,
                "immutable_parts": immutable_parts,
            },
        )
        self.capture_sha = _sha(self.capture_path)

    @staticmethod
    def _correct_count(split: str, rank: int) -> int:
        test = {0: 18, 2: 20, 4: 22, 8: 24, 16: 26, 32: 28, 64: 30}
        validation = {0: 20, 2: 22, 4: 24, 8: 26, 16: 28, 32: 30, 64: 31}
        return (test if split == "test" else validation)[rank]

    def _write_candidate_run(
        self,
        split: str,
        *,
        validation_selection: Path | None = None,
    ) -> Path:
        run_dir = self.root / "runs" / f"frozen_{split}"
        run_dir.mkdir()
        training_sequences = sorted(
            sequence_id
            for sequence_id, metadata in self.sequence_metadata.items()
            if metadata["split"] == "train"
        )
        basis = {
            "method": reporter.EXPECTED_BASIS,
            "training_samples": 64,
            "training_sequences": training_sequences,
            "basis_sha256": "d" * 64,
        }
        basis_path = run_dir / "basis_training.json"
        _json(basis_path, basis)
        csv_path = run_dir / "candidate_agreement.csv"
        fieldnames = [
            "run_id",
            "model_sha",
            "trace_sha",
            "split",
            "evidence_grade",
            "candidate_source",
            "suffix_depth",
            "approximation_scope",
            "codec",
            "basis",
            "rank",
            "coefficient_precision",
            "competitor_K",
            "target_dtype",
            "sequence_id",
            "token_position",
            "prompt_domain",
            "exact_target_token",
            "shadow_candidate",
            "candidate_correct",
            "shadow_top2_competitor",
            "shadow_top2_margin",
            "exact_top1_top2_margin",
            "rank_bytes",
            "rank_compute_seconds",
            "projection_backend_bitwise_match_all",
        ]
        token_keys = [
            (sequence_id, position)
            for sequence_id, metadata in sorted(self.sequence_metadata.items())
            if metadata["split"] == split
            for position in range(8)
        ]
        rows: list[dict[str, object]] = []
        for rank in reporter.RANKS:
            correct_count = self._correct_count(split, rank)
            for token_index, (sequence_id, position) in enumerate(token_keys):
                exact = 1000 + token_index
                correct = token_index < correct_count
                rows.append(
                    {
                        "run_id": f"frozen_{split}",
                        "model_sha": reporter.MODEL_SHA256,
                        "trace_sha": self.sequence_metadata[sequence_id][
                            "manifest_sha"
                        ],
                        "split": split,
                        "evidence_grade": "empirical_shadow_agreement",
                        "candidate_source": reporter.EXPECTED_CANDIDATE_SOURCE,
                        "suffix_depth": 1,
                        "approximation_scope": reporter.EXPECTED_SCOPE,
                        "codec": reporter.EXPECTED_CODEC,
                        "basis": reporter.EXPECTED_BASIS,
                        "rank": rank,
                        "coefficient_precision": reporter.EXPECTED_PRECISION,
                        "competitor_K": reporter.EXPECTED_COMPETITOR_K,
                        "target_dtype": reporter.EXPECTED_TARGET_DTYPE,
                        "sequence_id": sequence_id,
                        "token_position": position,
                        "prompt_domain": self.sequence_metadata[sequence_id]["domain"],
                        "exact_target_token": exact,
                        "shadow_candidate": exact if correct else exact + 99,
                        "candidate_correct": correct,
                        "shadow_top2_competitor": exact + 1,
                        "shadow_top2_margin": 0.25 + rank / 1000.0,
                        "exact_top1_top2_margin": 0.1 + token_index / 100.0,
                        "rank_bytes": rank * 128,
                        "rank_compute_seconds": 0.01 + rank / 1000.0,
                        "projection_backend_bitwise_match_all": True,
                    }
                )
        _csv(csv_path, fieldnames, rows)
        _json(
            run_dir / "summary.json",
            {
                "status": "complete",
                "run_id": f"frozen_{split}",
                "evidence_grade": "empirical_shadow_agreement",
                "certificate_claim": False,
            },
        )
        _json(
            run_dir / "resolved_config.json",
            {
                "command": "empirical",
                "split": split,
                "ranks": list(reporter.RANKS),
                "competitor_k": reporter.EXPECTED_COMPETITOR_K,
                "coefficient_precision": 16,
                "basis_method": reporter.EXPECTED_BASIS,
                "codec": reporter.EXPECTED_CODEC,
            },
        )
        comparable: list[dict[str, object]] = []
        if validation_selection is not None:
            comparable = [
                {
                    "path": str(validation_selection),
                    "sha256": _sha(validation_selection),
                }
            ]
        _json(
            run_dir / "frozen_selection_provenance.json",
            {
                "schema": "rankbounds-token-certification-frozen-selection-link-v1",
                "run_id": f"frozen_{split}",
                "split": split,
                "mode": "empirical",
                "capture_set_manifest_sha256": self.capture_sha,
                "frozen_operating_point_sha256": _sha(self.frozen_path),
                "implementation_freeze_sha256": _sha(self.implementation_path),
                "test_configuration_changed": False,
                "integrity_revalidated_after_evaluation": True,
                "implementation_revalidated_after_evaluation": True,
                "training_sequence_count": 8,
                "evaluation_sequence_count": 4,
                "actual_rank_schedule": list(reporter.RANKS),
                "actual_competitor_k": reporter.EXPECTED_COMPETITOR_K,
                "actual_coefficient_precision_kind": reporter.EXPECTED_PRECISION,
                "actual_basis_method": reporter.EXPECTED_BASIS,
                "actual_codec": reporter.EXPECTED_CODEC,
                "basis_training_file_sha256": _sha(basis_path),
                "basis_sha256": basis["basis_sha256"],
                "comparable_validation_basis_records": comparable,
                "comparable_validation_basis_record_count": len(comparable),
            },
        )
        return csv_path

    def _write_assembly_manifest(self) -> None:
        inputs: list[dict[str, object]] = []
        for sequence_id, metadata in sorted(self.sequence_metadata.items()):
            split = (
                "training"
                if metadata["split"] == "train"
                else metadata["split"]
            )
            inputs.extend(
                [
                    {
                        "kind": "level0_trace",
                        "path": str(metadata["level0_path"]),
                        "coverage_path": str(metadata["coverage_path"]),
                        "manifest_path": str(metadata["manifest_path"]),
                        "identity": {"split": split},
                    },
                    {
                        "kind": "resource_manifest",
                        "path": str(metadata["manifest_path"]),
                        "identity": {"split": split},
                    },
                ]
            )
        inputs.extend(
            [
                {"kind": "backend_equivalence", "path": "fixture_callback.csv"},
                {"kind": "backend_equivalence", "path": "fixture_backend.csv"},
            ]
        )
        for split, path in (
            ("validation", self.validation_csv),
            ("test", self.test_csv),
        ):
            inputs.append(
                {
                    "kind": "grade_a_candidates",
                    "path": str(path),
                    "dataset_manifest_path": str(self.capture_path),
                    "trace_manifest_paths": [
                        str(metadata["manifest_path"])
                        for metadata in self.sequence_metadata.values()
                        if metadata["split"] == split
                    ],
                    "identity": {
                        "trace_sha256": self.capture_sha,
                        "split": split,
                    },
                }
            )
        self.assembly_manifest = (
            self.root / "config" / "main_result_assembly_inputs.json"
        )
        _json(
            self.assembly_manifest,
            {"schema": reporter.ASSEMBLY_SCHEMA, "inputs": inputs},
        )

    def _identity(
        self,
        *,
        split: str,
        grade: str,
        candidate: str,
        rank: int = 0,
        scope: str = reporter.EXPECTED_SCOPE,
        precision: str = reporter.EXPECTED_PRECISION,
        suffix_depth: int = 1,
        competitor_k: int = reporter.EXPECTED_COMPETITOR_K,
    ) -> dict[str, object]:
        return {
            "run_id": "main_assembled",
            "model_sha256": reporter.MODEL_SHA256,
            "trace_sha256": self.capture_sha,
            "split": split,
            "evidence_grade": grade,
            "candidate_source": candidate,
            "suffix_depth": suffix_depth,
            "approximation_scope": scope,
            "codec": reporter.EXPECTED_CODEC,
            "basis": reporter.EXPECTED_BASIS,
            "rank": rank,
            "coefficient_precision": precision,
            "competitor_k": competitor_k,
            "target_dtype": reporter.EXPECTED_TARGET_DTYPE,
        }

    @staticmethod
    def _row(
        schema: tuple[str, ...],
        identity: dict[str, object],
        metrics: dict[str, object],
    ) -> dict[str, object]:
        row = {column: "" for column in schema}
        row.update(identity)
        row.update(metrics)
        return row

    def _write_assembled_tables(self) -> None:
        tables_dir = self.run_dir / "tables"
        tables_dir.mkdir(parents=True)
        schemas = reporter.load_table_schemas(self.root)
        for name, schema in schemas.items():
            _csv(tables_dir / f"{name}.csv", list(schema), [])

        coverage_rows: list[dict[str, object]] = []
        for sequence_id, metadata in sorted(self.sequence_metadata.items()):
            split = (
                "training"
                if metadata["split"] == "train"
                else str(metadata["split"])
            )
            for position in range(8):
                identity = self._identity(
                    split=split,
                    grade="empirical_capture_backend_certificate",
                    candidate="not_applicable_level0_trace",
                    scope="level0_trace_validation",
                    precision="not_applicable",
                    suffix_depth=0,
                    competitor_k=0,
                )
                coverage_rows.append(
                    self._row(
                        schemas["trace_coverage"],
                        identity,
                        {
                            "sequence_id": sequence_id,
                            "prompt_domain": metadata["domain"],
                            "token_position": position,
                            "context_length": 40 + position,
                            "trace_schema": "fixture",
                            "arrays_present": "required",
                            "arrays_missing": "",
                            "raw_dtypes": "f32",
                            "backend_metadata_present": True,
                            "checksum_valid": True,
                            "model_hash_valid": True,
                            "shape_stride_valid": True,
                            "routing_semantics_valid": True,
                            "coverage_status": "complete",
                            "notes": "fixture Level0",
                        },
                    )
                )
        _csv(
            tables_dir / "trace_coverage.csv",
            list(schemas["trace_coverage"]),
            coverage_rows,
        )

        backend_rows = []
        for name in ("callback", "shared_q8"):
            identity = self._identity(
                split="training",
                grade="empirical_capture_backend_certificate",
                candidate="not_applicable_backend",
                scope="backend_equivalence",
                precision="not_applicable",
                suffix_depth=0,
                competitor_k=0,
            )
            backend_rows.append(
                self._row(
                    schemas["backend_equivalence"],
                    identity,
                    {
                        "sequence_id": "domain_train_00",
                        "token_position": "all_committed",
                        "backend_name": name,
                        "token_equal": True,
                        "max_abs_logit_diff": 0,
                        "equivalence_status": "pass",
                        "notes": "fixture Grade D",
                    },
                )
            )
        _csv(
            tables_dir / "backend_equivalence.csv",
            list(schemas["backend_equivalence"]),
            backend_rows,
        )

        candidate_rows: list[dict[str, object]] = []
        for split in reporter.SPLITS:
            for rank in reporter.RANKS:
                correct = self._correct_count(split, rank)
                identity = self._identity(
                    split=split,
                    grade="empirical_shadow_agreement",
                    candidate=reporter.EXPECTED_CANDIDATE_SOURCE,
                    rank=rank,
                )
                candidate_rows.append(
                    self._row(
                        schemas["candidate_agreement"],
                        identity,
                        {
                            "tokens_evaluated": 32,
                            "candidate_correct_count": correct,
                            "top_token_agreement": correct / 32,
                            "top2_containment": "",
                            "topk_containment": "",
                            "notes": "Grade A only",
                        },
                    )
                )
            oracle_identity = self._identity(
                split=split,
                grade="empirical_shadow_agreement",
                candidate="exact_target_oracle_control",
                rank=0,
                scope="oracle_candidate_only_no_shadow_deployment",
                precision="exact_target_logits",
                suffix_depth=0,
                competitor_k=0,
            )
            candidate_rows.append(
                self._row(
                    schemas["candidate_agreement"],
                    oracle_identity,
                    {
                        "tokens_evaluated": 32,
                        "candidate_correct_count": 32,
                        "top_token_agreement": 1,
                        "top2_containment": 1,
                        "topk_containment": 1,
                        "exact_margin_error_mean": 0,
                        "notes": "ORACLE-ONLY CONTROL",
                    },
                )
            )
        _csv(
            tables_dir / "candidate_agreement.csv",
            list(schemas["candidate_agreement"]),
            candidate_rows,
        )

    def _write_upstream_snapshots(self) -> None:
        trees = [
            {
                "root": str(self.root.parent / "upstream_one"),
                "tree_sha256": "1" * 64,
                "file_count": 10,
                "total_bytes": 100,
            },
            {
                "root": str(self.root.parent / "upstream_two"),
                "tree_sha256": "2" * 64,
                "file_count": 20,
                "total_bytes": 200,
            },
        ]
        self.before_path = self.root / "provenance" / "upstream_before.json"
        self.after_path = self.root / "provenance" / "upstream_after.json"
        _json(
            self.before_path,
            {
                "schema": "rankbounds_upstream_snapshot_v1",
                "label": "before",
                "trees": trees,
            },
        )
        _json(
            self.after_path,
            {
                "schema": "rankbounds_upstream_snapshot_v1",
                "label": "after",
                "trees": trees,
            },
        )

    def write_nominal_screen(self) -> tuple[Path, Path]:
        run_dir = self.root / "runs" / "corrected_nominal_screen"
        run_dir.mkdir()
        csv_path = run_dir / "nominal_vjp_oracle.csv"
        sequence_id = next(
            sequence_id
            for sequence_id, metadata in sorted(self.sequence_metadata.items())
            if metadata["split"] == "validation"
        )
        fieldnames = [
            "run_id",
            "model_sha",
            "trace_sha",
            "split",
            "evidence_grade",
            "candidate_source",
            "suffix_depth",
            "approximation_scope",
            "codec",
            "basis",
            "rank",
            "coefficient_precision",
            "competitor_K",
            "target_dtype",
            "sequence_id",
            "token_position",
            "candidate_token",
            "competitor_token",
            "nominal_bound",
            "nominal_tail_bound",
            "coefficient_contribution",
            "arithmetic_contribution",
            "backend_contribution",
            "actual_linearized_local_error",
            "sum_absolute_expert_local_error",
            "shadow_margin",
            "would_clear_shadow_margin",
            "vjp_target_contract",
            "authoritative_backend_vjp",
            "certificate_claim",
        ]
        rows = []
        for rank in (0, 2, 64):
            for position in (0, 1):
                rows.append(
                    {
                        "run_id": "corrected_nominal_screen",
                        "model_sha": reporter.MODEL_SHA256,
                        "trace_sha": self.sequence_metadata[sequence_id][
                            "manifest_sha"
                        ],
                        "split": "validation",
                        "evidence_grade": "nominal_vjp_oracle",
                        "candidate_source": reporter.EXPECTED_CANDIDATE_SOURCE,
                        "suffix_depth": 1,
                        "approximation_scope": reporter.EXPECTED_SCOPE,
                        "codec": reporter.EXPECTED_CODEC,
                        "basis": reporter.EXPECTED_BASIS,
                        "rank": rank,
                        "coefficient_precision": reporter.EXPECTED_PRECISION,
                        "competitor_K": 2,
                        "target_dtype": reporter.EXPECTED_TARGET_DTYPE,
                        "sequence_id": sequence_id,
                        "token_position": position,
                        "candidate_token": 100,
                        "competitor_token": 101,
                        "nominal_bound": 0.5,
                        "nominal_tail_bound": 0.45,
                        "coefficient_contribution": 0.03,
                        "arithmetic_contribution": 0.01,
                        "backend_contribution": 0.01,
                        "actual_linearized_local_error": 0.1,
                        "sum_absolute_expert_local_error": 0.2,
                        "shadow_margin": 0.1,
                        "would_clear_shadow_margin": False,
                        "vjp_target_contract": (
                            reporter.CONTINUOUS_FLOAT64_VJP_CONTRACT
                        ),
                        "authoritative_backend_vjp": False,
                        "certificate_claim": False,
                    }
                )
        _csv(csv_path, fieldnames, rows)
        _json(
            run_dir / "summary.json",
            {
                "status": "complete",
                "evidence_grade": "nominal_vjp_oracle",
                "certificate_claim": False,
                "vjp_target_contract": reporter.CONTINUOUS_FLOAT64_VJP_CONTRACT,
                "authoritative_backend_vjp": False,
                "nominal_local_error_definition": (
                    reporter.CORRECTED_NOMINAL_DEFINITION
                ),
            },
        )
        _json(
            run_dir / "resolved_config.json",
            {
                "command": "nominal",
                "split": "validation",
                "competitor_k": 2,
                "nominal_local_error_definition": (
                    reporter.CORRECTED_NOMINAL_DEFINITION
                ),
            },
        )
        return run_dir, csv_path

    def build(self, **overrides: object) -> dict[str, object]:
        arguments: dict[str, object] = {
            "assembled_run": self.run_dir,
            "validation_csv": self.validation_csv,
            "test_csv": self.test_csv,
            "capture_set": self.capture_path,
            "assembly_manifest": self.assembly_manifest,
            "frozen_operating_point": self.frozen_path,
            "implementation_freeze": self.implementation_path,
            "model_verification": (
                self.root / "provenance" / "model_verification.json"
            ),
            "upstream_before": self.before_path,
            "upstream_after": self.after_path,
            "post_upgrade_recertification": (
                self.root / "POST_UPGRADE_RECERTIFICATION.md"
            ),
        }
        arguments.update(overrides)
        return reporter.build_report(self.root, **arguments)


class BuildFinalResearchReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.fixture = FinalReportFixture(self.root)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_builds_blocked_report_without_opening_raw_test_payloads(self) -> None:
        test_part_dirs = [
            Path(metadata["manifest_path"]).parent
            for metadata in self.fixture.sequence_metadata.values()
            if metadata["split"] == "test"
        ]
        for part_dir in test_part_dirs:
            for name in reporter.MANDATORY_RAW_DECLARATIONS:
                self.assertFalse((part_dir / name).exists())
        protected = [
            self.fixture.validation_csv,
            self.fixture.test_csv,
            self.fixture.frozen_path,
            self.fixture.implementation_path,
            self.fixture.capture_path,
        ]
        before = {path: _sha(path) for path in protected}

        result = self.fixture.build()

        self.assertEqual(result["primary_verdict"], "SCIENTIFICALLY BLOCKED")
        self.assertEqual(result["grade_c_certificate_row_count"], 0)
        self.assertTrue(result["soundness_bookkeeping_row_created"])
        self.assertFalse(result["raw_test_tensor_or_logit_files_opened"])
        self.assertEqual(before, {path: _sha(path) for path in protected})
        for part_dir in test_part_dirs:
            for name in reporter.MANDATORY_RAW_DECLARATIONS:
                self.assertFalse((part_dir / name).exists())

        summary = json.loads((self.root / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["primary_verdict"], "SCIENTIFICALLY BLOCKED")
        self.assertEqual(len(summary["report_questions"]), 24)
        self.assertEqual(
            summary["candidate_results"]["test"]["curves"]["64"][
                "top_token_agreement"
            ],
            30 / 32,
        )
        self.assertEqual(
            summary["scope_contract"]["candidate_label"],
            "final-selected-expert-down-only",
        )
        self.assertFalse(summary["scope_contract"]["whole_shadow_result"])
        self.assertEqual(
            summary["scope_contract"]["coefficient_precision_kind"],
            "int16_row_scaled",
        )
        self.assertFalse(summary["scope_contract"]["ieee_float16"])
        for question_number in (2, 3, 4, 5, 6, 7, 8, 10, 19, 20, 21, 22):
            answer = summary["report_questions"][question_number - 1]
            self.assertEqual(answer["status"], "unavailable")
            self.assertIsNone(answer["value"])
        self.assertEqual(
            summary["soundness_bookkeeping"]["certificates_issued"], 0
        )
        self.assertEqual(summary["soundness_bookkeeping"]["false_issued"], 0)
        self.assertIsNone(
            summary["soundness_bookkeeping"]["false_certificate_count"]
        )
        self.assertIsNone(
            summary["soundness_bookkeeping"]["false_certificate_rate"]
        )

        report = (self.root / "REPORT.md").read_text(encoding="utf-8")
        self.assertEqual(
            len(re.findall(r"^### (?:[1-9]|1[0-9]|2[0-4])\.", report, re.MULTILINE)),
            24,
        )
        self.assertIn("final-selected-expert-down-only", report)
        self.assertIn("not a whole-model or whole-shadow", report)
        self.assertIn("`int16_row_scaled`", report)
        self.assertIn("not IEEE float16", report)
        self.assertIn("unavailable—not zero", report)
        self.assertEqual(report.rstrip().splitlines()[-1], "**SCIENTIFICALLY BLOCKED**")

        audit_path = self.fixture.run_dir / "tables" / "soundness_audit.csv"
        audit = list(csv.DictReader(audit_path.open(encoding="utf-8", newline="")))
        self.assertEqual(len(audit), 1)
        row = audit[0]
        self.assertEqual(
            row["check_name"], "no_grade_c_certificates_issued_bookkeeping"
        )
        self.assertEqual(row["checks_executed"], "0")
        self.assertEqual(row["failures"], "0")
        self.assertEqual(row["false_certificate_count"], "")
        self.assertIn("false_certificate_rate are unavailable, not 0", row["notes"])
        self.assertIn("not a rigorous success-rate", row["notes"])

    def test_refuses_aggregate_disagreement_before_writing_outputs(self) -> None:
        path = self.fixture.run_dir / "tables" / "candidate_agreement.csv"
        rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
        fieldnames = list(rows[0])
        deployable = next(
            row
            for row in rows
            if row["candidate_source"] == reporter.EXPECTED_CANDIDATE_SOURCE
            and row["split"] == "test"
            and row["rank"] == "64"
        )
        deployable["top_token_agreement"] = "0.5"
        _csv(path, fieldnames, rows)
        with self.assertRaisesRegex(
            reporter.FinalResearchReportError,
            "disagrees with frozen CSV",
        ):
            self.fixture.build()
        self.assertFalse((self.root / "REPORT.md").exists())
        audit = list(
            csv.DictReader(
                (
                    self.fixture.run_dir / "tables" / "soundness_audit.csv"
                ).open(encoding="utf-8", newline="")
            )
        )
        self.assertEqual(audit, [])

    def test_rejects_float16_mislabel(self) -> None:
        path = self.fixture.test_csv
        rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
        fieldnames = list(rows[0])
        rows[0]["coefficient_precision"] = "float16"
        _csv(path, fieldnames, rows)
        with self.assertRaisesRegex(
            reporter.FinalResearchReportError,
            "candidate row identity mismatch",
        ):
            self.fixture.build()
        self.assertFalse((self.root / "summary.json").exists())

    def test_rebuild_is_idempotent_and_does_not_duplicate_bookkeeping(self) -> None:
        self.fixture.build()
        with self.assertRaisesRegex(
            reporter.FinalResearchReportError,
            "already exist",
        ):
            self.fixture.build()
        result = self.fixture.build(force=True)
        self.assertFalse(result["soundness_bookkeeping_row_created"])
        audit = list(
            csv.DictReader(
                (
                    self.fixture.run_dir / "tables" / "soundness_audit.csv"
                ).open(encoding="utf-8", newline="")
            )
        )
        self.assertEqual(len(audit), 1)

    def test_accepts_corrected_top2_nominal_as_screening_only(self) -> None:
        nominal_run, nominal_csv = self.fixture.write_nominal_screen()
        self.fixture.build(
            nominal_run_dir=nominal_run,
            nominal_csv=nominal_csv,
        )
        summary = json.loads((self.root / "summary.json").read_text(encoding="utf-8"))
        nominal = summary["nominal_diagnostics"]
        self.assertEqual(nominal["status"], "available_screening_nominal_only")
        self.assertTrue(nominal["screening_only"])
        self.assertFalse(nominal["frozen_full_k32_operating_point"])
        self.assertEqual(nominal["competitor_k"], 2)
        self.assertEqual(
            nominal["vjp_target_contract"],
            reporter.CONTINUOUS_FLOAT64_VJP_CONTRACT,
        )
        self.assertEqual(
            summary["separate_verdicts"]["token_directed_rank_geometry"],
            "INEFFECTIVE",
        )
        self.assertIn(
            "activation-PCA, final-down-only",
            summary["verdict_scope_notes"]["token_directed_rank_geometry"],
        )
        report = (self.root / "REPORT.md").read_text(encoding="utf-8")
        self.assertIn("screening", report.lower())
        self.assertIn(
            "nominal-versus-rigorous gap is unavailable", report
        )
        self.assertIn("mean nominal-bound/local-linearized-error ratio is 5.000x", report)
        self.assertIn("0/2 tokens clear both K=2 inequalities", report)
        self.assertEqual(
            summary["report_questions"][9]["value"][
                "dominant_nominal_component"
            ],
            "nominal_tail_bound",
        )
        self.assertEqual(
            summary["report_questions"][7]["value"]["rank64"][
                "all_competitors_clear_token_count"
            ],
            0,
        )
        self.assertEqual(
            summary["report_questions"][22]["status"],
            "unavailable",
        )
        self.assertIn(
            "stop rule therefore precluded a codebook",
            summary["report_questions"][22]["reason"],
        )
        self.assertEqual(
            summary["evidence_inventory"]["table_inventory"][
                "nominal_oracle_vs_rigorous"
            ]["status"],
            "unavailable",
        )
        limitations = (self.root / "LIMITATIONS.md").read_text(encoding="utf-8")
        self.assertIn("rigorous Grade-C bound tightness", limitations)


if __name__ == "__main__":
    unittest.main()
