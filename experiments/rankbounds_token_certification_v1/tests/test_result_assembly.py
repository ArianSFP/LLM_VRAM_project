from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = EXPERIMENT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import reporting_fallback as fallback
import result_assembly as assembly


MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
TRACE_SHA = "1" * 64


class ResultAssemblyTests(unittest.TestCase):
    def setUp(self) -> None:
        scratch = EXPERIMENT_ROOT / "tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        self._temporary = tempfile.TemporaryDirectory(
            prefix="result_assembly_", dir=scratch
        )
        self.work_dir = Path(self._temporary.name) / "work"
        (self.work_dir / "src").mkdir(parents=True)
        (self.work_dir / "config").mkdir()
        shutil.copyfile(
            EXPERIMENT_ROOT / "src" / "reporting_schema.mjs",
            self.work_dir / "src" / "reporting_schema.mjs",
        )
        self.schemas = fallback.load_table_schemas(self.work_dir)
        self.run_id = "assembly-unit-run"
        self.run_dir = self.work_dir / "runs" / self.run_id
        (self.run_dir / "tables").mkdir(parents=True)
        (self.run_dir / "resolved_config.json").write_text(
            json.dumps(
                {
                    "schema_version": fallback.SCHEMA_VERSION,
                    "run_id": self.run_id,
                }
            ),
            encoding="utf-8",
        )
        for table, columns in self.schemas.items():
            self._write_main(table, [])
        self.assembler = assembly.ResultAssembler(self.work_dir, self.run_dir)

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def _write_main(self, table: str, rows: list[dict[str, object]]) -> None:
        output = io.StringIO(newline="")
        writer = csv.DictWriter(
            output, fieldnames=self.schemas[table], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
        (self.run_dir / "tables" / f"{table}.csv").write_text(
            output.getvalue(), encoding="utf-8", newline=""
        )

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        output = io.StringIO(newline="")
        writer = csv.DictWriter(
            output, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
        path.write_text(output.getvalue(), encoding="utf-8", newline="")

    def _write_manifest(self, inputs: list[dict[str, object]], name: str = "inputs.json") -> Path:
        path = self.work_dir / "config" / name
        path.write_text(
            json.dumps({"schema": assembly.ASSEMBLY_SCHEMA, "inputs": inputs}),
            encoding="utf-8",
        )
        return path

    @staticmethod
    def _stage_identity(**overrides: object) -> dict[str, object]:
        identity: dict[str, object] = {
            "run_id": "narrow-stage-run",
            "model_sha": MODEL_SHA,
            "trace_sha": TRACE_SHA,
            "split": "validation",
            "evidence_grade": "empirical_shadow_agreement",
            "candidate_source": "q8fp2_progressive_rank_shadow",
            "suffix_depth": 1,
            "approximation_scope": "final_selected_expert_down_only",
            "codec": "high2_centered",
            "basis": "activation_pca",
            "rank": 0,
            "coefficient_precision": 16,
            "competitor_K": 32,
            "target_dtype": "authoritative_q8_backend_f32_output",
        }
        identity.update(overrides)
        return identity

    def _write_label_manifest(
        self, sequence_id: str, directory_name: str
    ) -> tuple[Path, str, str]:
        directory = self.work_dir / directory_name
        directory.mkdir()
        declarations = []
        for name, payload in (
            ("tensors.jsonl", f'{{"sequence_id":"{sequence_id}"}}\n'.encode()),
            ("tensors.bin", f"tensor-{sequence_id}".encode()),
            ("final_logits.jsonl", b'{"token_position":0}\n'),
            ("final_logits.f32", f"logits-{sequence_id}".encode()),
        ):
            path = directory / name
            path.write_bytes(payload)
            declarations.append(
                {
                    "path": name,
                    "bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            )
        manifest = {
            "format": "llama-ranktrace-raw-v1",
            "sequence_id": sequence_id,
            "final_logits_written": True,
            "raw_files": declarations,
        }
        path = directory / "manifest.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return (
            path,
            hashlib.sha256(path.read_bytes()).hexdigest(),
            next(
                item["sha256"]
                for item in declarations
                if item["path"] == "tensors.bin"
            ),
        )

    def test_grade_a_alias_normalization_bootstrap_and_oracle_control(self) -> None:
        stage = self.work_dir / "grade_a.csv"
        math_manifest, math_sha, _ = self._write_label_manifest(
            "math_val_01", "math_trace"
        )
        code_manifest, code_sha, _ = self._write_label_manifest(
            "code_val_01", "code_trace"
        )
        trace_by_sequence = {
            "math_val_01": math_sha,
            "code_val_01": code_sha,
        }
        combined_sha = hashlib.sha256(
            "\n".join(sorted(trace_by_sequence.values())).encode("ascii")
        ).hexdigest()
        rows = []
        observations = [
            ("math_val_01", 0, 10, 10, 11, True, 0.5, 0.4),
            ("math_val_01", 1, 20, 21, 20, False, 0.2, 0.1),
            ("code_val_01", 0, 30, 30, 31, True, 1.0, 0.8),
        ]
        for rank in (0, 2):
            for sequence, position, target, candidate, second, correct, exact, shadow in observations:
                rows.append(
                    {
                        **self._stage_identity(
                            rank=rank, trace_sha=trace_by_sequence[sequence]
                        ),
                        "sequence_id": sequence,
                        "token_position": position,
                        "prompt_domain": (
                            "mathematical_reasoning"
                            if sequence.startswith("math")
                            else "code"
                        ),
                        "exact_target_token": target,
                        "shadow_candidate": candidate,
                        "candidate_correct": correct,
                        "shadow_top2_competitor": second,
                        "shadow_top2_margin": shadow,
                        "exact_top1_top2_margin": exact,
                        "target_in_shadow_top32": True,
                        "exact_candidate_margin_at_worst_error": exact + 0.1,
                        "shadow_candidate_margin_at_worst_error": shadow + 0.1,
                    }
                )
        self._write_csv(stage, rows)
        manifest = self._write_manifest(
            [
                {
                    "kind": "grade_a_candidates",
                    "path": str(stage),
                    "trace_manifest_paths": [
                        str(math_manifest),
                        str(code_manifest),
                    ],
                    "identity": {"trace_sha256": combined_sha},
                }
            ]
        )

        assembled = self.assembler.assemble_manifest(manifest)

        self.assertFalse(set(assembled) & fallback.CERTIFICATE_TABLES)
        candidate_rows = assembled["candidate_agreement"]
        shadow_rows = [
            row
            for row in candidate_rows
            if row["candidate_source"] != "exact_target_oracle_control"
        ]
        oracle_rows = [
            row
            for row in candidate_rows
            if row["candidate_source"] == "exact_target_oracle_control"
        ]
        self.assertEqual(len(shadow_rows), 2)
        self.assertEqual(len(oracle_rows), 1)
        self.assertEqual(shadow_rows[0]["run_id"], self.run_id)
        self.assertEqual(shadow_rows[0]["model_sha256"], MODEL_SHA)
        self.assertEqual(shadow_rows[0]["trace_sha256"], combined_sha)
        self.assertEqual(shadow_rows[0]["competitor_k"], "32")
        self.assertEqual(
            shadow_rows[0]["coefficient_precision"], "int16_row_scaled"
        )
        self.assertEqual(shadow_rows[0]["tokens_evaluated"], "3")
        self.assertEqual(shadow_rows[0]["candidate_correct_count"], "2")
        self.assertEqual(shadow_rows[0]["topk_containment"], "1")
        self.assertIn(math_sha, shadow_rows[0]["notes"])
        self.assertIn(code_sha, shadow_rows[0]["notes"])
        self.assertIn("ORACLE-ONLY CONTROL", oracle_rows[0]["notes"])
        self.assertEqual(oracle_rows[0]["tokens_evaluated"], "3")
        self.assertEqual(oracle_rows[0]["top_token_agreement"], "1")

        ci_rows = assembled["confidence_intervals"]
        shadow_ci = [
            row
            for row in ci_rows
            if row["metric"] == "top_token_agreement"
            and row["candidate_source"] != "exact_target_oracle_control"
        ]
        self.assertEqual(len(shadow_ci), 2)
        for row in shadow_ci:
            self.assertEqual(row["bootstrap_replicates"], "2000")
            self.assertEqual(row["bootstrap_seed"], "20260730")
            self.assertEqual(row["cluster_unit"], "whole_sequence_id")
            self.assertEqual(row["sequence_count"], "2")
            self.assertEqual(row["interval_grade"], "screening_level_few_sequences")

    def test_clustered_bootstrap_is_deterministic_and_clustered(self) -> None:
        sequence_ids = ["a", "a", "a", "b"]
        outcomes = [1, 1, 1, 0]
        first = assembly.clustered_bootstrap_rate(sequence_ids, outcomes)
        second = assembly.clustered_bootstrap_rate(sequence_ids, outcomes)
        self.assertEqual(first, second)
        self.assertEqual(first["point_estimate"], 0.75)
        self.assertEqual(first["sequence_count"], 2)
        self.assertEqual(first["token_count"], 4)
        # Whole-cluster sampling can select only sequence b, giving a zero
        # endpoint; a token-i.i.d. implementation would have a different law.
        self.assertEqual(first["ci_lower_95"], 0.0)
        self.assertEqual(first["ci_upper_95"], 1.0)

    def test_grade_b_only_populates_nominal_table(self) -> None:
        stage = self.work_dir / "grade_b.csv"
        trace_manifest, trace_sha, _ = self._write_label_manifest(
            "math_val_01", "grade_b_trace"
        )
        row = {
            **self._stage_identity(
                evidence_grade="nominal_vjp_oracle",
                candidate_source="q8fp2_progressive_rank_shadow",
                rank=4,
                competitor_K=2,
                trace_sha=trace_sha,
            ),
            "sequence_id": "math_val_01",
            "token_position": 0,
            "candidate_token": 10,
            "competitor_token": 11,
            "nominal_bound": 0.2,
            "actual_linearized_local_error": 0.01,
            "actual_whole_suffix_margin_error": 0.03,
            "shadow_margin": 0.5,
            "would_clear_shadow_margin": True,
        }
        self._write_csv(stage, [row])
        manifest = self._write_manifest(
            [
                {
                    "kind": "grade_b_nominal",
                    "path": str(stage),
                    "trace_manifest_paths": [str(trace_manifest)],
                }
            ]
        )

        assembled = self.assembler.assemble_manifest(manifest)

        self.assertEqual(set(assembled), {"nominal_oracle_vs_rigorous"})
        normalized = assembled["nominal_oracle_vs_rigorous"][0]
        self.assertEqual(normalized["model_sha256"], MODEL_SHA)
        self.assertEqual(normalized["competitor_k"], "2")
        self.assertEqual(normalized["nominal_oracle_bound"], "0.20000000000000001")
        self.assertEqual(normalized["rigorous_bound"], "")
        self.assertEqual(normalized["rigorous_positive"], "")
        self.assertEqual(normalized["nominal_positive"], "true")

    def _write_capture_fixture(self) -> tuple[Path, Path, Path]:
        trace_dir = self.work_dir / "trace_fixture"
        trace_dir.mkdir()
        raw_entries = []
        for name, payload in (
            ("tensors.bin", b"tensor payload"),
            ("tensors.jsonl", b"{}\n"),
            ("final_logits.f32", b"logits"),
            ("final_logits.jsonl", b"{}\n"),
        ):
            path = trace_dir / name
            path.write_bytes(payload)
            raw_entries.append(
                {
                    "path": name,
                    "bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            )
        manifest = {
            "format": "llama-ranktrace-raw-v1",
            "observed_model_sha256": MODEL_SHA,
            "model_sha256_verified_by_tool": True,
            "sequence_id": "math_val_01",
            "prompt_domain": "mathematical_reasoning",
            "prompt_token_ids": [1, 2, 3],
            "committed_token_count": 1,
            "llama_cpp_commit": "0e4a036",
            "backend": {"cpu_only": True},
            "execution": {"teacher_forced": True},
            "raw_files": raw_entries,
            "elapsed_committed_seconds": 2.5,
            "resource_start": {
                "process_working_set_bytes": 10,
                "process_private_commit_bytes": 5,
            },
            "resource_end": {
                "process_working_set_bytes": 20,
                "process_private_commit_bytes": 8,
            },
            "resource_deltas": {
                "process_page_faults": 3,
                "process_io_read_operations": 4,
                "process_io_write_operations": 5,
                "process_io_read_bytes": 100,
                "process_io_write_bytes": 200,
            },
            "process_peak_working_set_bytes": 30,
            "queue": {"peak_bytes": 7},
        }
        manifest_path = trace_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        tensor_sha = raw_entries[0]["sha256"]
        validation = {
            "schema": "rankbounds-token-certification-level0-validation-v1",
            "status": "pass",
            "certification_claim": "none_level0_trace_validation_only",
            "soundness_failures": 0,
            "model_sha256": MODEL_SHA,
            "sequence_id": "math_val_01",
            "prompt_domain": "mathematical_reasoning",
            "committed_tokens": 1,
            "full_logits_records": 1,
            "payload_checksums_verified": len(assembly.REQUIRED_LEVEL0_SEMANTICS),
            "raw_file_checksums_verified": {"tensors.bin": tensor_sha},
        }
        validation["trace_manifest_sha256"] = hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest()
        validation_path = trace_dir / "level0_validation.json"
        validation_path.write_text(json.dumps(validation), encoding="utf-8")
        coverage_path = trace_dir / "trace_coverage.csv"
        coverage = [
            {
                "tensor_name": f"tensor_{index}",
                "semantic_role": "diagnostic",
                "semantic": semantic,
                "dtype": "f32",
                "shape": "1",
                "committed_tokens": 1,
                "records_observed": 1,
                "coverage_complete": True,
            }
            for index, semantic in enumerate(
                sorted(assembly.REQUIRED_LEVEL0_SEMANTICS)
            )
        ]
        self._write_csv(coverage_path, coverage)
        return validation_path, coverage_path, manifest_path

    def test_level0_and_resource_manifest_are_validated_and_normalized(self) -> None:
        validation, coverage, capture_manifest = self._write_capture_fixture()
        manifest = self._write_manifest(
            [
                {
                    "kind": "level0_trace",
                    "path": str(validation),
                    "coverage_path": str(coverage),
                    "manifest_path": str(capture_manifest),
                },
                {"kind": "resource_manifest", "path": str(capture_manifest)},
            ]
        )

        assembled = self.assembler.assemble_manifest(manifest)

        self.assertEqual(
            set(assembled),
            {"trace_coverage", "resource_usage", "nvme_io", "memory_footprint"},
        )
        coverage_row = assembled["trace_coverage"][0]
        self.assertEqual(coverage_row["coverage_status"], "complete")
        self.assertEqual(coverage_row["checksum_valid"], "true")
        self.assertEqual(coverage_row["arrays_missing"], "")
        self.assertEqual(coverage_row["context_length"], "3")
        resource = assembled["resource_usage"][0]
        self.assertEqual(resource["wall_time_ms"], "2500")
        self.assertEqual(
            resource["stage"], "teacher_forced_committed_decode_only"
        )
        self.assertEqual(resource["read_bytes"], "100")
        self.assertEqual(
            resource["timing_label"], "low_memory_nvme_experiment_timing"
        )
        nvme = assembled["nvme_io"][0]
        self.assertEqual(nvme["logical_read_bytes"], "100")
        self.assertEqual(nvme["observed_read_bytes"], "")
        self.assertEqual(nvme["elapsed_ms"], "")
        self.assertEqual(
            nvme["stage"], "teacher_forced_capture_process_lifetime_io"
        )
        memory = assembled["memory_footprint"][0]
        self.assertEqual(memory["gpu_allocated_bytes"], "0")
        self.assertEqual(memory["mapped_model_bytes"], "")

    def test_callback_equivalence_hashes_are_checked(self) -> None:
        callback_dir = self.work_dir / "callback"
        enabled_dir = callback_dir / "callback_enabled"
        disabled_dir = callback_dir / "callback_disabled"
        enabled_dir.mkdir(parents=True)
        disabled_dir.mkdir()
        manifests = {}
        for label, directory in (("left", disabled_dir), ("right", enabled_dir)):
            raw = directory / "tensors.bin"
            raw.write_bytes(label.encode("ascii"))
            manifest = {
                "observed_model_sha256": MODEL_SHA,
                "sequence_id": "prose_train_01",
                "llama_cpp_commit": "0e4a036",
                "raw_files": [
                    {
                        "path": "tensors.bin",
                        "bytes": len(label.encode("ascii")),
                        "sha256": hashlib.sha256(label.encode("ascii")).hexdigest(),
                    }
                ],
            }
            path = directory / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            manifests[label] = hashlib.sha256(path.read_bytes()).hexdigest()
        source = callback_dir / "backend_equivalence.csv"
        self._write_csv(
            source,
            [
                {
                    "schema": "rankbounds-token-certification-callback-equivalence-v1",
                    "status": "pass",
                    "evidence_grade": "empirical_capture_backend_certificate",
                    "left_manifest_sha256": manifests["left"],
                    "right_manifest_sha256": manifests["right"],
                    "sequence_id": "prose_train_01",
                    "values_compared": 100,
                    "committed_token_ids_match": True,
                    "exact_byte_match": True,
                    "max_abs_difference": 0,
                    "false_equivalence_claim": False,
                }
            ],
        )
        manifest = self._write_manifest(
            [{"kind": "backend_equivalence", "path": str(source)}]
        )

        assembled = self.assembler.assemble_manifest(manifest)

        row = assembled["backend_equivalence"][0]
        self.assertEqual(row["split"], "training")
        self.assertEqual(row["equivalence_status"], "pass_exact_byte_match")
        self.assertEqual(row["max_abs_logit_diff"], "0")
        self.assertIn("no analytical universality", row["notes"])

    def test_controlled_soundness_and_empty_failures_do_not_infer_zero(self) -> None:
        soundness = self.work_dir / "controlled.json"
        soundness.write_text(
            json.dumps(
                {
                    "check_name": "controlled_false_certificate_rejection",
                    "checks_executed": 8,
                    "failures": 0,
                    "status": "pass",
                }
            ),
            encoding="utf-8",
        )
        failures = self.work_dir / "empty_failures.csv"
        failures.write_text("", encoding="utf-8")
        identity = {
            "model_sha256": MODEL_SHA,
            "split": "controlled",
        }
        manifest = self._write_manifest(
            [
                {
                    "kind": "controlled_soundness",
                    "path": str(soundness),
                    "identity": identity,
                },
                {
                    "kind": "failures",
                    "path": str(failures),
                    "identity": {
                        **identity,
                        "trace_sha256": "2" * 64,
                    },
                },
            ]
        )

        assembled = self.assembler.assemble_manifest(manifest)

        audit = assembled["soundness_audit"][0]
        self.assertEqual(audit["audit_scope"], "controlled_tests")
        self.assertEqual(audit["checks_executed"], "8")
        self.assertEqual(audit["failures"], "0")
        self.assertEqual(audit["false_certificate_count"], "")
        self.assertIn("no genuine-run", audit["notes"])
        self.assertEqual(assembled["failure_reproductions"], [])

    def test_atomic_write_changes_only_supplied_noncertificate_tables(self) -> None:
        stage = self.work_dir / "grade_b_write.csv"
        trace_manifest, trace_sha, _ = self._write_label_manifest(
            "math_val_01", "grade_b_write_trace"
        )
        self._write_csv(
            stage,
            [
                {
                    **self._stage_identity(
                        evidence_grade="nominal_vjp_oracle",
                        competitor_K=2,
                        trace_sha=trace_sha,
                    ),
                    "sequence_id": "math_val_01",
                    "token_position": 0,
                    "candidate_token": 1,
                    "competitor_token": 2,
                    "nominal_bound": 1,
                    "shadow_margin": 2,
                    "would_clear_shadow_margin": True,
                }
            ],
        )
        manifest = self._write_manifest(
            [
                {
                    "kind": "grade_b_nominal",
                    "path": str(stage),
                    "trace_manifest_paths": [str(trace_manifest)],
                }
            ]
        )
        assembled = self.assembler.assemble_manifest(manifest)
        untouched = {
            table: (self.run_dir / "tables" / f"{table}.csv").read_bytes()
            for table in self.schemas
            if table != "nominal_oracle_vs_rigorous"
        }

        result = self.assembler.write(assembled, mode="replace")

        self.assertEqual(
            result["updated_tables"], {"nominal_oracle_vs_rigorous": 1}
        )
        self.assertEqual(result["certificate_tables_updated"], [])
        with (self.run_dir / "tables" / "nominal_oracle_vs_rigorous.csv").open(
            "r", encoding="utf-8", newline=""
        ) as handle:
            reader = csv.reader(handle)
            self.assertEqual(next(reader), list(self.schemas["nominal_oracle_vs_rigorous"]))
            self.assertEqual(len(list(reader)), 1)
        for table, prior in untouched.items():
            self.assertEqual(
                (self.run_dir / "tables" / f"{table}.csv").read_bytes(),
                prior,
                table,
            )

    def test_invalid_grade_and_unsafe_kind_fail_before_write(self) -> None:
        stage = self.work_dir / "bad.csv"
        trace_manifest, trace_sha, _ = self._write_label_manifest(
            "math_val_01", "bad_trace"
        )
        self._write_csv(
            stage,
            [
                {
                    **self._stage_identity(
                        evidence_grade="rigorous_suffix_certificate",
                        trace_sha=trace_sha,
                    ),
                    "sequence_id": "math_val_01",
                    "token_position": 0,
                    "exact_target_token": 1,
                    "shadow_candidate": 1,
                    "candidate_correct": True,
                }
            ],
        )
        manifest = self._write_manifest(
            [
                {
                    "kind": "grade_a_candidates",
                    "path": str(stage),
                    "trace_manifest_paths": [str(trace_manifest)],
                }
            ]
        )
        before = {
            table: (self.run_dir / "tables" / f"{table}.csv").read_bytes()
            for table in self.schemas
        }

        with self.assertRaisesRegex(assembly.AssemblyError, "non-grade-A"):
            self.assembler.assemble_manifest(manifest)

        for table, prior in before.items():
            self.assertEqual(
                (self.run_dir / "tables" / f"{table}.csv").read_bytes(), prior
            )

    def test_tensors_only_digest_cannot_bind_grade_a_labels(self) -> None:
        stage = self.work_dir / "payload_only.csv"
        trace_manifest, _, tensors_sha = self._write_label_manifest(
            "math_val_01", "payload_only_trace"
        )
        self._write_csv(
            stage,
            [
                {
                    **self._stage_identity(trace_sha=tensors_sha),
                    "sequence_id": "math_val_01",
                    "token_position": 0,
                    "exact_target_token": 1,
                    "shadow_candidate": 1,
                    "candidate_correct": True,
                }
            ],
        )
        manifest = self._write_manifest(
            [
                {
                    "kind": "grade_a_candidates",
                    "path": str(stage),
                    "trace_manifest_paths": [str(trace_manifest)],
                }
            ]
        )

        with self.assertRaisesRegex(
            assembly.AssemblyError, "tensors.bin-only digest"
        ):
            self.assembler.assemble_manifest(manifest)


if __name__ == "__main__":
    unittest.main()
