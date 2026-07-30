from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = EXPERIMENT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import reporting_fallback as fallback


class ReportingFallbackTests(unittest.TestCase):
    def setUp(self) -> None:
        scratch_parent = EXPERIMENT_ROOT / "tmp"
        scratch_parent.mkdir(parents=True, exist_ok=True)
        self._temporary = tempfile.TemporaryDirectory(
            prefix="reporting_fallback_",
            dir=scratch_parent,
        )
        self.work_dir = Path(self._temporary.name) / "work"
        (self.work_dir / "src").mkdir(parents=True)
        shutil.copyfile(
            EXPERIMENT_ROOT / "src" / "reporting_schema.mjs",
            self.work_dir / "src" / "reporting_schema.mjs",
        )
        self.schemas = fallback.load_table_schemas(self.work_dir)
        self.run_id = "fallback-unit-run"
        self.run_dir = self.work_dir / "runs" / self.run_id
        (self.run_dir / "tables").mkdir(parents=True)
        (self.run_dir / "checkpoints").mkdir()
        self.config = {
            "schema_version": fallback.SCHEMA_VERSION,
            "run_id": self.run_id,
            "config": {"seed": 42, "ranks": [0, 2, 4, 8]},
        }
        (self.run_dir / "resolved_config.json").write_text(
            fallback.canonical_json(self.config),
            encoding="utf-8",
        )
        for name, columns in self.schemas.items():
            self._write_csv(name, columns, [])

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def _write_csv(
        self,
        table_name: str,
        columns: tuple[str, ...] | list[str],
        rows: list[dict[str, object]],
    ) -> None:
        output = io.StringIO(newline="")
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([row.get(column, "") for column in columns])
        (self.run_dir / "tables" / f"{table_name}.csv").write_text(
            output.getvalue(),
            encoding="utf-8",
            newline="",
        )

    def _identity(self, **overrides: object) -> dict[str, object]:
        row: dict[str, object] = {
            "run_id": self.run_id,
            "model_sha256": "a" * 64,
            "trace_sha256": "b" * 64,
            "split": "test",
            "evidence_grade": "rigorous_suffix_certificate",
            "candidate_source": "base_only_shadow",
            "suffix_depth": 1,
            "approximation_scope": "final_down_only",
            "codec": "q8fp2",
            "basis": "activation_pca",
            "rank": 8,
            "coefficient_precision": "float16",
            "competitor_k": 16,
            "target_dtype": "q8_0",
        }
        row.update(overrides)
        return row

    def _write_checkpoint(
        self,
        sequence: int,
        stage: str,
        state: object,
        input_sha256: str,
        previous_checkpoint_sha256: str | None,
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema_version": fallback.SCHEMA_VERSION,
            "run_id": self.run_id,
            "sequence": sequence,
            "stage": stage,
            "resolved_config_sha256": fallback.sha256_canonical(self.config),
            "input_sha256": input_sha256,
            "previous_checkpoint_sha256": previous_checkpoint_sha256,
            "state": state,
            "state_sha256": fallback.sha256_canonical(state),
        }
        checkpoint = {
            **payload,
            "checkpoint_sha256": fallback.sha256_canonical(payload),
        }
        name = f"{sequence:06d}-{stage}.json"
        (self.run_dir / "checkpoints" / name).write_text(
            fallback.canonical_json(checkpoint),
            encoding="utf-8",
        )
        return checkpoint

    def test_exact_versioned_schema_has_all_36_headers(self) -> None:
        self.assertEqual(tuple(self.schemas), fallback.REQUIRED_TABLE_NAMES)
        self.assertEqual(len(self.schemas), 36)
        for columns in self.schemas.values():
            self.assertEqual(
                tuple(columns[: len(fallback.ROW_IDENTITY_COLUMNS)]),
                fallback.ROW_IDENTITY_COLUMNS,
            )
            self.assertEqual(len(columns), len(set(columns)))

    def test_canonical_hash_matches_existing_javascript_provenance(self) -> None:
        known_run = (
            EXPERIMENT_ROOT
            / "runs"
            / "20260730T124800Z_token_certification_pilot"
        )
        known_config = fallback.read_json(known_run / "resolved_config.json")
        known_provenance = fallback.read_json(known_run / "provenance.json")
        self.assertEqual(
            fallback.sha256_canonical(known_config),
            known_provenance["resolved_config_sha256"],
        )

    def test_empty_report_keeps_every_missing_metric_unavailable(self) -> None:
        summary = fallback.generate_run_report(self.work_dir, self.run_id)
        self.assertEqual(summary["data_availability"], "no_measurement_rows")
        for metric in summary["primary_metrics"].values():
            self.assertEqual(metric["status"], "unavailable")
            self.assertNotIn("value", metric)
        self.assertNotIn(
            ": 0 (",
            (self.run_dir / "REPORT.md").read_text(encoding="utf-8"),
        )

    def test_report_preserves_rows_without_cross_configuration_pooling(self) -> None:
        candidate_row = {
            **self._identity(evidence_grade="empirical_shadow_agreement"),
            "tokens_evaluated": 4,
            "candidate_correct_count": 3,
            "top_token_agreement": 0.75,
        }
        self._write_csv(
            "candidate_agreement",
            self.schemas["candidate_agreement"],
            [candidate_row],
        )
        summary = fallback.generate_run_report(self.work_dir, self.run_id)
        candidate = summary["primary_metrics"]["candidate_agreement_by_rank"]
        self.assertEqual(candidate["status"], "available_as_reported_rows")
        self.assertEqual(candidate["aggregation"], "none")
        self.assertEqual(candidate["rows"][0]["top_token_agreement"], "0.75")
        self.assertEqual(
            summary["primary_metrics"]["rigorous_certification_by_rank"]["status"],
            "unavailable",
        )
        self.assertEqual(
            summary["primary_metrics"]["false_certificate_count"]["status"],
            "unavailable",
        )

    def test_explicit_audited_zero_is_distinct_from_missing_evidence(self) -> None:
        audit_row = {
            **self._identity(),
            "check_name": "false_token_certificate",
            "audit_scope": "run",
            "status": "pass",
            "false_certificate_count": 0,
        }
        self._write_csv(
            "soundness_audit",
            self.schemas["soundness_audit"],
            [audit_row],
        )
        summary = fallback.generate_run_report(self.work_dir, self.run_id)
        false_count = summary["primary_metrics"]["false_certificate_count"]
        self.assertEqual(false_count["status"], "available")
        self.assertEqual(false_count["value"], 0)
        self.assertEqual(false_count["source"], "soundness_audit.csv")

    def test_header_failure_leaves_all_existing_report_outputs_unchanged(self) -> None:
        sentinels = {
            "summary.json": "old-summary\n",
            "REPORT.md": "old-report\n",
            "STATUS.md": "old-status\n",
        }
        for name, text in sentinels.items():
            (self.run_dir / name).write_text(text, encoding="utf-8")
        bad_columns = self.schemas["confidence_intervals"][:-1]
        self._write_csv("confidence_intervals", bad_columns, [])
        with self.assertRaisesRegex(
            fallback.ReportingContractError,
            "Header mismatch",
        ):
            fallback.generate_run_report(self.work_dir, self.run_id)
        for name, text in sentinels.items():
            self.assertEqual((self.run_dir / name).read_text(encoding="utf-8"), text)

    def test_bundle_replacement_rolls_back_if_a_replace_fails(self) -> None:
        targets = {
            self.run_dir / "summary.json": "new-summary\n",
            self.run_dir / "REPORT.md": "new-report\n",
            self.run_dir / "STATUS.md": "new-status\n",
        }
        old = {}
        for path in targets:
            old[path] = f"old-{path.name}\n"
            path.write_text(old[path], encoding="utf-8")
        real_replace = os.replace
        replacement_count = 0

        def fail_second_staged_replace(source: object, target: object) -> None:
            nonlocal replacement_count
            if ".tmp." in os.fspath(source):
                replacement_count += 1
                if replacement_count == 2:
                    raise OSError("controlled replace failure")
            real_replace(source, target)

        with mock.patch.object(
            fallback.os,
            "replace",
            side_effect=fail_second_staged_replace,
        ):
            with self.assertRaisesRegex(OSError, "controlled replace failure"):
                fallback._atomic_write_bundle(targets)
        for path, text in old.items():
            self.assertEqual(path.read_text(encoding="utf-8"), text)
        leftovers = list(self.run_dir.glob("*.tmp.*")) + list(
            self.run_dir.glob("*.rollback.*")
        )
        self.assertEqual(leftovers, [])

    def test_missing_row_identity_is_rejected(self) -> None:
        row = {
            **self._identity(),
            "trace_sha256": "",
            "tokens_evaluated": 1,
        }
        self._write_csv(
            "candidate_agreement",
            self.schemas["candidate_agreement"],
            [row],
        )
        with self.assertRaisesRegex(
            fallback.ReportingContractError,
            "Missing required row identity field: trace_sha256",
        ):
            fallback.generate_run_report(self.work_dir, self.run_id)

    def test_non_exact_evidence_grade_is_rejected(self) -> None:
        row = {
            **self._identity(evidence_grade="rigorous"),
            "tokens_evaluated": 1,
        }
        self._write_csv(
            "candidate_agreement",
            self.schemas["candidate_agreement"],
            [row],
        )
        with self.assertRaisesRegex(
            fallback.ReportingContractError,
            "Invalid evidence_grade",
        ):
            fallback.generate_run_report(self.work_dir, self.run_id)

    def test_grade_a_cannot_populate_a_certificate_table(self) -> None:
        row = {
            **self._identity(evidence_grade="empirical_shadow_agreement"),
            "tokens_evaluated": 1,
        }
        self._write_csv(
            "token_certification_by_rank",
            self.schemas["token_certification_by_rank"],
            [row],
        )
        with self.assertRaisesRegex(
            fallback.ReportingContractError,
            "cannot contain evidence grade",
        ):
            fallback.generate_run_report(self.work_dir, self.run_id)

    def test_nominal_oracle_table_requires_grade_b(self) -> None:
        self._write_csv(
            "nominal_oracle_vs_rigorous",
            self.schemas["nominal_oracle_vs_rigorous"],
            [self._identity()],
        )
        with self.assertRaisesRegex(
            fallback.ReportingContractError,
            "requires evidence grade nominal_vjp_oracle",
        ):
            fallback.generate_run_report(self.work_dir, self.run_id)

    def test_valid_checkpoint_chain_resumes_deterministically(self) -> None:
        input_sha = "c" * 64
        first = self._write_checkpoint(
            0,
            "trace_validation",
            {"committed_positions": [1, 2], "next_index": 2},
            input_sha,
            None,
        )
        second = self._write_checkpoint(
            1,
            "empirical_headroom",
            {"completed_ranks": [0, 2], "next_index": 4},
            input_sha,
            str(first["checkpoint_sha256"]),
        )
        resumed = fallback.resume_run(
            self.work_dir,
            self.run_id,
            expected_config_sha256=fallback.sha256_canonical(self.config),
            expected_input_sha256=input_sha,
        )
        self.assertEqual(resumed["validated_table_count"], 36)
        self.assertEqual(resumed["checkpoint_count"], 2)
        self.assertEqual(resumed["resume_status"], "checkpoint_available")
        self.assertEqual(
            resumed["latest_checkpoint"]["checkpoint_sha256"],
            second["checkpoint_sha256"],
        )
        self.assertEqual(
            fallback.sha256_canonical(resumed["latest_checkpoint"]["state"]),
            second["state_sha256"],
        )

    def test_checkpoint_payload_tampering_is_rejected(self) -> None:
        checkpoint = self._write_checkpoint(
            0,
            "trace_validation",
            {"next_index": 2},
            "c" * 64,
            None,
        )
        checkpoint["state"] = {"next_index": 3}
        (self.run_dir / "checkpoints" / "000000-trace_validation.json").write_text(
            fallback.canonical_json(checkpoint),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(
            fallback.ReportingContractError,
            "Checkpoint digest mismatch",
        ):
            fallback.resume_run(self.work_dir, self.run_id)

    def test_checkpoint_chain_and_filename_mismatches_are_rejected(self) -> None:
        first = self._write_checkpoint(
            0,
            "trace_validation",
            {"next_index": 2},
            "c" * 64,
            None,
        )
        second = self._write_checkpoint(
            1,
            "empirical_headroom",
            {"next_index": 4},
            "c" * 64,
            "d" * 64,
        )
        self.assertNotEqual(
            second["previous_checkpoint_sha256"],
            first["checkpoint_sha256"],
        )
        with self.assertRaisesRegex(
            fallback.ReportingContractError,
            "Checkpoint chain mismatch",
        ):
            fallback.resume_run(self.work_dir, self.run_id)

    def test_resume_validates_tables_and_expected_digests(self) -> None:
        with self.assertRaisesRegex(
            fallback.ReportingContractError,
            "Resolved configuration digest differs",
        ):
            fallback.resume_run(
                self.work_dir,
                self.run_id,
                expected_config_sha256="d" * 64,
            )
        bad_columns = self.schemas["trace_coverage"][:-1]
        self._write_csv("trace_coverage", bad_columns, [])
        with self.assertRaisesRegex(
            fallback.ReportingContractError,
            "Header mismatch",
        ):
            fallback.resume_run(self.work_dir, self.run_id)

    def test_python_cli_returns_machine_readable_fallback_identity(self) -> None:
        command = [
            sys.executable,
            "-B",
            str(EXPERIMENT_ROOT / "src" / "reporting_fallback.py"),
            "generate-report",
            "--work-dir",
            str(self.work_dir),
            "--run-id",
            self.run_id,
        ]
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
        result = json.loads(completed.stdout)
        self.assertEqual(result["run_id"], self.run_id)
        self.assertEqual(
            result["implementation"],
            "dependency_free_python_fallback",
        )
        self.assertEqual(result["data_availability"], "no_measurement_rows")

    @unittest.skipUnless(os.name == "nt", "PowerShell dispatch is Windows-specific")
    def test_powershell_entry_points_dispatch_to_python_without_node(self) -> None:
        powershell = (
            Path(os.environ["SystemRoot"])
            / "System32"
            / "WindowsPowerShell"
            / "v1.0"
            / "powershell.exe"
        )
        environment = os.environ.copy()
        environment["PATH"] = os.pathsep.join(
            [
                str(powershell.parent),
                str(Path(os.environ["SystemRoot"]) / "System32"),
            ]
        )
        report = subprocess.run(
            [
                str(powershell),
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(EXPERIMENT_ROOT / "scripts" / "generate_report.ps1"),
                "-RunId",
                self.run_id,
                "-WorkDir",
                str(self.work_dir),
            ],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        self.assertEqual(report.returncode, 0, report.stdout + report.stderr)
        report_result = json.loads(report.stdout.strip().splitlines()[-1])
        self.assertEqual(
            report_result["implementation"],
            "dependency_free_python_fallback",
        )
        resume = subprocess.run(
            [
                str(powershell),
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(EXPERIMENT_ROOT / "scripts" / "resume_experiment.ps1"),
                "-RunId",
                self.run_id,
                "-WorkDir",
                str(self.work_dir),
            ],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        self.assertEqual(resume.returncode, 0, resume.stdout + resume.stderr)
        resume_result = json.loads(resume.stdout.strip().splitlines()[-1])
        self.assertEqual(
            resume_result["implementation"],
            "dependency_free_python_fallback",
        )
        self.assertEqual(resume_result["checkpoint_count"], 0)
        self.assertEqual(resume_result["validated_table_count"], 36)


if __name__ == "__main__":
    unittest.main()
