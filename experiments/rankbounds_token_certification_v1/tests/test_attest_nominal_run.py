from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = EXPERIMENT_ROOT / "scripts" / "attest_nominal_run.py"
SPEC = importlib.util.spec_from_file_location("attest_nominal_run", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
attest = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(attest)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class NominalRunAttestationTests(unittest.TestCase):
    def setUp(self) -> None:
        scratch = EXPERIMENT_ROOT / "tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        self._temporary = tempfile.TemporaryDirectory(
            prefix="nominal_attestation_", dir=scratch
        )
        self.work = Path(self._temporary.name) / "work"
        self.run = self.work / "runs" / "corrected_nominal_validation"
        (self.work / "config").mkdir(parents=True)
        (self.work / "src" / "token_certification").mkdir(parents=True)
        self.run.mkdir(parents=True)
        self._original_script_path = attest.SCRIPT_PATH
        synthetic_script = self.work / "scripts" / "attest_nominal_run.py"
        synthetic_script.parent.mkdir()
        synthetic_script.write_text("# synthetic attestor\n", encoding="utf-8")
        attest.SCRIPT_PATH = synthetic_script

        final_down = (
            "before\n"
            + "\n".join(attest.SOURCE_FRAGMENTS[0][1])
            + "\nmiddle\n"
            + "\n".join(attest.SOURCE_FRAGMENTS[1][1])
            + "\nafter\n"
        ).encode("utf-8")
        cli = b"# nominal CSV writer\n"
        self.final_down_path = (
            self.work / attest.FINAL_DOWN_RELATIVE_PATH
        )
        self.cli_path = self.work / attest.CLI_RELATIVE_PATH
        self.final_down_path.write_bytes(final_down)
        self.cli_path.write_bytes(cli)
        code_tree = "a" * 64
        freeze = {
            "schema": implementation_schema(),
            "code_tree_sha256": code_tree,
            "code_files": [
                {
                    "path": attest.FINAL_DOWN_RELATIVE_PATH,
                    "bytes": len(final_down),
                    "sha256": sha256(final_down),
                },
                {
                    "path": attest.CLI_RELATIVE_PATH,
                    "bytes": len(cli),
                    "sha256": sha256(cli),
                },
            ],
        }
        freeze_path = self.work / attest.FREEZE_RELATIVE_PATH
        freeze_path.write_text(json.dumps(freeze), encoding="utf-8")
        self.freeze_result = {
            "status": "pass",
            "manifest_path": str(freeze_path),
            "manifest_sha256": sha256(freeze_path.read_bytes()),
            "code_tree_sha256": code_tree,
        }

        repository_root = self.work.parents[1]
        model_path = repository_root / "Qwen3.6-35B-A3B-Q8_0.gguf"
        verification_path = self.work / "provenance" / "model_verification.json"
        verification_path.parent.mkdir()
        verification_path.write_text(
            json.dumps(
                {
                    "model": {
                        "absolute_path": str(model_path),
                        "expected_sha256": attest.AUTHORITATIVE_MODEL_SHA256,
                        "observed_sha256": attest.AUTHORITATIVE_MODEL_SHA256,
                        "sha256_verified": True,
                        "model_modified": False,
                    }
                }
            ),
            encoding="utf-8",
        )
        split_manifest_path = self.work / "corpus" / "split_manifest.json"
        split_manifest_path.parent.mkdir()
        split_manifest = {
            "corpus_sha256": "3" * 64,
            "splits": {
                "train": {
                    "sequence_ids": ["train_01"],
                },
                "validation": {
                    "sequence_ids": ["eval_01"],
                },
                "test": {
                    "sequence_ids": ["test_01"],
                },
            },
        }
        split_manifest_path.write_text(
            json.dumps(split_manifest), encoding="utf-8"
        )
        capture_root = self.work / "traces" / "capture"
        capture_root.mkdir(parents=True)
        trace_shas: dict[str, str] = {}
        immutable_parts: list[dict[str, object]] = []
        for role, sequence in (("train", "train_01"), ("eval", "eval_01")):
            trace = capture_root / f"{sequence}__offset_000"
            trace.mkdir()
            manifest = (
                json.dumps({"sequence_id": sequence}) + "\n"
            ).encode("utf-8")
            (trace / "manifest.json").write_bytes(manifest)
            trace_shas[role] = sha256(manifest)
            level0_path = trace / "level0_validation.json"
            level0_path.write_text(
                json.dumps(
                    {
                        "schema": (
                            "rankbounds-token-certification-"
                            "level0-validation-v1"
                        ),
                        "status": "pass",
                        "soundness_failures": 0,
                        "model_sha256": attest.AUTHORITATIVE_MODEL_SHA256,
                        "trace_manifest_sha256": trace_shas[role],
                        "sequence_id": sequence,
                        "committed_tokens": 1,
                        "prompt_domain": "technical_explanation",
                        "trace_directory": str(trace),
                    }
                ),
                encoding="utf-8",
            )
            immutable_parts.append(
                {
                    "sequence_id": sequence,
                    "split": "train" if role == "train" else "validation",
                    "prompt_domain": "technical_explanation",
                    "capture_token_offset": 0,
                    "committed_token_count": 1,
                    "run_status": "complete",
                    "part_directory": str(trace),
                    "manifest_sha256": trace_shas[role],
                    "level0_validation_sha256": sha256(
                        level0_path.read_bytes()
                    ),
                }
            )
        (capture_root / "capture_set.json").write_text(
            json.dumps(
                {
                    "schema": "rankbounds-token-certification-capture-set-v1",
                    "run_status": "complete",
                    "model_sha256": attest.AUTHORITATIVE_MODEL_SHA256,
                    "whole_sequence_split_isolation": True,
                    "sequence_count_target": 2,
                    "committed_positions_observed": 2,
                    "committed_positions_target": 2,
                    "corpus_sha256": "3" * 64,
                    "split_manifest_sha256": sha256(
                        split_manifest_path.read_bytes()
                    ),
                    "immutable_parts": immutable_parts,
                }
            ),
            encoding="utf-8",
        )
        self.eval_trace_sha = trace_shas["eval"]

        config = {
            "command": "nominal",
            "run_id": self.run.name,
            "output": f"runs/{self.run.name}",
            "split": "validation",
            "model": str(model_path),
            "verification": str(verification_path),
            "train_trace": [
                "traces/capture/train_01__offset_000",
            ],
            "eval_trace": [
                "traces/capture/eval_01__offset_000",
            ],
            "ranks": [8],
            "competitor_k": 1,
            "coefficient_precision": 16,
            "basis_method": "activation_pca",
            "codec": "high2_centered",
        }
        summary = {
            "status": "complete",
            "records": 1,
            "blocked_tokens": 0,
            "evidence_grade": attest.EVIDENCE_GRADE,
            "certificate_claim": False,
            "vjp_target_contract": attest.VJP_TARGET_CONTRACT,
            "authoritative_backend_vjp": False,
        }
        (self.run / "resolved_config.json").write_text(
            json.dumps(config), encoding="utf-8"
        )
        (self.run / "summary.json").write_text(
            json.dumps(summary), encoding="utf-8"
        )
        basis = attest.np.eye(512, 8, dtype="<f8")
        digest = hashlib.sha256()
        digest.update(str(basis.shape).encode("ascii"))
        digest.update(memoryview(basis).cast("B"))
        (self.run / "basis_training.json").write_text(
            json.dumps(
                {
                    "available": True,
                    "basis": basis.tolist(),
                    "basis_sha256": digest.hexdigest(),
                    "method": "activation_pca",
                    "reason": "available",
                    "requested_rank": 8,
                    "supported_rank": 8,
                    "training_samples": 8,
                    "training_sequences": ["train_01"],
                }
            ),
            encoding="utf-8",
        )
        (self.run / "blocked_records.csv").write_bytes(b"")
        self.row = {field: "x" for field in attest.CURRENT_CSV_SCHEMA}
        self.row.update(
            {
                "run_id": self.run.name,
                "model_sha": attest.AUTHORITATIVE_MODEL_SHA256,
                "trace_sha": self.eval_trace_sha,
                "split": "validation",
                "evidence_grade": attest.EVIDENCE_GRADE,
                "candidate_source": attest.CANDIDATE_SOURCE,
                "suffix_depth": "1",
                "approximation_scope": attest.APPROXIMATION_SCOPE,
                "codec": "high2_centered",
                "basis": "activation_pca",
                "rank": "8",
                "coefficient_precision": "int16_row_scaled",
                "competitor_K": "1",
                "target_dtype": attest.TARGET_DTYPE,
                "sequence_id": "eval_01",
                "token_position": "0",
                "prompt_domain": "technical_explanation",
                "candidate_token": "10",
                "competitor_token": "11",
                "nominal_bound": "1.25",
                "nominal_tail_bound": "1.0",
                "coefficient_contribution": "0.1",
                "arithmetic_contribution": "0.01",
                "backend_contribution": "0.001",
                "actual_linearized_local_error": "0.2",
                "sum_absolute_expert_local_error": "0.3",
                "actual_whole_suffix_margin_error": "0.4",
                "shadow_margin": "-0.5",
                "would_clear_shadow_margin": "False",
                "vjp_target_contract": attest.VJP_TARGET_CONTRACT,
            }
        )
        self._write_csv()

    def tearDown(self) -> None:
        attest.SCRIPT_PATH = self._original_script_path
        self._temporary.cleanup()

    def _write_csv(self, fields: tuple[str, ...] | None = None) -> None:
        fieldnames = fields or attest.CURRENT_CSV_SCHEMA
        with (self.run / attest.CSV_NAME).open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow({field: self.row[field] for field in fieldnames})

    def _call(self, *, amend: bool = False) -> dict[str, object]:
        with mock.patch.object(
            attest.implementation_freeze,
            "verify_freeze",
            side_effect=[self.freeze_result, self.freeze_result],
        ):
            return attest.attest_nominal_run(
                self.work, self.run, amend_definition=amend
            )

    def test_pass_records_exact_source_lines_and_amends_atomically(self) -> None:
        original_config_hash = sha256(
            (self.run / "resolved_config.json").read_bytes()
        )
        original_summary_hash = sha256((self.run / "summary.json").read_bytes())
        result = self._call(amend=True)
        self.assertEqual(result["status"], "pass")
        self.assertTrue(result["metadata_amendment_completed"])

        config = json.loads(
            (self.run / "resolved_config.json").read_text(encoding="utf-8")
        )
        summary = json.loads(
            (self.run / "summary.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            config["nominal_local_error_definition"],
            attest.LOCAL_ERROR_DEFINITION,
        )
        self.assertEqual(
            summary["nominal_local_error_definition"],
            attest.LOCAL_ERROR_DEFINITION,
        )
        precommit = json.loads(
            (
                self.run / "nominal_run_attestation.precommit.json"
            ).read_text(encoding="utf-8")
        )
        final = json.loads(
            (self.run / "nominal_run_attestation.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(
            precommit["status"], "validated_before_metadata_amendment"
        )
        self.assertEqual(final["status"], "pass")
        self.assertFalse(final["certificate_claim"])
        self.assertFalse(final["tensor_payloads_read"])
        self.assertEqual(
            final["basis_training_sha256"],
            sha256((self.run / "basis_training.json").read_bytes()),
        )
        self.assertEqual(
            final["attestor"]["sha256"],
            sha256(attest.SCRIPT_PATH.read_bytes()),
        )
        self.assertEqual(
            final["model_sha256"], attest.AUTHORITATIVE_MODEL_SHA256
        )
        self.assertEqual(
            final["trace_provenance"]["eval_sequence_ids"], ["eval_01"]
        )
        fragments = {
            value["name"]: value for value in final["corrected_source_fragments"]
        }
        self.assertEqual(fragments["signed_expert_aggregation"]["line_start"], 2)
        self.assertEqual(fragments["reported_local_error_fields"]["line_start"], 5)
        mutations = {value["path"]: value for value in precommit["metadata_mutations"]}
        self.assertEqual(
            mutations["resolved_config.json"]["original_sha256"],
            original_config_hash,
        )
        self.assertEqual(
            mutations["summary.json"]["original_sha256"],
            original_summary_hash,
        )
        self.assertEqual(
            mutations["resolved_config.json"]["new_sha256"],
            sha256((self.run / "resolved_config.json").read_bytes()),
        )
        self.assertEqual(
            mutations["summary.json"]["new_sha256"],
            sha256((self.run / "summary.json").read_bytes()),
        )

    def test_legacy_csv_missing_sum_absolute_field_is_rejected_without_mutation(
        self,
    ) -> None:
        legacy_fields = tuple(
            field
            for field in attest.CURRENT_CSV_SCHEMA
            if field != "sum_absolute_expert_local_error"
        )
        self._write_csv(legacy_fields)
        before_config = (self.run / "resolved_config.json").read_bytes()
        before_summary = (self.run / "summary.json").read_bytes()
        with mock.patch.object(
            attest.implementation_freeze,
            "verify_freeze",
            return_value=self.freeze_result,
        ):
            with self.assertRaisesRegex(
                attest.NominalAttestationError, "corrected current schema"
            ):
                attest.attest_nominal_run(
                    self.work, self.run, amend_definition=True
                )
        self.assertEqual(
            (self.run / "resolved_config.json").read_bytes(), before_config
        )
        self.assertEqual((self.run / "summary.json").read_bytes(), before_summary)
        self.assertFalse(
            (self.run / "nominal_run_attestation.precommit.json").exists()
        )

    def test_wrong_grade_target_or_certificate_claim_is_rejected(self) -> None:
        cases = (
            ("row_grade", "evidence_grade", "rigorous_suffix_certificate"),
            ("row_target", "vjp_target_contract", "authoritative_backend"),
        )
        for name, field, value in cases:
            with self.subTest(name=name):
                original = self.row[field]
                self.row[field] = value
                self._write_csv()
                with mock.patch.object(
                    attest.implementation_freeze,
                    "verify_freeze",
                    return_value=self.freeze_result,
                ):
                    with self.assertRaises(attest.NominalAttestationError):
                        attest.attest_nominal_run(self.work, self.run)
                self.row[field] = original
        self._write_csv()
        summary_path = self.run / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["certificate_claim"] = True
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        with mock.patch.object(
            attest.implementation_freeze,
            "verify_freeze",
            return_value=self.freeze_result,
        ):
            with self.assertRaisesRegex(
                attest.NominalAttestationError, "certificate_claim=false"
            ):
                attest.attest_nominal_run(self.work, self.run)

    def test_corrupt_bound_and_row_semantics_are_rejected(self) -> None:
        cases = (
            ("bound_below_components", "nominal_bound", "0.5"),
            ("bound_excludes_local_error", "actual_linearized_local_error", "2"),
            ("wrong_clear_boolean", "would_clear_shadow_margin", "True"),
            ("same_candidate_competitor", "competitor_token", "10"),
            ("wrong_model", "model_sha", "f" * 64),
            ("wrong_scope", "approximation_scope", "whole_network"),
        )
        for name, field, value in cases:
            with self.subTest(name=name):
                original = self.row[field]
                self.row[field] = value
                self._write_csv()
                with mock.patch.object(
                    attest.implementation_freeze,
                    "verify_freeze",
                    return_value=self.freeze_result,
                ):
                    with self.assertRaises(attest.NominalAttestationError):
                        attest.attest_nominal_run(self.work, self.run)
                self.row[field] = original
        self._write_csv()

    def test_freeze_manifest_identity_mismatch_is_rejected(self) -> None:
        bad = dict(self.freeze_result)
        bad["manifest_sha256"] = "0" * 64
        with mock.patch.object(
            attest.implementation_freeze,
            "verify_freeze",
            return_value=bad,
        ):
            with self.assertRaisesRegex(
                attest.NominalAttestationError, "stable manifest bytes"
            ):
                attest.attest_nominal_run(self.work, self.run)

    def test_basis_and_immutable_capture_provenance_are_fail_closed(self) -> None:
        basis_path = self.run / "basis_training.json"
        original_basis = basis_path.read_bytes()
        basis = json.loads(original_basis)
        basis["available"] = False
        basis_path.write_text(json.dumps(basis), encoding="utf-8")
        with mock.patch.object(
            attest.implementation_freeze,
            "verify_freeze",
            return_value=self.freeze_result,
        ):
            with self.assertRaisesRegex(
                attest.NominalAttestationError, "basis-training identity"
            ):
                attest.attest_nominal_run(self.work, self.run)
        basis_path.write_bytes(original_basis)

        capture_path = self.work / "traces" / "capture" / "capture_set.json"
        original_capture = capture_path.read_bytes()
        capture = json.loads(original_capture)
        capture["immutable_parts"][1]["manifest_sha256"] = "0" * 64
        capture_path.write_text(json.dumps(capture), encoding="utf-8")
        with mock.patch.object(
            attest.implementation_freeze,
            "verify_freeze",
            return_value=self.freeze_result,
        ):
            with self.assertRaisesRegex(
                attest.NominalAttestationError, "immutable capture-set part"
            ):
                attest.attest_nominal_run(self.work, self.run)
        capture_path.write_bytes(original_capture)

    def test_postflight_failure_rolls_back_both_metadata_files(self) -> None:
        before_config = (self.run / "resolved_config.json").read_bytes()
        before_summary = (self.run / "summary.json").read_bytes()
        with mock.patch.object(
            attest.implementation_freeze,
            "verify_freeze",
            side_effect=[
                self.freeze_result,
                attest.implementation_freeze.ImplementationFreezeError(
                    "postflight tamper"
                ),
            ],
        ):
            with self.assertRaisesRegex(
                attest.NominalAttestationError, "postflight failed"
            ):
                attest.attest_nominal_run(
                    self.work, self.run, amend_definition=True
                )
        self.assertEqual(
            (self.run / "resolved_config.json").read_bytes(), before_config
        )
        self.assertEqual((self.run / "summary.json").read_bytes(), before_summary)
        self.assertFalse((self.run / "nominal_run_attestation.json").exists())
        self.assertTrue(
            (self.run / "nominal_run_attestation.precommit.json").exists()
        )

    def test_prior_final_attestation_is_never_overwritten(self) -> None:
        self._call(amend=False)
        final_path = self.run / "nominal_run_attestation.json"
        before = final_path.read_bytes()
        with mock.patch.object(
            attest.implementation_freeze,
            "verify_freeze",
            return_value=self.freeze_result,
        ):
            with self.assertRaisesRegex(
                attest.NominalAttestationError, "already has a final attestation"
            ):
                attest.attest_nominal_run(self.work, self.run)
        self.assertEqual(final_path.read_bytes(), before)

    def test_freeze_or_source_mismatch_is_rejected_before_attestation(self) -> None:
        with mock.patch.object(
            attest.implementation_freeze,
            "verify_freeze",
            side_effect=attest.implementation_freeze.ImplementationFreezeError(
                "tamper"
            ),
        ):
            with self.assertRaisesRegex(
                attest.NominalAttestationError, "preflight failed"
            ):
                attest.attest_nominal_run(self.work, self.run)
        self.final_down_path.write_text("tampered\n", encoding="utf-8")
        with mock.patch.object(
            attest.implementation_freeze,
            "verify_freeze",
            return_value=self.freeze_result,
        ):
            with self.assertRaisesRegex(
                attest.NominalAttestationError, "does not match freeze"
            ):
                attest.attest_nominal_run(self.work, self.run)

    def test_incomplete_or_inconsistent_run_is_rejected(self) -> None:
        summary_path = self.run / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["status"] = "running"
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        with mock.patch.object(
            attest.implementation_freeze,
            "verify_freeze",
            return_value=self.freeze_result,
        ):
            with self.assertRaisesRegex(
                attest.NominalAttestationError, "status is not complete"
            ):
                attest.attest_nominal_run(self.work, self.run)


def implementation_schema() -> str:
    return attest.implementation_freeze.FREEZE_SCHEMA


if __name__ == "__main__":
    unittest.main()
