from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = EXPERIMENT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import capture_set_integrity as integrity


class CaptureSetIntegrityTests(unittest.TestCase):
    def setUp(self) -> None:
        scratch = EXPERIMENT_ROOT / "tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        self._temporary = tempfile.TemporaryDirectory(
            prefix="capture_set_integrity_", dir=scratch
        )
        self.work_dir = Path(self._temporary.name) / "work"
        (self.work_dir / "corpus").mkdir(parents=True)
        (self.work_dir / "traces" / "capture").mkdir(parents=True)
        (self.work_dir / "config").mkdir()
        (self.work_dir / "runs").mkdir()
        self.sequences = {
            "train": ("train_01",),
            "validation": ("validation_01",),
            "test": ("test_01",),
        }
        corpus = self.work_dir / "corpus" / "teacher_forced_sequences.jsonl"
        corpus.write_text(
            "\n".join(
                json.dumps({"sequence_id": value})
                for values in self.sequences.values()
                for value in values
            )
            + "\n",
            encoding="utf-8",
        )
        split_entries = {}
        for split, values in self.sequences.items():
            list_path = self.work_dir / "corpus" / f"{split}_sequences.txt"
            list_path.write_text("\n".join(values) + "\n", encoding="utf-8")
            split_entries[split] = {
                "file": list_path.name,
                "sha256": self._sha(list_path),
                "sequence_count": len(values),
                "sequence_ids": list(values),
            }
        split_manifest = {
            "schema": "rankbounds-token-certification-corpus-v1",
            "corpus_file": corpus.name,
            "corpus_sha256": self._sha(corpus),
            "sequence_count": 3,
            "splits": split_entries,
        }
        self.split_path = self.work_dir / "corpus" / "split_manifest.json"
        self.split_path.write_text(json.dumps(split_manifest), encoding="utf-8")

        parts = []
        self.part_paths: dict[str, Path] = {}
        for split, values in self.sequences.items():
            for sequence_id in values:
                parts.append(self._write_part(sequence_id, split))
        capture_set = {
            "schema": integrity.CAPTURE_SET_SCHEMA,
            "run_status": "complete",
            "evidence_grade": "empirical_capture_backend_certificate",
            "certification_claim": "none_level0_trace_capture_only",
            "model_sha256": integrity.AUTHORITATIVE_MODEL_SHA256,
            "llama_cpp_commit": integrity.PINNED_LLAMA_COMMIT,
            "corpus_sha256": self._sha(corpus),
            "split_manifest_sha256": self._sha(self.split_path),
            "sequence_count_target": 3,
            "committed_positions_per_sequence_target": 1,
            "committed_positions_target": 3,
            "committed_positions_observed": 3,
            "whole_sequence_split_isolation": True,
            "immutable_parts": parts,
        }
        self.capture_set_path = (
            self.work_dir / "traces" / "capture" / "capture_set.json"
        )
        self.capture_set_path.write_text(json.dumps(capture_set), encoding="utf-8")

    def tearDown(self) -> None:
        self._temporary.cleanup()

    @staticmethod
    def _sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _write_part(self, sequence_id: str, split: str) -> dict[str, object]:
        part = (
            self.work_dir
            / "traces"
            / "capture"
            / f"{sequence_id}__offset_000"
        )
        part.mkdir()
        self.part_paths[sequence_id] = part
        raw_files = []
        for name, content in (
            (
                "tensors.jsonl",
                json.dumps(
                    {
                        "sequence_id": sequence_id,
                        "token_position": 0,
                        "payload_sha256": "0" * 64,
                    }
                ).encode()
                + b"\n",
            ),
            ("tensors.bin", b"tensor-bytes-" + sequence_id.encode()),
            (
                "final_logits.jsonl",
                json.dumps(
                    {
                        "sequence_id": sequence_id,
                        "token_position": 0,
                        "payload_sha256": "1" * 64,
                    }
                ).encode()
                + b"\n",
            ),
            ("final_logits.f32", b"logit-bytes-" + sequence_id.encode()),
        ):
            path = part / name
            path.write_bytes(content)
            raw_files.append(
                {
                    "path": name,
                    "bytes": len(content),
                    "sha256": self._sha(path),
                }
            )
        manifest = {
            "format": integrity.RAW_FORMAT,
            "scientific_trace_format": False,
            "mode": "capture",
            "run_status": "complete",
            "sequence_id": sequence_id,
            "prompt_domain": "controlled_fixture",
            "capture_token_offset": 0,
            "committed_token_count": 1,
            "resume_capture_token_offset": 1,
            "expected_model_sha256": integrity.AUTHORITATIVE_MODEL_SHA256,
            "observed_model_sha256": integrity.AUTHORITATIVE_MODEL_SHA256,
            "model_sha256_verified_by_tool": True,
            "llama_cpp_commit": integrity.PINNED_LLAMA_COMMIT,
            "model_open_policy": {
                "read_only": True,
                "mmap": True,
                "mlock": False,
            },
            "execution": {
                "teacher_forced": True,
                "free_generation": False,
                "warmup": False,
                "n_batch": 1,
                "n_ubatch": 1,
                "threads": 1,
            },
            "q8_avx2_arithmetic_contract": {
                "contract_id": integrity.Q8_CONTRACT_ID,
                "status": "enforced_and_verified",
                "grade_c_projection_arithmetic_ready": True,
                "single_thread_execution": True,
                "floating_point_environment": {
                    "rounding_mode": "round_to_nearest_ties_to_even",
                    "flush_to_zero": False,
                    "denormals_are_zero": False,
                    "verified_initially": True,
                    "verified_at_completion": True,
                },
            },
            "queue": {"dropped_record_count": 0},
            "raw_dtype_preserved": True,
            "final_logits_written": True,
            "final_logits_raw_f32_sha256": ["2" * 64],
            "raw_files": raw_files,
        }
        manifest_path = part / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        manifest_sha = self._sha(manifest_path)
        checksums = {item["path"]: item["sha256"] for item in raw_files}
        level0 = {
            "schema": integrity.LEVEL0_SCHEMA,
            "status": "pass",
            "certification_claim": "none_level0_trace_validation_only",
            "soundness_failures": 0,
            "sequence_id": sequence_id,
            "model_sha256": integrity.AUTHORITATIVE_MODEL_SHA256,
            "committed_tokens": 1,
            "full_logits_records": 1,
            "callback_result_output_matches_exported_logits": True,
            "raw_file_checksums_verified": checksums,
            "trace_manifest_sha256": manifest_sha,
        }
        level0_path = part / "level0_validation.json"
        level0_path.write_text(json.dumps(level0), encoding="utf-8")
        return {
            "sequence_id": sequence_id,
            "split": split,
            "prompt_domain": "controlled_fixture",
            "capture_token_offset": 0,
            "committed_token_count": 1,
            "resume_capture_token_offset": 1,
            "run_status": "complete",
            "part_directory": str(part),
            "manifest_sha256": manifest_sha,
            "level0_validation_sha256": self._sha(level0_path),
        }

    def _validate(self) -> dict[str, object]:
        return integrity.validate_capture_set(
            self.work_dir,
            self.capture_set_path,
            expected_sequence_count=3,
            expected_positions=3,
        )

    def test_authenticates_all_part_manifests_and_label_files(self) -> None:
        result = self._validate()
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["sequence_count"], 3)
        self.assertEqual(result["committed_positions"], 3)
        self.assertEqual(result["immutable_part_count"], 3)
        self.assertEqual(
            set(result["authenticated_label_files_per_part"]),
            integrity.MANDATORY_LABEL_BOUND_FILES,
        )
        self.assertFalse(result["tensor_values_decoded"])
        self.assertFalse(result["test_split_analysed"])

    def test_tampered_label_metadata_is_rejected(self) -> None:
        label_path = self.part_paths["validation_01"] / "final_logits.jsonl"
        label_path.write_bytes(label_path.read_bytes() + b"tamper")
        with self.assertRaisesRegex(
            integrity.CaptureSetIntegrityError,
            "Raw byte count mismatch|Raw SHA-256 mismatch",
        ):
            self._validate()

    def test_tensors_digest_cannot_substitute_for_part_manifest_digest(self) -> None:
        capture_set = json.loads(self.capture_set_path.read_text(encoding="utf-8"))
        entry = capture_set["immutable_parts"][0]
        manifest = json.loads(
            (Path(entry["part_directory"]) / "manifest.json").read_text(
                encoding="utf-8"
            )
        )
        entry["manifest_sha256"] = next(
            item["sha256"]
            for item in manifest["raw_files"]
            if item["path"] == "tensors.bin"
        )
        self.capture_set_path.write_text(json.dumps(capture_set), encoding="utf-8")
        with self.assertRaisesRegex(
            integrity.CaptureSetIntegrityError,
            "Authenticated raw manifest SHA mismatch",
        ):
            self._validate()

    def test_part_path_escape_is_rejected(self) -> None:
        outside = self.work_dir / "traces" / "outside"
        outside.mkdir()
        capture_set = json.loads(self.capture_set_path.read_text(encoding="utf-8"))
        capture_set["immutable_parts"][0]["part_directory"] = str(outside)
        self.capture_set_path.write_text(json.dumps(capture_set), encoding="utf-8")
        with self.assertRaisesRegex(
            integrity.CaptureSetIntegrityError,
            "escapes the authenticated root|canonical immutable child",
        ):
            self._validate()

    def _write_frozen_selection(self) -> tuple[Path, str, Path]:
        selection_run = self.work_dir / "runs" / "selection"
        selection_run.mkdir()
        result_path = selection_run / "candidate_agreement.csv"
        train_trace = self.part_paths["train_01"]
        eval_trace = self.part_paths["validation_01"]
        eval_manifest = json.loads(
            (eval_trace / "manifest.json").read_text(encoding="utf-8")
        )
        eval_tensor_sha = next(
            item["sha256"]
            for item in eval_manifest["raw_files"]
            if item["path"] == "tensors.bin"
        )
        result_fields = [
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
        ]
        result_values = [
            "selection",
            integrity.AUTHORITATIVE_MODEL_SHA256,
            eval_tensor_sha,
            "validation",
            "empirical_shadow_agreement",
            "shadow",
            "1",
            "final_down",
            "codec",
            "activation_pca",
            "0",
            "16",
            "32",
            "float32",
            "validation_01",
        ]
        result_path.write_text(
            ",".join(result_fields) + "\n" + ",".join(result_values) + "\n",
            encoding="utf-8",
        )
        config = {
            "run_id": "selection",
            "output": str(selection_run.relative_to(self.work_dir)),
            "train_trace": [str(train_trace.relative_to(self.work_dir))],
            "eval_trace": [str(eval_trace.relative_to(self.work_dir))],
            "command": "empirical",
            "split": "validation",
            "basis_method": "activation_pca",
            "codec": "codec",
            "coefficient_precision": 16,
            "competitor_k": 32,
            "ranks": [0],
        }
        config_path = selection_run / "resolved_config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        basis = {
            "basis_sha256": "3" * 64,
            "method": "activation_pca",
            "training_sequences": ["train_01"],
        }
        basis_path = selection_run / "basis_training.json"
        basis_path.write_text(json.dumps(basis), encoding="utf-8")
        frozen = {
            "schema": "rankbounds-token-certification-frozen-operating-point-v1",
            "model_sha256": integrity.AUTHORITATIVE_MODEL_SHA256,
            "selection_sequences": {
                "training": ["train_01"],
                "validation": ["validation_01"],
                "test": [],
            },
            "candidate_source": "shadow",
            "suffix_depth": 1,
            "approximation_scope": "final_down",
            "codec": "codec",
            "basis_method": "activation_pca",
            "rank_schedule": [0],
            "coefficient_precision_bits": 16,
            "competitor_k": 32,
            "target_dtype": "float32",
            "selection_evidence": [
                {
                    "path": str(result_path.relative_to(self.work_dir)),
                    "sha256": self._sha(result_path),
                    "resolved_config_path": str(
                        config_path.relative_to(self.work_dir)
                    ),
                    "resolved_config_sha256": self._sha(config_path),
                    "basis_training_path": str(
                        basis_path.relative_to(self.work_dir)
                    ),
                    "basis_training_sha256": self._sha(basis_path),
                    "basis_sha256": "3" * 64,
                    "training_trace_manifest_sha256": self._sha(
                        train_trace / "manifest.json"
                    ),
                    "evaluation_trace_manifest_sha256": self._sha(
                        eval_trace / "manifest.json"
                    ),
                    "training_level0_validation_sha256": self._sha(
                        train_trace / "level0_validation.json"
                    ),
                    "evaluation_level0_validation_sha256": self._sha(
                        eval_trace / "level0_validation.json"
                    ),
                    "evidence_grade": "empirical_shadow_agreement",
                    "certificate_claim": False,
                }
            ],
        }
        frozen_path = self.work_dir / "config" / "frozen_operating_point.json"
        frozen_path.write_text(json.dumps(frozen), encoding="utf-8")
        return frozen_path, self._sha(frozen_path), result_path

    def test_frozen_selection_evidence_hashes_are_authenticated(self) -> None:
        frozen_path, frozen_sha, result_path = self._write_frozen_selection()
        result = integrity.validate_capture_set(
            self.work_dir,
            self.capture_set_path,
            expected_sequence_count=3,
            expected_positions=3,
            frozen_operating_point=frozen_path,
            expected_frozen_sha256=frozen_sha,
        )
        frozen_result = result["frozen_selection_integrity"]
        self.assertEqual(frozen_result["status"], "pass")
        self.assertEqual(frozen_result["selection_evidence_count"], 1)
        self.assertEqual(frozen_result["test_selection_sequence_count"], 0)

        result_path.write_text("tampered\n", encoding="utf-8")
        with self.assertRaisesRegex(
            integrity.CaptureSetIntegrityError,
            "Frozen selection artifact SHA mismatch",
        ):
            integrity.validate_capture_set(
                self.work_dir,
                self.capture_set_path,
                expected_sequence_count=3,
                expected_positions=3,
                frozen_operating_point=frozen_path,
                expected_frozen_sha256=frozen_sha,
            )

    def test_hashed_but_semantically_test_selection_row_is_rejected(self) -> None:
        frozen_path, _, result_path = self._write_frozen_selection()
        result_path.write_text(
            result_path.read_text(encoding="utf-8").replace(
                ",validation,empirical_shadow_agreement,",
                ",test,empirical_shadow_agreement,",
            ),
            encoding="utf-8",
        )
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        frozen["selection_evidence"][0]["sha256"] = self._sha(result_path)
        frozen_path.write_text(json.dumps(frozen), encoding="utf-8")
        with self.assertRaisesRegex(
            integrity.CaptureSetIntegrityError,
            "selection CSV split mismatch",
        ):
            integrity.validate_frozen_selection(
                self.work_dir,
                frozen_path,
                expected_frozen_sha256=self._sha(frozen_path),
            )

    def test_frozen_runner_invokes_integrity_pre_and_postflight(self) -> None:
        runner = (
            EXPERIMENT_ROOT / "scripts" / "run_frozen_main_evaluation.ps1"
        ).read_text(encoding="utf-8")
        self.assertIn("src\\capture_set_integrity.py", runner)
        self.assertIn("--expected-sequence-count", runner)
        self.assertIn("--expected-frozen-sha256", runner)
        self.assertIn("$PreflightIntegrity = Invoke-CaptureSetIntegrity", runner)
        self.assertIn("$PostflightIntegrity = Invoke-CaptureSetIntegrity", runner)
        self.assertIn("authenticated_manifest_chain_sha256", runner)


if __name__ == "__main__":
    unittest.main()
