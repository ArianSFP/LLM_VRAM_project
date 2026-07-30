from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = EXPERIMENT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import implementation_freeze as freeze


class ImplementationFreezeTests(unittest.TestCase):
    def setUp(self) -> None:
        scratch = EXPERIMENT_ROOT / "tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        self._temporary = tempfile.TemporaryDirectory(
            prefix="implementation_freeze_", dir=scratch
        )
        self.work_dir = Path(self._temporary.name) / "work"
        token_dir = self.work_dir / "src" / "token_certification"
        rankbounds_dir = self.work_dir / "src" / "rankbounds_nvme"
        scripts_dir = self.work_dir / "scripts"
        token_dir.mkdir(parents=True)
        rankbounds_dir.mkdir()
        scripts_dir.mkdir()
        (self.work_dir / "config").mkdir()
        for path in (
            token_dir / "__init__.py",
            token_dir / "cli.py",
            self.work_dir / "src" / "backend_contract.py",
            self.work_dir / "src" / "capture_set_integrity.py",
            self.work_dir / "src" / "implementation_freeze.py",
            scripts_dir / "run_frozen_main_evaluation.ps1",
        ):
            path.write_text(f"# {path.name}\n", encoding="utf-8")
        for name in (
            "__init__.py",
            "bounds.py",
            "gguf.py",
            "q8_store.py",
            "raw_capture.py",
            "trace_v2.py",
            "rounding.py",
        ):
            (rankbounds_dir / name).write_text(f"# {name}\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def test_create_verify_and_code_tamper_rejection(self) -> None:
        created = freeze.create_freeze(self.work_dir)
        self.assertEqual(created["status"], "created")
        manifest_path = (
            self.work_dir / "config" / "evaluation_implementation_freeze.json"
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        paths = {entry["path"] for entry in manifest["code_files"]}
        self.assertTrue(freeze.REQUIRED_RANKBOUNDS_MODULES <= paths)
        self.assertIn("src/token_certification/cli.py", paths)
        self.assertIn("scripts/run_frozen_main_evaluation.ps1", paths)
        self.assertIn("src/capture_set_integrity.py", paths)
        self.assertEqual(
            manifest["numpy"]["version"], freeze.np.__version__
        )

        verified = freeze.verify_freeze(self.work_dir)
        self.assertEqual(verified["status"], "pass")
        self.assertEqual(
            verified["manifest_sha256"], created["manifest_sha256"]
        )

        bounds = self.work_dir / "src" / "rankbounds_nvme" / "bounds.py"
        bounds.write_text("# tampered\n", encoding="utf-8")
        with self.assertRaisesRegex(
            freeze.ImplementationFreezeError,
            "implementation files differ",
        ):
            freeze.verify_freeze(self.work_dir)

    def test_create_refuses_unintentional_overwrite(self) -> None:
        freeze.create_freeze(self.work_dir)
        with self.assertRaisesRegex(
            freeze.ImplementationFreezeError, "already exists"
        ):
            freeze.create_freeze(self.work_dir)

    def test_frozen_runner_verifies_implementation_pre_and_post(self) -> None:
        runner = (
            EXPERIMENT_ROOT / "scripts" / "run_frozen_main_evaluation.ps1"
        ).read_text(encoding="utf-8")
        self.assertIn("src\\implementation_freeze.py", runner)
        self.assertIn(
            "$PreflightImplementation = Invoke-ImplementationFreeze", runner
        )
        self.assertIn(
            "$PostflightImplementation = Invoke-ImplementationFreeze", runner
        )
        self.assertIn("implementation_revalidated_after_evaluation", runner)
        self.assertIn("basis_training_file_sha256", runner)
        self.assertIn("comparable_validation_basis_records", runner)


if __name__ == "__main__":
    unittest.main()
