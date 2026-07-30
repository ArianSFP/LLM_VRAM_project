"""Verify a frozen operating point before any test runner can be imported."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path


WORK_DIR = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while chunk := stream.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    frozen_path = WORK_DIR / "config/frozen_operating_point.json"
    manifest_path = WORK_DIR / "provenance/implementation_freeze.json"
    if not frozen_path.is_file() or not manifest_path.is_file():
        raise SystemExit("BLOCKED: frozen operating point or freeze manifest is missing")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not frozen.get("test_authorized"):
        raise SystemExit("BLOCKED: validation stop rules did not authorize test access")
    if frozen.get("test_evaluated"):
        raise SystemExit("BLOCKED: frozen test is single-use and is already marked evaluated")
    observed = sha256(frozen_path)
    expected = manifest.get("frozen_operating_point_sha256")
    if not expected or observed != expected:
        raise SystemExit("BLOCKED: frozen operating-point hash mismatch")
    runner = WORK_DIR / "src/frozen_test.py"
    if not runner.is_file():
        raise SystemExit("BLOCKED: no frozen test evaluator has been implemented")
    return subprocess.call([sys.executable, str(runner), "--frozen", str(frozen_path)])


if __name__ == "__main__":
    raise SystemExit(main())
