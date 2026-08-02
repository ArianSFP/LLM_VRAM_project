from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


WORK_DIR = Path(__file__).resolve().parents[1]


def _python_env(model_path: str) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join((str(WORK_DIR), str(WORK_DIR / "src")))
    env["RANKBOUNDS_MODEL_PATH"] = model_path
    return env


def test_absolute_remote_model_override_is_resolved(tmp_path: Path) -> None:
    model = tmp_path / "retained.gguf"
    model.write_bytes(b"authenticated-by-caller-stage")
    result = subprocess.run(
        [sys.executable, "-B", "-c", "from src.common import MODEL_PATH; print(MODEL_PATH)"],
        cwd=WORK_DIR,
        env=_python_env(str(model)),
        check=True,
        capture_output=True,
        text=True,
    )
    assert Path(result.stdout.strip()) == model.resolve()


def test_relative_remote_model_override_fails_closed() -> None:
    result = subprocess.run(
        [sys.executable, "-B", "-c", "import src.common"],
        cwd=WORK_DIR,
        env=_python_env("relative/model.gguf"),
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "RANKBOUNDS_MODEL_PATH must be an absolute path" in result.stderr
