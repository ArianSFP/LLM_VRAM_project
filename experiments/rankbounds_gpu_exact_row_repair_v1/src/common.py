"""Small deterministic I/O and hashing helpers used by every experiment stage."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


WORK_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = WORK_DIR.parents[1]
EXPECTED_MODEL_SHA256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
EXPECTED_MODEL_BYTES = 36_903_140_320
SOURCE_BRANCH = "agent/rankbounds-k2-signed-directional-v1"
SOURCE_COMMIT = "fcf0b706247e6b8937b57bd8d117ddf7c4916a54"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = WORK_DIR / "tmp" / f"{path.name}.{os.getpid()}.tmp"
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = WORK_DIR / "tmp" / f"{path.name}.{os.getpid()}.tmp"
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = WORK_DIR / "tmp" / f"{path.name}.{os.getpid()}.tmp"
    temporary.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def run_git(*arguments: str) -> str:
    command = [
        "git",
        "-c",
        f"safe.directory={REPO_ROOT.as_posix()}",
        *arguments,
    ]
    return subprocess.check_output(command, cwd=REPO_ROOT, text=True, encoding="utf-8").strip()


def environment_record() -> dict[str, Any]:
    return {
        "schema": "rankbounds-gpu-exact-row-environment-v1",
        "captured_utc": utc_now(),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_dont_write_bytecode": os.environ.get("PYTHONDONTWRITEBYTECODE"),
        "python_pycache_prefix": os.environ.get("PYTHONPYCACHEPREFIX"),
        "temp": os.environ.get("TEMP"),
        "tmp": os.environ.get("TMP"),
        "work_dir": str(WORK_DIR),
        "repo_root": str(REPO_ROOT),
        "git_head": run_git("rev-parse", "HEAD"),
        "git_branch": run_git("branch", "--show-current"),
    }


def make_run_directory(category: str, run_id: str) -> Path:
    run_dir = WORK_DIR / "runs" / category / run_id
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    return run_dir

