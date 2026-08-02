from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


WORK_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = WORK_DIR.parents[1]
SOURCE_DIR = REPO_ROOT / "experiments" / "rankbounds_k2_signed_directional_v1"
MULTILAYER_SOURCE_DIR = (
    REPO_ROOT / "experiments" / "rankbounds_multilayer_dynamic_adjoint_v1"
)
FINAL_DOWN_SOURCE_DIR = (
    REPO_ROOT / "experiments" / "rankbounds_adaptive_survivor_refinement_v1"
)
_DEFAULT_MODEL_PATH = REPO_ROOT / "Qwen3.6-35B-A3B-Q8_0.gguf"
_MODEL_PATH_OVERRIDE = os.environ.get("RANKBOUNDS_MODEL_PATH")
if _MODEL_PATH_OVERRIDE:
    _override_path = Path(_MODEL_PATH_OVERRIDE)
    if not _override_path.is_absolute():
        raise RuntimeError("RANKBOUNDS_MODEL_PATH must be an absolute path")
    MODEL_PATH = _override_path.resolve()
else:
    MODEL_PATH = _DEFAULT_MODEL_PATH
TRACE_DIR = (
    SOURCE_DIR
    / "traces"
    / "k2_smoke"
    / "replay-inputs-20260802-01"
    / "enabled"
)

RESOLVED_SOURCE_COMMIT = "fcf0b706247e6b8937b57bd8d117ddf7c4916a54"
EXPECTED_TESTED_COMMIT = "ae5a9b045c56b1c15688aa7bb64c6414aa2582fa"
MODEL_SHA256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
MODEL_BYTES = 36_903_140_320
TRACE_MANIFEST_SHA256 = (
    "915e187e0cea5f5dd6db4384dd0061acbd4d70cb491c5eab47df03ca9488aeee"
)
LLAMA_CPP_COMMIT = "0e4a0362239713ea95a6864a17a8de4b0ad90d62"
GRAPH_SHA256 = "0710daae69e4065fc41a54040b2e8bd79377b22af68b754272062941f2d0560d"
CAPTURE_MAP_SHA256 = (
    "2c91822a951bbc7d5f54a83e0d6b7257320724c64e061a7d2e1c9a819b43045b"
)


class ContractError(RuntimeError):
    """A fail-closed experiment contract was not satisfied."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_within(path: Path, root: Path = WORK_DIR) -> Path:
    resolved = path.resolve()
    resolved.relative_to(root.resolve())
    return resolved


def sha256_file(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        .encode("utf-8")
    )


def canonical_json_sha256(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    ensure_within(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def write_json(path: Path, value: Any) -> None:
    atomic_write_bytes(path, json.dumps(value, indent=2, sort_keys=True).encode("utf-8") + b"\n")


def write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    ensure_within(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def run_git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    command = [
        "git",
        "-c",
        f"safe.directory={REPO_ROOT.as_posix()}",
        *args,
    ]
    return subprocess.run(
        command,
        cwd=REPO_ROOT,
        check=check,
        text=True,
        capture_output=True,
    )


def require_equal(name: str, observed: Any, expected: Any) -> None:
    if observed != expected:
        raise ContractError(f"{name}: observed {observed!r}, expected {expected!r}")


def require_finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ContractError(f"{name}: nonfinite value {value!r}")


def scientific_row_defaults() -> dict[str, Any]:
    return {
        "run_id": "not_applicable",
        "source_commit": RESOLVED_SOURCE_COMMIT,
        "model_sha": MODEL_SHA256,
        "trace_sha": TRACE_MANIFEST_SHA256,
        "split_or_diagnostic_status": "not_applicable",
        "sequence_id": "k2-smoke-replay-inputs-20260802-01",
        "token_position": 0,
        "candidate": "not_applicable",
        "competitor": "not_applicable",
        "evidence_grade": "not_applicable",
        "layer": "not_applicable",
        "expert": "not_applicable",
        "route_weight": "not_applicable",
        "precision_stage": "not_applicable",
        "action_path": "not_applicable",
        "complete_vocabulary_status": "not_applicable",
        "gate_a_status": "not_evaluated",
        "vjp_authorization_status": "not_evaluated",
        "held_out_status": "closed",
    }


REQUIRED_ROW_IDENTITY_FIELDS = tuple(scientific_row_defaults().keys())


def scaffold_run(run_dir: Path) -> None:
    ensure_within(run_dir)
    for relative in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / relative).mkdir(parents=True, exist_ok=True)


def environment_record() -> dict[str, Any]:
    return {
        "schema": "rankbounds-k2-gate-a-environment-v1",
        "generated_utc": utc_now(),
        "python": sys.version,
        "python_executable": sys.executable,
        "python_dont_write_bytecode": os.environ.get("PYTHONDONTWRITEBYTECODE"),
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "work_dir": str(WORK_DIR),
        "temp": os.environ.get("TEMP"),
        "tmp": os.environ.get("TMP"),
        "pytest_addopts": os.environ.get("PYTEST_ADDOPTS"),
    }
