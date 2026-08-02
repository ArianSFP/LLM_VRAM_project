"""Model resolution and reproducible environment provenance."""

from __future__ import annotations

import ctypes
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from typing import Any

import numpy as np

from .gguf import GGUFFile


MODEL_ENV = "QWEN_Q8_GGUF_PATH"


def load_model_config(project_root: str | Path) -> dict[str, Any]:
    path = Path(project_root) / "config" / "model.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_model_path(
    project_root: str | Path,
    explicit: str | Path | None = None,
) -> Path:
    """Resolve in the required priority order without quantization substitution."""

    root = Path(project_root).resolve()
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    environment = os.environ.get(MODEL_ENV)
    if environment:
        candidates.append(Path(environment))
    config = load_model_config(root)
    configured = config.get("model_path")
    if configured:
        candidates.append(Path(configured))
    candidates.extend(
        (
            root.parent / "Qwen3.6-35B-A3B-Q8_0.gguf",
            root / "Qwen3.6-35B-A3B-Q8_0.gguf",
        )
    )
    inspected: list[str] = []
    for candidate in candidates:
        path = candidate.expanduser().resolve()
        inspected.append(str(path))
        if path.is_file():
            if "Q8_0" not in path.name:
                raise ValueError(
                    f"refusing non-Q8_0 model candidate {path}; no silent "
                    "quantization substitution is allowed"
                )
            return path
    raise FileNotFoundError(
        "authoritative Qwen Q8_0 GGUF not found; inspected: "
        + ", ".join(inspected)
    )


def sha256_file(path: str | Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_configured_hash(project_root: str | Path, model_path: Path) -> str:
    config = load_model_config(project_root)
    expected = str(config.get("model_sha256", "")).lower()
    actual = sha256_file(model_path)
    if expected and actual != expected:
        raise ValueError(
            f"model SHA-256 mismatch: expected {expected}, observed {actual}"
        )
    return actual


def _run_text(arguments: list[str], cwd: Path | None = None) -> str:
    try:
        completed = subprocess.run(
            arguments,
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return ""
    return completed.stdout.strip()


def _git_commit(path: Path) -> str:
    output = _run_text(["git", "-C", str(path), "rev-parse", "HEAD"])
    return output if re.fullmatch(r"[0-9a-fA-F]{40}", output) else "unversioned"


def _llama_cpp_commit() -> str:
    root = os.environ.get("LLAMA_CPP_ROOT")
    if not root:
        return "unavailable"
    output = _run_text(["git", "-C", str(Path(root)), "rev-parse", "HEAD"])
    return output if re.fullmatch(r"[0-9a-fA-F]{40}", output) else "unavailable"


def _windows_total_memory() -> int:
    class MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatusEx()
    status.dwLength = ctypes.sizeof(status)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return int(status.ullTotalPhys)
    return 0


def total_memory_bytes() -> int:
    if sys.platform == "win32":
        return _windows_total_memory()
    if hasattr(os, "sysconf"):
        try:
            return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
        except (ValueError, OSError):
            pass
    return 0


def gpu_information() -> dict[str, Any]:
    query = _run_text(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version,"
            "pcie.link.gen.current,pcie.link.width.current",
            "--format=csv,noheader,nounits",
        ]
    )
    result: dict[str, Any] = {
        "gpu": "unavailable",
        "gpu_vram_bytes": "",
        "driver": "",
        "pcie_link_generation": "",
        "pcie_link_width": "",
        "cuda": "",
    }
    if query:
        fields = [field.strip() for field in query.splitlines()[0].split(",")]
        if len(fields) >= 5:
            result.update(
                {
                    "gpu": fields[0],
                    "gpu_vram_bytes": int(float(fields[1]) * 1024 * 1024),
                    "driver": fields[2],
                    "pcie_link_generation": fields[3],
                    "pcie_link_width": fields[4],
                }
            )
    full = _run_text(["nvidia-smi"])
    match = re.search(r"CUDA Version:\s*([0-9.]+)", full)
    if match:
        result["cuda"] = f"driver_api_{match.group(1)};toolkit_unavailable"
    return result


def package_version(name: str) -> str:
    if importlib.util.find_spec(name) is None:
        return "unavailable"
    try:
        module = __import__(name)
        return str(getattr(module, "__version__", "available"))
    except Exception:
        return "available_version_unknown"


def environment_row(
    project_root: str | Path,
    gguf: GGUFFile,
    *,
    model_sha256: str,
    run_id: str,
    arithmetic_contract: str,
    target_rounding_dtype: str,
    seed: int,
) -> dict[str, Any]:
    gpu = gpu_information()
    return {
        "run_id": run_id,
        "git_commit": _git_commit(Path(project_root)),
        "llama_cpp_commit": _llama_cpp_commit(),
        "model_path": str(gguf.path),
        "model_sha256": model_sha256.lower(),
        "model_bytes": gguf.file_size,
        "gguf_version": gguf.version,
        "gpu": gpu["gpu"],
        "gpu_vram_bytes": gpu["gpu_vram_bytes"],
        "driver": gpu["driver"],
        "cuda": gpu["cuda"],
        "cpu": platform.processor()
        or os.environ.get("PROCESSOR_IDENTIFIER", "unknown"),
        "ram_bytes": total_memory_bytes(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": package_version("torch"),
        "pcie_link_width": gpu["pcie_link_width"],
        "pcie_link_generation": gpu["pcie_link_generation"],
        "measured_h2d_gbps": "",
        "arithmetic_contract": arithmetic_contract,
        "target_rounding_dtype": target_rounding_dtype,
        "seed": seed,
    }


def environment_json(row: dict[str, Any], gguf: GGUFFile) -> dict[str, Any]:
    quantization_counts: dict[str, dict[str, int]] = {}
    for tensor in gguf.tensors:
        entry = quantization_counts.setdefault(
            tensor.type_name, {"tensors": 0, "elements": 0, "encoded_bytes": 0}
        )
        entry["tensors"] += 1
        entry["elements"] += tensor.n_elements
        entry["encoded_bytes"] += tensor.encoded_nbytes or 0
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": row,
        "packages": {
            "numpy": np.__version__,
            "pandas": package_version("pandas"),
            "torch": package_version("torch"),
        },
        "gguf": {
            "architecture": gguf.metadata.get("general.architecture"),
            "name": gguf.metadata.get("general.name"),
            "version": gguf.version,
            "tensor_count": gguf.tensor_count,
            "metadata_count": gguf.metadata_count,
            "data_offset": gguf.data_offset,
            "alignment": gguf.alignment,
            "quantization_types": quantization_counts,
        },
    }


def write_json_atomic(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(destination)
