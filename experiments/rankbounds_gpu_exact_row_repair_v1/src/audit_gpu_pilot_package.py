"""Offline, non-network audit of the prepared Runpod CUDA pilot package."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from common import WORK_DIR


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _array_hash(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(b"\0")
    digest.update(json.dumps(array.shape, separators=(",", ":")).encode("ascii"))
    digest.update(b"\0")
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def audit(work_dir: Path = WORK_DIR) -> dict[str, Any]:
    package_dir = work_dir / "artifacts" / "gpu_pilot"
    npz_path = package_dir / "l38_l39_selected_q8.npz"
    input_manifest_path = package_dir / "l38_l39_selected_q8.manifest.json"
    staging_manifest_path = package_dir / "staging_manifest.json"
    launch_config_path = work_dir / "config" / "runpod_gpu_pilot.json"
    for path in (npz_path, input_manifest_path, staging_manifest_path, launch_config_path):
        if not path.is_file():
            raise RuntimeError(f"required pilot package file is absent: {path}")
    input_manifest = json.loads(input_manifest_path.read_text(encoding="utf-8"))
    staging_manifest = json.loads(staging_manifest_path.read_text(encoding="utf-8"))
    launch = json.loads(launch_config_path.read_text(encoding="utf-8"))
    if input_manifest.get("schema") != "rankbounds-gpu-exact-row-pilot-input-v1" or input_manifest.get("status") != "authenticated_static_pack":
        raise RuntimeError("input manifest is not an authenticated static pack")
    if _file_hash(npz_path) != input_manifest.get("npz_sha256") or npz_path.stat().st_size != input_manifest.get("npz_bytes"):
        raise RuntimeError("NPZ file hash/size differs from input manifest")
    with np.load(npz_path, allow_pickle=False) as archive:
        arrays = {name: np.array(archive[name], copy=True, order="C") for name in archive.files}
    if set(arrays) != set(input_manifest["array_sha256"]):
        raise RuntimeError("NPZ array inventory differs")
    for name, value in arrays.items():
        if list(value.shape) != input_manifest["array_shapes"][name] or value.dtype.str != input_manifest["array_dtypes"][name]:
            raise RuntimeError(f"array shape/dtype differs: {name}")
        if _array_hash(value) != input_manifest["array_sha256"][name]:
            raise RuntimeError(f"array hash differs: {name}")
    source_records = input_manifest.get("selected_q8_sources", [])
    if len(source_records) != 16:
        raise RuntimeError("selected Q8 source inventory must contain 2x8 experts")
    layer_indexes = {int(layer): index for index, layer in enumerate(arrays["layers"].tolist())}
    for record in source_records:
        layer_index = layer_indexes.get(int(record["layer"]))
        slot = int(record["slot"])
        if layer_index is None or not 0 <= slot < 8:
            raise RuntimeError("selected Q8 source layer/slot is invalid")
        if int(arrays["routes"][layer_index, slot]) != int(record["expert"]):
            raise RuntimeError("selected Q8 source route identity differs")
        if _array_hash(arrays["codes"][layer_index, slot]) != record["codes_sha256"]:
            raise RuntimeError("selected Q8 source code hash differs")
        if _array_hash(arrays["scale_bits"][layer_index, slot]) != record["scale_bits_sha256"]:
            raise RuntimeError("selected Q8 source scale hash differs")
    if staging_manifest.get("schema") != "rankbounds-runpod-staging-manifest-v1":
        raise RuntimeError("staging manifest schema differs")
    staged: list[dict[str, Any]] = []
    for record in staging_manifest.get("files", []):
        path = work_dir / Path(record["path"])
        observed = {"path": record["path"], "bytes": path.stat().st_size, "sha256": _file_hash(path)}
        if observed["bytes"] != record["bytes"] or observed["sha256"] != record["sha256"]:
            raise RuntimeError(f"staging file differs: {record['path']}")
        staged.append(observed)
    exact_launch = "tmux new-session -d -s gpu-exact-row-pilot 'bash /workspace/projects/rankbounds_gpu_exact_row_repair_v1/scripts/run_runpod_gpu_pilot.sh runpod-gpu-pilot-20260802-01'"
    if launch.get("exact_launch_command") != exact_launch:
        raise RuntimeError("launch command differs from audited command")
    if launch.get("estimated_duration_minutes", 999) > 10:
        raise RuntimeError("declared duration exceeds bounded ten-minute pilot")
    coefficient_count = int(np.prod(arrays["codes"].shape))
    logical_stage_passes = len((512, 256, 128, 64, 32, 16, 8, 4, 2, 1)) * len(("R0", "D4", "D6"))
    return {
        "schema": "rankbounds-runpod-gpu-pilot-local-audit-v1",
        "status": "pass_non_network",
        "network_commands_executed": False,
        "npz_sha256": input_manifest["npz_sha256"],
        "input_manifest_sha256": _file_hash(input_manifest_path),
        "staging_manifest_sha256": _file_hash(staging_manifest_path),
        "array_count": len(arrays),
        "array_hashes_verified": len(arrays),
        "selected_expert_sources": len(source_records),
        "selected_expert_source_hashes_verified": len(source_records),
        "staging_files": staged,
        "remote_required_directories": [
            "/workspace/projects/rankbounds_gpu_exact_row_repair_v1/src",
            "/workspace/projects/rankbounds_gpu_exact_row_repair_v1/scripts",
            "/workspace/projects/rankbounds_gpu_exact_row_repair_v1/artifacts/gpu_pilot",
            "/workspace/projects/rankbounds_gpu_exact_row_repair_v1/runs/gpu_pilot",
            "/workspace/projects/rankbounds_gpu_exact_row_repair_v1/tmp",
        ],
        "exact_launch_command": exact_launch,
        "exact_status_command": "tmux has-session -t gpu-exact-row-pilot 2>/dev/null && tmux capture-pane -pt gpu-exact-row-pilot -S -100 || test -s /workspace/projects/rankbounds_gpu_exact_row_repair_v1/runs/gpu_pilot/runpod-gpu-pilot-20260802-01/summary.json",
        "retrieval_script": "scripts/retrieve_runpod_gpu_pilot.ps1",
        "coefficient_values": coefficient_count,
        "logical_stage_passes": logical_stage_passes,
        "maximum_device_working_set_estimate_bytes": 3_000_000_000,
        "last_observed_device_memory_bytes": 32_623 * 1024 * 1024,
        "duration_assessment": "under_10_minutes_expected_on_last_observed_RTX_PRO_4500; bounded 2-layer 18-MB input and 30 logical stage passes; not a production throughput claim",
        "evidence_grade": "operational package audit only; no GPU scientific result",
    }


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=WORK_DIR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = audit(args.work_dir.resolve())
    if args.output is not None:
        _write_json(args.output.resolve(), result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
