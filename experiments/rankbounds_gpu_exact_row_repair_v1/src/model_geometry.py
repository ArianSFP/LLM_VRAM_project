"""Read-only GGUF geometry audit for the exact-row experiment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from common import EXPECTED_MODEL_BYTES, EXPECTED_MODEL_SHA256, REPO_ROOT, WORK_DIR, utc_now, write_json


ORIGINAL_SOURCE = REPO_ROOT / "rankbounds_codex_pack_real_qwen_v2"
EXPECTED = {
    "architecture": "qwen35moe",
    "layers": 40,
    "experts": 256,
    "selected_experts": 8,
    "hidden_width": 2048,
    "expert_intermediate_width": 512,
}


def audit_geometry(model_path: Path) -> dict[str, Any]:
    if str(ORIGINAL_SOURCE) not in sys.path:
        sys.path.insert(0, str(ORIGINAL_SOURCE))
    from rankbounds.gguf import read_gguf

    path = model_path.resolve(strict=True)
    gguf = read_gguf(path)
    metadata = gguf.metadata
    observed = {
        "architecture": metadata.get("general.architecture"),
        "layers": metadata.get("qwen35moe.block_count"),
        "experts": metadata.get("qwen35moe.expert_count"),
        "selected_experts": metadata.get("qwen35moe.expert_used_count"),
        "hidden_width": metadata.get("qwen35moe.embedding_length"),
        "expert_intermediate_width": metadata.get("qwen35moe.expert_feed_forward_length"),
    }
    down_tensors: list[dict[str, Any]] = []
    failures: list[str] = []
    for layer in range(EXPECTED["layers"]):
        name = f"blk.{layer}.ffn_down_exps.weight"
        try:
            tensor = gguf.tensor(name)
        except Exception as exc:  # fail closed with a reproducible reason
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        row = {
            "layer": layer,
            "name": name,
            "dimensions": list(tensor.dimensions),
            "ggml_type": tensor.ggml_type,
            "type_name": tensor.type_name,
            "encoded_nbytes": tensor.encoded_nbytes,
            "absolute_offset": tensor.absolute_offset,
        }
        down_tensors.append(row)
        if tuple(tensor.dimensions) != (512, 2048, 256):
            failures.append(f"{name}: dimensions {tensor.dimensions}")
        if tensor.type_name != "Q8_0":
            failures.append(f"{name}: type {tensor.type_name}")
    for key, expected in EXPECTED.items():
        if observed[key] != expected:
            failures.append(f"metadata {key}: expected {expected!r}, observed {observed[key]!r}")
    if path.stat().st_size != EXPECTED_MODEL_BYTES:
        failures.append(f"file bytes: expected {EXPECTED_MODEL_BYTES}, observed {path.stat().st_size}")
    return {
        "schema": "rankbounds-gpu-exact-row-model-geometry-v1",
        "status": "pass" if not failures else "fail",
        "audited_utc": utc_now(),
        "access_mode": "read_only_metadata_parser",
        "model_path": str(path),
        "model_bytes": path.stat().st_size,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "sha_source": "independently verified by provenance/model_verification.json",
        "gguf_version": gguf.version,
        "metadata_entries": gguf.metadata_count,
        "tensor_count": gguf.tensor_count,
        "geometry": observed,
        "routed_down_tensor_count": len(down_tensors),
        "routed_down_tensors": down_tensors,
        "failures": failures,
        "payload_dequantized": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=REPO_ROOT / "Qwen3.6-35B-A3B-Q8_0.gguf")
    args = parser.parse_args()
    result = audit_geometry(args.model)
    write_json(WORK_DIR / "provenance" / "model_geometry.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
