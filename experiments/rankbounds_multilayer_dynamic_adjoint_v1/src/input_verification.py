"""Read-only GGUF geometry and authenticated-manifest verification."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys


MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def verify(work: Path) -> dict[str, object]:
    repo = work.parents[1]
    model_path = repo / "Qwen3.6-35B-A3B-Q8_0.gguf"
    parser = _load(
        "rbm_multilayer_input_verification_gguf",
        repo
        / "experiments"
        / "rankbounds_token_certification_v1"
        / "src"
        / "rankbounds_nvme"
        / "gguf.py",
    )
    gguf = parser.read_gguf(model_path)
    expected_metadata = {
        "qwen35moe.block_count": 40,
        "qwen35moe.embedding_length": 2048,
        "qwen35moe.expert_count": 256,
        "qwen35moe.expert_used_count": 8,
        "qwen35moe.expert_feed_forward_length": 512,
    }
    metadata = {key: gguf.metadata.get(key) for key in expected_metadata}
    failures = [
        f"{key}: observed {metadata[key]!r}, expected {expected!r}"
        for key, expected in expected_metadata.items()
        if metadata[key] != expected
    ]
    tensor_rows = []
    expected_shapes = {
        "gate": (2048, 512, 256),
        "up": (2048, 512, 256),
        "down": (512, 2048, 256),
    }
    for layer in range(40):
        for projection, shape in expected_shapes.items():
            name = f"blk.{layer}.ffn_{projection}_exps.weight"
            tensor = gguf.tensor(name)
            valid = tensor.dimensions == shape and tensor.type_name == "Q8_0"
            if not valid:
                failures.append(
                    f"{name}: {tensor.dimensions}/{tensor.type_name}, expected {shape}/Q8_0"
                )
            tensor_rows.append(
                {
                    "layer": layer,
                    "projection": projection,
                    "tensor": name,
                    "dimensions": list(tensor.dimensions),
                    "logical_matrix_shape": [512, 2048] if projection != "down" else [2048, 512],
                    "experts": tensor.dimensions[-1],
                    "ggml_type": tensor.type_name,
                    "encoded_bytes_all_experts": tensor.encoded_nbytes,
                    "encoded_bytes_per_expert": tensor.encoded_nbytes // 256,
                    "status": "pass" if valid else "fail",
                }
            )
    output = gguf.tensor("output.weight")
    output_valid = output.dimensions == (2048, 248320) and output.type_name == "Q8_0"
    if not output_valid:
        failures.append(
            f"output.weight: {output.dimensions}/{output.type_name}, expected (2048, 248320)/Q8_0"
        )
    model_provenance = json.loads(
        (work / "provenance" / "model_verification.json").read_text(encoding="utf-8")
    )
    trace_provenance = json.loads(
        (work / "provenance" / "trace_verification.json").read_text(encoding="utf-8")
    )
    if model_provenance.get("sha256") != MODEL_SHA or model_provenance.get("passed") is not True:
        failures.append("full-file model SHA provenance is not passing")
    if int(trace_provenance.get("file_count", 0)) != 129:
        failures.append("trace manifest file count differs from authenticated corpus")
    payload: dict[str, object] = {
        "schema": "rankbounds-multilayer-input-verification-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "pass" if not failures else "fail",
        "model_path": str(model_path),
        "model_sha256": model_provenance.get("sha256"),
        "model_sha_full_file_hashed": model_provenance.get("full_file_hashed"),
        "metadata": metadata,
        "tensor_count": len(gguf.tensors),
        "routed_tensor_count": len(tensor_rows),
        "routed_tensors": tensor_rows,
        "output_tensor": {
            "dimensions": list(output.dimensions),
            "logical_matrix_shape": [248320, 2048],
            "ggml_type": output.type_name,
            "encoded_bytes": output.encoded_nbytes,
            "status": "pass" if output_valid else "fail",
        },
        "trace_aggregate_sha256": trace_provenance.get("aggregate_sha256"),
        "trace_file_count": trace_provenance.get("file_count"),
        "failures": failures,
        "test_opened": False,
    }
    if failures:
        raise RuntimeError("; ".join(failures))
    _write(work / "provenance" / "model_geometry.json", payload)
    run = work / "runs" / "input_verification"
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run / name).mkdir(parents=True, exist_ok=True)
    _write(run / "summary.json", payload)
    _write(
        run / "resolved_config.json",
        {"model_sha256": MODEL_SHA, "read_only_gguf": True, "test_opened": False},
    )
    _write(
        run / "provenance.json",
        {
            "model_verification_sha256": hashlib.sha256(
                (work / "provenance" / "model_verification.json").read_bytes()
            ).hexdigest(),
            "trace_verification_sha256": hashlib.sha256(
                (work / "provenance" / "trace_verification.json").read_bytes()
            ).hexdigest(),
            "test_opened": False,
        },
    )
    (run / "STATUS.md").write_text("# Status\n\nInput geometry verification passed.\n", encoding="utf-8")
    (run / "REPORT.md").write_text(
        "# Input verification\n\nThe read-only GGUF tensor table confirms 40 layers, "
        "256 routed experts, top-8 routing, widths 2048/512, 248,320 output rows, "
        "and Q8_0 gate/up/down tensors at every layer.\n",
        encoding="utf-8",
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.work_dir.resolve()), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
