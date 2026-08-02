"""Export the authenticated L38/L39 DOWN pilot as a compact static package.

This is host-side *static row packing*.  It reads the immutable GGUF and the
authenticated capture, but performs no expert matrix/vector arithmetic.  The
result is the DMA source for :mod:`runpod_gpu_pilot`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from common import EXPECTED_MODEL_SHA256, REPO_ROOT, SOURCE_COMMIT, WORK_DIR, sha256_file, utc_now
from source_adapter import EXPECTED_TRACE_MANIFEST_SHA256, authenticate_trace


ORIGINAL_SOURCE = REPO_ROOT / "rankbounds_codex_pack_real_qwen_v2"
MODEL_PATH = REPO_ROOT / "Qwen3.6-35B-A3B-Q8_0.gguf"

LAYER_ORDINALS: dict[int, dict[str, int]] = {
    38: {
        "route": 3656,
        "weights": 3661,
        "x_down": 3666,
        "down": 3667,
        "aggregate": 3683,
        "shared": 3690,
        "residual": 3649,
        "hidden": 3692,
    },
    39: {
        "route": 3736,
        "weights": 3741,
        "x_down": 3746,
        "down": 3747,
        "aggregate": 3763,
        "shared": 3770,
        "residual": 3729,
        "hidden": 3772,
    },
}


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(b"\0")
    digest.update(json.dumps(array.shape, separators=(",", ":")).encode("ascii"))
    digest.update(b"\0")
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def export_package(output: Path, manifest_path: Path) -> dict[str, Any]:
    if str(ORIGINAL_SOURCE) not in sys.path:
        sys.path.insert(0, str(ORIGINAL_SOURCE))
    from rankbounds.q8_store import Q8Store

    trace = authenticate_trace()
    store = Q8Store(MODEL_PATH)
    layers = np.asarray(sorted(LAYER_ORDINALS), dtype=np.int32)
    layer_count = len(layers)
    routes = np.empty((layer_count, 8), dtype=np.int32)
    routing_weights = np.empty((layer_count, 8), dtype=np.float32)
    activations = np.empty((layer_count, 8, 512), dtype=np.float32)
    codes = np.empty((layer_count, 8, 2048, 16, 32), dtype=np.int8)
    scale_bits = np.empty((layer_count, 8, 2048, 16), dtype=np.uint16)
    captured_down = np.empty((layer_count, 8, 2048), dtype=np.float32)
    captured_aggregate = np.empty((layer_count, 2048), dtype=np.float32)
    shared = np.empty((layer_count, 2048), dtype=np.float32)
    residual = np.empty((layer_count, 2048), dtype=np.float32)
    captured_hidden = np.empty((layer_count, 2048), dtype=np.float32)
    selected_sources: list[dict[str, Any]] = []

    for layer_index, layer_value in enumerate(layers.tolist()):
        ordinals = LAYER_ORDINALS[int(layer_value)]
        route = trace.load_tensor(ordinals["route"]).reshape(8).astype(np.int32, copy=False)
        weights = trace.load_tensor(ordinals["weights"]).reshape(8).astype(np.float32, copy=False)
        x_down = trace.load_tensor(ordinals["x_down"]).reshape(8, 512).astype(np.float32, copy=False)
        down = trace.load_tensor(ordinals["down"]).reshape(8, 2048).astype(np.float32, copy=False)
        routes[layer_index] = route
        routing_weights[layer_index] = weights
        activations[layer_index] = x_down
        captured_down[layer_index] = down
        captured_aggregate[layer_index] = trace.load_tensor(ordinals["aggregate"]).reshape(2048)
        shared[layer_index] = trace.load_tensor(ordinals["shared"]).reshape(2048)
        residual[layer_index] = trace.load_tensor(ordinals["residual"]).reshape(2048)
        captured_hidden[layer_index] = trace.load_tensor(ordinals["hidden"]).reshape(2048)
        tensor = store.routed_tensor(int(layer_value), "down")
        for slot, expert_id in enumerate(route.tolist()):
            with store.expert(tensor, int(expert_id)) as view:
                codes[layer_index, slot] = np.asarray(view.codes)
                scale_bits[layer_index, slot] = np.asarray(view.scale_bits)
                metadata = store.tensor_metadata(int(layer_value), int(expert_id), "down")
            selected_sources.append(
                {
                    "layer": int(layer_value),
                    "slot": slot,
                    "expert": int(expert_id),
                    "tensor_name": metadata["tensor_name"],
                    "file_offset": int(metadata["file_offset"]),
                    "encoded_bytes": int(metadata["encoded_bytes"]),
                    "codes_sha256": _array_sha256(codes[layer_index, slot]),
                    "scale_bits_sha256": _array_sha256(scale_bits[layer_index, slot]),
                }
            )

    arrays = {
        "layers": layers,
        "routes": routes,
        "routing_weights": routing_weights,
        "activations": activations,
        "codes": codes,
        "scale_bits": scale_bits,
        "captured_down": captured_down,
        "captured_aggregate": captured_aggregate,
        "shared": shared,
        "residual": residual,
        "captured_hidden": captured_hidden,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, output)
    manifest = {
        "schema": "rankbounds-gpu-exact-row-pilot-input-v1",
        "generated_utc": utc_now(),
        "status": "authenticated_static_pack",
        "source_commit": SOURCE_COMMIT,
        "model_path_read_only": str(MODEL_PATH),
        "model_sha256": EXPECTED_MODEL_SHA256,
        "trace_manifest_sha256": EXPECTED_TRACE_MANIFEST_SHA256,
        "trace_authentication_status": trace.authentication["status"],
        "layers": layers.tolist(),
        "selected_expert_order": routes.tolist(),
        "npz_path": str(output),
        "npz_bytes": output.stat().st_size,
        "npz_sha256": sha256_file(output),
        "array_sha256": {name: _array_sha256(value) for name, value in arrays.items()},
        "array_shapes": {name: list(value.shape) for name, value in arrays.items()},
        "array_dtypes": {name: value.dtype.str for name, value in arrays.items()},
        "selected_q8_sources": selected_sources,
        "host_work_classification": "static source authentication and row packing only",
        "cpu_expert_matrix_arithmetic": False,
        "heldout_opened": False,
    }
    _write_json(manifest_path, manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=WORK_DIR / "artifacts" / "gpu_pilot" / "l38_l39_selected_q8.npz",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=WORK_DIR / "artifacts" / "gpu_pilot" / "l38_l39_selected_q8.manifest.json",
    )
    arguments = parser.parse_args(argv)
    manifest = export_package(arguments.output.resolve(), arguments.manifest.resolve())
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
