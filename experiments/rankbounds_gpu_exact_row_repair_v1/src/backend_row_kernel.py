"""Pinned llama.cpp sparse Q8-row reference and genuine equality audit.

This module is an *offline CPU scientific reference*.  It calls the exact
Q8_0 activation quantizer and Q8_0 x Q8_0 AVX2/FMA dot routine from the pinned
llama.cpp source.  It is deliberately excluded from the intended deployment
call graph, where the same arithmetic must run in GPU kernel 5.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from common import EXPECTED_MODEL_SHA256, REPO_ROOT, SOURCE_COMMIT, WORK_DIR, make_run_directory, run_git, sha256_file, utc_now, write_csv, write_json, write_text


TRACE_MANIFEST_SHA256 = "915e187e0cea5f5dd6db4384dd0061acbd4d70cb491c5eab47df03ca9488aeee"
CAPTURE_MAP_SHA256 = "2c91822a951bbc7d5f54a83e0d6b7257320724c64e061a7d2e1c9a819b43045b"
GRAPH_SHA256 = "0710daae69e4065fc41a54040b2e8bd79377b22af68b754272062941f2d0560d"
LLAMA_COMMIT = "0e4a0362239713ea95a6864a17a8de4b0ad90d62"

TRACE_DIR = REPO_ROOT / "experiments" / "rankbounds_k2_signed_directional_v1" / "traces" / "k2_smoke" / "replay-inputs-20260802-01" / "enabled"
SOURCE_SRC = REPO_ROOT / "experiments" / "rankbounds_k2_signed_directional_v1" / "src"
MODEL_PATH = REPO_ROOT / "Qwen3.6-35B-A3B-Q8_0.gguf"
ORIGINAL_SOURCE = REPO_ROOT / "rankbounds_codex_pack_real_qwen_v2"
VENDOR_LLAMA = WORK_DIR / "vendor" / "llama.cpp"
EXECUTABLE = WORK_DIR / "build" / "q8_row_backend" / ("q8_row_backend.exe" if os.name == "nt" else "q8_row_backend")


LAYER_ORDINALS: dict[int, dict[str, int]] = {
    38: {
        "route": 3656,
        "weights": 3661,
        "x_down": 3666,
        "down": 3667,
        "aggregate": 3683,
        "shared": 3690,
        "moe_output": 3691,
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
        "moe_output": 3771,
        "residual": 3729,
        "hidden": 3772,
    },
}


def _f32_bits(values: np.ndarray) -> np.ndarray:
    array = np.ascontiguousarray(values, dtype=np.float32)
    return array.view(np.uint32)


def _ordered_i32(bits: np.ndarray) -> np.ndarray:
    signed = np.asarray(bits, dtype=np.uint32)
    return np.where((signed & np.uint32(0x80000000)) != 0, ~signed, signed | np.uint32(0x80000000)).astype(np.uint32)


def max_ulp(left: np.ndarray, right: np.ndarray) -> int:
    a = _ordered_i32(_f32_bits(left))
    b = _ordered_i32(_f32_bits(right))
    delta = np.where(a >= b, a.astype(np.uint64) - b.astype(np.uint64), b.astype(np.uint64) - a.astype(np.uint64))
    return int(delta.max(initial=0))


def _require_backend() -> None:
    if not EXECUTABLE.is_file():
        raise FileNotFoundError(f"pinned backend helper is not built: {EXECUTABLE}")
    observed = subprocess.check_output(
        ["git", "-C", str(VENDOR_LLAMA), "rev-parse", "HEAD"],
        text=True,
        encoding="utf-8",
    ).strip()
    if observed != LLAMA_COMMIT:
        raise RuntimeError(f"vendor llama.cpp commit differs: {observed}")


def native_q8_rows(
    raw_blocks: np.ndarray,
    activation: np.ndarray,
    scratch: Path,
    *,
    label: str,
) -> np.ndarray:
    """Run exact pinned CPU row dots as a scientific reference."""

    _require_backend()
    blocks = np.ascontiguousarray(raw_blocks)
    x = np.ascontiguousarray(activation, dtype=np.dtype("<f4")).reshape(-1)
    if blocks.ndim != 2 or blocks.shape[1] != 16 or blocks.dtype.itemsize != 34:
        raise ValueError("raw Q8 rows must have shape [rows,16] and 34-byte blocks")
    if x.shape != (512,) or not np.all(np.isfinite(x)):
        raise ValueError("activation must be finite float32[512]")
    scratch.mkdir(parents=True, exist_ok=True)
    weights_path = scratch / f"{label}.q8_rows.bin"
    activation_path = scratch / f"{label}.activation.f32"
    output_path = scratch / f"{label}.output.f32"
    blocks.tofile(weights_path)
    x.tofile(activation_path)
    completed = subprocess.run(
        [str(EXECUTABLE), str(blocks.shape[0]), str(weights_path), str(activation_path), str(output_path)],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"native Q8 helper failed ({completed.returncode}): {completed.stderr}")
    expected_bytes = blocks.shape[0] * 4
    if output_path.stat().st_size != expected_bytes:
        raise RuntimeError("native Q8 helper returned an invalid byte count")
    result = np.fromfile(output_path, dtype=np.dtype("<f4"))
    if result.shape != (blocks.shape[0],) or not np.all(np.isfinite(result)):
        raise RuntimeError("native Q8 helper returned invalid values")
    return result


def route_left_fold_f32(expert_down: np.ndarray, routing_weights: np.ndarray) -> np.ndarray:
    down = np.asarray(expert_down, dtype=np.float32)
    weights = np.asarray(routing_weights, dtype=np.float32).reshape(-1)
    if down.ndim != 2 or down.shape[1] != weights.size:
        raise ValueError("expert_down must be [rows,slots]")
    weighted = [np.multiply(down[:, slot], weights[slot], dtype=np.float32) for slot in range(weights.size)]
    aggregate = weighted[0].copy()
    for slot in range(1, weights.size):
        aggregate = np.add(aggregate, weighted[slot], dtype=np.float32)
    return aggregate


def residual_add_order_f32(routed: np.ndarray, shared: np.ndarray, residual: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    moe_output = np.add(np.asarray(routed, dtype=np.float32), np.asarray(shared, dtype=np.float32), dtype=np.float32)
    hidden = np.add(moe_output, np.asarray(residual, dtype=np.float32), dtype=np.float32)
    return moe_output, hidden


def _capture() -> Any:
    if str(SOURCE_SRC) not in sys.path:
        sys.path.insert(0, str(SOURCE_SRC))
    from raw_capture_assembler import assemble_raw_capture

    return assemble_raw_capture(
        TRACE_DIR,
        expected_manifest_sha256=TRACE_MANIFEST_SHA256,
        expected_model_sha256=EXPECTED_MODEL_SHA256,
        expected_capture_map_sha256=CAPTURE_MAP_SHA256,
        expected_graph_sha256=GRAPH_SHA256,
    )


def audit_genuine(run_id: str = "backend-row-audit-20260802-01") -> dict[str, Any]:
    if str(ORIGINAL_SOURCE) not in sys.path:
        sys.path.insert(0, str(ORIGINAL_SOURCE))
    from rankbounds.q8_store import Q8Store

    capture = _capture()
    store = Q8Store(MODEL_PATH)
    run_dir = make_run_directory("backend_row_audit", run_id)
    scratch = run_dir / "checkpoints" / "native_io"
    expert_rows: list[dict[str, Any]] = []
    vector_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []

    for layer, ordinals in LAYER_ORDINALS.items():
        route = capture.load_ordinal(0, ordinals["route"]).reshape(-1).astype(np.int32)
        weights = capture.load_ordinal(0, ordinals["weights"]).reshape(-1).astype(np.float32)
        x_down = capture.load_ordinal(0, ordinals["x_down"])[..., 0, 0].astype(np.float32)
        captured_down = capture.load_ordinal(0, ordinals["down"])[..., 0, 0].astype(np.float32)
        recomputed_down = np.empty_like(captured_down)
        tensor = store.routed_tensor(layer, "down")
        for slot, expert_id in enumerate(route.tolist()):
            with store.expert(tensor, int(expert_id)) as view:
                values = native_q8_rows(
                    view.raw_blocks,
                    x_down[:, slot],
                    scratch,
                    label=f"L{layer:02d}-S{slot:02d}-E{expert_id:03d}",
                )
            recomputed_down[:, slot] = values
            equal = np.array_equal(_f32_bits(values), _f32_bits(captured_down[:, slot]))
            absolute = np.abs(values.astype(np.float64) - captured_down[:, slot].astype(np.float64))
            expert_rows.append(
                {
                    "run_id": run_id,
                    "source_commit": SOURCE_COMMIT,
                    "model_sha": EXPECTED_MODEL_SHA256,
                    "trace_sha": TRACE_MANIFEST_SHA256,
                    "split": "smoke",
                    "sequence": "replay-inputs-20260802-01",
                    "token": 0,
                    "layer": layer,
                    "slot": slot,
                    "expert": int(expert_id),
                    "selected_expert_set_order": ";".join(map(str, route.tolist())),
                    "evidence_grade": "GRADE A backend diagnostic / Grade-C row-contract test",
                    "target_dtype": "float32",
                    "rows": 2048,
                    "exact_rows": int(np.count_nonzero(_f32_bits(values) == _f32_bits(captured_down[:, slot]))),
                    "exact_match": equal,
                    "maximum_absolute_error": float(absolute.max(initial=0.0)),
                    "maximum_ulp": max_ulp(values, captured_down[:, slot]),
                    "heldout_opened": False,
                }
            )
            if not equal:
                for row in np.flatnonzero(_f32_bits(values) != _f32_bits(captured_down[:, slot]))[:64]:
                    failure_rows.append(
                        {
                            "layer": layer,
                            "slot": slot,
                            "expert": int(expert_id),
                            "row": int(row),
                            "observed": float(values[row]),
                            "authoritative": float(captured_down[row, slot]),
                            "observed_bits": int(_f32_bits(values[row]).reshape(-1)[0]),
                            "authoritative_bits": int(_f32_bits(captured_down[row, slot]).reshape(-1)[0]),
                        }
                    )

        recomputed_aggregate = route_left_fold_f32(recomputed_down, weights)
        captured_aggregate = capture.load_ordinal(0, ordinals["aggregate"]).reshape(-1).astype(np.float32)
        captured_shared = capture.load_ordinal(0, ordinals["shared"]).reshape(-1).astype(np.float32)
        captured_residual = capture.load_ordinal(0, ordinals["residual"]).reshape(-1).astype(np.float32)
        recomputed_moe, recomputed_hidden = residual_add_order_f32(recomputed_aggregate, captured_shared, captured_residual)
        captured_moe = capture.load_ordinal(0, ordinals["moe_output"]).reshape(-1).astype(np.float32)
        captured_hidden = capture.load_ordinal(0, ordinals["hidden"]).reshape(-1).astype(np.float32)
        for stage, observed, reference in (
            ("routed_aggregate", recomputed_aggregate, captured_aggregate),
            ("routed_plus_shared", recomputed_moe, captured_moe),
            ("post_residual_hidden", recomputed_hidden, captured_hidden),
        ):
            equal_bits = _f32_bits(observed) == _f32_bits(reference)
            vector_rows.append(
                {
                    "run_id": run_id,
                    "source_commit": SOURCE_COMMIT,
                    "model_sha": EXPECTED_MODEL_SHA256,
                    "trace_sha": TRACE_MANIFEST_SHA256,
                    "split": "smoke",
                    "sequence": "replay-inputs-20260802-01",
                    "token": 0,
                    "layer": layer,
                    "stage": stage,
                    "selected_expert_set_order": ";".join(map(str, route.tolist())),
                    "evidence_grade": "GRADE A backend diagnostic / Grade-C row-contract test",
                    "target_dtype": "float32",
                    "coordinates": 2048,
                    "exact_coordinates": int(np.count_nonzero(equal_bits)),
                    "exact_match": bool(np.all(equal_bits)),
                    "maximum_absolute_error": float(np.max(np.abs(observed.astype(np.float64) - reference.astype(np.float64)))),
                    "maximum_ulp": max_ulp(observed, reference),
                    "heldout_opened": False,
                }
            )

    expert_fields = list(expert_rows[0])
    vector_fields = list(vector_rows[0])
    write_csv(run_dir / "tables" / "backend_row_equality.csv", expert_fields, expert_rows)
    write_csv(run_dir / "tables" / "backend_vector_equality.csv", vector_fields, vector_rows)
    write_csv(run_dir / "failures" / "backend_row_failures.csv", list(failure_rows[0]) if failure_rows else ["layer", "slot", "expert", "row", "observed", "authoritative", "observed_bits", "authoritative_bits"], failure_rows)

    status = "pass" if all(row["exact_match"] for row in expert_rows + vector_rows) and not failure_rows else "fail"
    summary = {
        "schema": "rankbounds-gpu-exact-row-backend-audit-v1",
        "run_id": run_id,
        "generated_utc": utc_now(),
        "status": status,
        "evidence_boundary": "offline CPU reproduction of pinned backend arithmetic; not intended-runtime CPU matmul",
        "source_commit": SOURCE_COMMIT,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "trace_manifest_sha256": TRACE_MANIFEST_SHA256,
        "llama_cpp_commit": LLAMA_COMMIT,
        "llama_vendor_head": subprocess.check_output(["git", "-C", str(VENDOR_LLAMA), "rev-parse", "HEAD"], text=True).strip(),
        "helper_sha256": sha256_file(EXECUTABLE),
        "helper_source_sha256": sha256_file(Path(__file__).parent / "native" / "q8_row_backend.c"),
        "build_contract": "AVX2,FMA,F16C;AVX-VNNI=OFF;AVX512=OFF;GGML_CPU_REPACK=OFF;single-row nrc=1",
        "target_dtype": "float32",
        "layers": [38, 39],
        "expert_row_vectors": len(expert_rows),
        "expert_row_vectors_exact": sum(bool(row["exact_match"]) for row in expert_rows),
        "expert_coordinates": sum(int(row["rows"]) for row in expert_rows),
        "expert_coordinates_exact": sum(int(row["exact_rows"]) for row in expert_rows),
        "aggregate_and_hidden_vectors": len(vector_rows),
        "aggregate_and_hidden_vectors_exact": sum(bool(row["exact_match"]) for row in vector_rows),
        "failure_rows_recorded": len(failure_rows),
        "heldout_opened": False,
    }
    write_json(run_dir / "resolved_config.json", {"run_id": run_id, "layers": [38, 39], "target_dtype": "float32", "llama_cpp_commit": LLAMA_COMMIT})
    write_json(run_dir / "provenance.json", summary)
    write_json(run_dir / "summary.json", summary)
    write_text(run_dir / "STATUS.md", f"# Status\n\n- backend row audit: `{status}`\n- intended-runtime CPU matmul: `forbidden and absent from deployment model`\n")
    write_text(run_dir / "REPORT.md", "# Pinned backend row audit\n\n" + ("All selected Q8_0 DOWN rows, routed reductions, shared additions, and residual additions matched the captured float32 words exactly.\n" if status == "pass" else "One or more pinned backend row or vector comparisons failed; Grade C is blocked.\n"))
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("audit-genuine",))
    parser.add_argument("--run-id", default="backend-row-audit-20260802-01")
    arguments = parser.parse_args(argv)
    result = audit_genuine(arguments.run_id)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
