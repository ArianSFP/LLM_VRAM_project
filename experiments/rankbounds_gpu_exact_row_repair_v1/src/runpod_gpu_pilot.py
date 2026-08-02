"""PyTorch CUDA pilot for nested exact-row repair on authenticated L38/L39.

All expert row arithmetic, routed aggregation, interval diagnostics, mask
compaction, and exact-continuous Q8 fallback execute on CUDA.  NumPy is used
only to authenticate/load the static NPZ DMA source and serialize downloaded
diagnostic counters.  The norm reductions are ordinary CUDA float64 followed
by a one-ULP expansion; they are *not directed-rounding certificates*.
Consequently every sealing result from this prototype is explicitly Grade-A/
GPU diagnostic until checked against the CPU directed-bound reference.

This script is a numerical proof-of-concept, not a production-throughput
kernel implementation.  PyTorch may issue multiple kernels for one logical
stage, so its timings must not be reported as production kernel timings.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Sequence, TypeVar

import numpy as np
import torch


EXPECTED_SCHEMA = "rankbounds-gpu-exact-row-pilot-input-v1"
BLOCK_WIDTHS = (512, 256, 128, 64, 32, 16, 8, 4, 2, 1)
STAGE_BITS = {"R0": 2, "D4": 4, "D6": 6}
T = TypeVar("T")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(b"\0")
    digest.update(json.dumps(array.shape, separators=(",", ":")).encode("ascii"))
    digest.update(b"\0")
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _csv_write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("CSV output cannot be empty")
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _load_authenticated_package(npz_path: Path, manifest_path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != EXPECTED_SCHEMA or manifest.get("status") != "authenticated_static_pack":
        raise RuntimeError("pilot input manifest schema/status mismatch")
    observed = _sha256_file(npz_path)
    if observed != manifest.get("npz_sha256"):
        raise RuntimeError("pilot NPZ SHA-256 mismatch")
    with np.load(npz_path, allow_pickle=False) as archive:
        arrays = {name: np.array(archive[name], copy=True, order="C") for name in archive.files}
    expected_hashes = manifest.get("array_sha256")
    if set(arrays) != set(expected_hashes):
        raise RuntimeError("pilot NPZ array set mismatch")
    for name, value in arrays.items():
        if _array_sha256(value) != expected_hashes[name]:
            raise RuntimeError(f"pilot array SHA-256 mismatch: {name}")
    expected = {
        "layers": ((2,), np.dtype("<i4")),
        "routes": ((2, 8), np.dtype("<i4")),
        "routing_weights": ((2, 8), np.dtype("<f4")),
        "activations": ((2, 8, 512), np.dtype("<f4")),
        "codes": ((2, 8, 2048, 16, 32), np.dtype("i1")),
        "scale_bits": ((2, 8, 2048, 16), np.dtype("<u2")),
        "captured_down": ((2, 8, 2048), np.dtype("<f4")),
        "captured_aggregate": ((2, 2048), np.dtype("<f4")),
        "shared": ((2, 2048), np.dtype("<f4")),
        "residual": ((2, 2048), np.dtype("<f4")),
        "captured_hidden": ((2, 2048), np.dtype("<f4")),
    }
    for name, (shape, dtype) in expected.items():
        if arrays[name].shape != shape or arrays[name].dtype != dtype:
            raise RuntimeError(f"pilot array contract mismatch: {name}")
    return arrays, manifest


def _event_call(function: Callable[[], T]) -> tuple[T, float]:
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    result = function()
    stop.record()
    stop.synchronize()
    return result, float(start.elapsed_time(stop))


def _decode_scale_bits_on_cuda(bits: torch.Tensor) -> torch.Tensor:
    if bits.device.type != "cuda" or bits.dtype != torch.uint16:
        raise TypeError("scale bits must be CUDA uint16")
    return bits.view(torch.float16).to(torch.float64)


def _nested_code_centre(codes: torch.Tensor, total_bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    if codes.device.type != "cuda" or codes.dtype != torch.int8 or total_bits not in (2, 4, 6, 8):
        raise TypeError("nested codes require CUDA int8 and P2/P4/P6/P8")
    raw = torch.bitwise_and(codes.to(torch.int16), 255)
    remaining = 8 - total_bits
    cell_width = 1 << remaining
    prefix = torch.bitwise_right_shift(raw, remaining)
    unsigned_start = prefix * cell_width
    signed_start = torch.where(unsigned_start >= 128, unsigned_start - 256, unsigned_start)
    radius_units = (cell_width - 1) / 2.0
    centre = signed_start.to(torch.float64) + radius_units
    tail = codes.to(torch.float64) - centre
    return centre, tail


def _left_fold_routed(expert_rows: torch.Tensor, routing: torch.Tensor) -> torch.Tensor:
    if expert_rows.shape[-2] != 8 or routing.shape[-1] != 8:
        raise ValueError("selected route must contain eight ordered experts")
    result = expert_rows[..., 0, :] * routing[..., 0, None]
    for slot in range(1, 8):
        result = result + expert_rows[..., slot, :] * routing[..., slot, None]
    return result


def _row_dots(weights: torch.Tensor, activations: torch.Tensor) -> torch.Tensor:
    # [L,E,R,K] x [L,E,K] -> [L,E,R], entirely on CUDA.
    return torch.sum(weights * activations[:, :, None, :], dim=-1)


def _diagnostic_radius(
    tail_weights: torch.Tensor,
    activations: torch.Tensor,
    routing: torch.Tensor,
    block_width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    layer_count, experts, rows, width = tail_weights.shape
    if width != 512 or 512 % block_width:
        raise ValueError("invalid block width")
    block_count = 512 // block_width
    tails = tail_weights.reshape(layer_count, experts, rows, block_count, block_width)
    x_blocks = activations.reshape(layer_count, experts, block_count, block_width)
    row_norms = torch.sqrt(torch.sum(tails * tails, dim=-1))
    x_norms = torch.sqrt(torch.sum(x_blocks * x_blocks, dim=-1))
    contributions = row_norms * x_norms[:, :, None, :] * torch.abs(routing)[:, :, None, None]
    radius = torch.sum(contributions, dim=(1, 3))
    # One final upward step is a useful diagnostic guard, but is explicitly
    # not a proof of directed containment through the preceding reductions.
    radius = torch.nextafter(radius, torch.full_like(radius, torch.inf))
    return radius, contributions


def _f32_bits(values: torch.Tensor) -> torch.Tensor:
    return values.contiguous().view(torch.int32)


def _rounding_cell_test(centre: torch.Tensor, radius: torch.Tensor) -> dict[str, torch.Tensor]:
    """Vectorized binary32 cell membership on CUDA, including signed zero."""

    if centre.dtype != torch.float64 or radius.dtype != torch.float64:
        raise TypeError("rounding-cell diagnostic requires float64 CUDA centre/radius")
    lower = torch.nextafter(centre - radius, torch.full_like(centre, -torch.inf))
    upper = torch.nextafter(centre + radius, torch.full_like(centre, torch.inf))
    word = centre.to(torch.float32)
    bits = _f32_bits(word)
    word64 = word.to(torch.float64)
    previous = torch.nextafter(word, torch.full_like(word, -torch.inf)).to(torch.float64)
    following = torch.nextafter(word, torch.full_like(word, torch.inf)).to(torch.float64)
    cell_lower = previous + 0.5 * (word64 - previous)
    cell_upper = word64 + 0.5 * (following - word64)
    even = torch.bitwise_and(bits, 1) == 0
    lower_closed = even.clone()
    upper_closed = even.clone()

    zero = word64 == 0.0
    negative_zero = zero & (bits < 0)
    positive_zero = zero & ~negative_zero
    smallest_subnormal_half = torch.tensor(2.0**-150, dtype=torch.float64, device=centre.device)
    cell_lower = torch.where(negative_zero, -smallest_subnormal_half, cell_lower)
    cell_upper = torch.where(negative_zero, torch.tensor(-0.0, dtype=torch.float64, device=centre.device), cell_upper)
    lower_closed = torch.where(negative_zero, torch.ones_like(lower_closed), lower_closed)
    upper_closed = torch.where(negative_zero, torch.zeros_like(upper_closed), upper_closed)
    cell_lower = torch.where(positive_zero, torch.tensor(0.0, dtype=torch.float64, device=centre.device), cell_lower)
    cell_upper = torch.where(positive_zero, smallest_subnormal_half, cell_upper)
    lower_closed = torch.where(positive_zero, torch.ones_like(lower_closed), lower_closed)
    upper_closed = torch.where(positive_zero, torch.ones_like(upper_closed), upper_closed)

    lower_ok = (lower > cell_lower) | ((lower == cell_lower) & lower_closed)
    upper_ok = (upper < cell_upper) | ((upper == cell_upper) & upper_closed)
    finite = torch.isfinite(lower) & torch.isfinite(upper) & torch.isfinite(word64)
    sealed = finite & lower_ok & upper_ok
    clearance = torch.minimum(centre - cell_lower, cell_upper - centre)
    return {
        "sealed": sealed,
        "word": word,
        "bits": bits,
        "lower": lower,
        "upper": upper,
        "clearance": clearance,
        "slack": clearance - radius,
    }


def _bits_equal(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return _f32_bits(left.to(torch.float32)) == _f32_bits(right.to(torch.float32))


def _nvidia_smi() -> str:
    try:
        return subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,driver_version,memory.total,pci.bus_id",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=10,
        ).strip()
    except Exception as error:  # pragma: no cover - environment dependent
        return f"unavailable: {type(error).__name__}: {error}"


def run_pilot(npz_path: Path, manifest_path: Path, output_dir: Path, run_id: str) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; fail closed rather than run expert arithmetic on CPU")
    arrays, input_manifest = _load_authenticated_package(npz_path, manifest_path)
    torch.set_grad_enabled(False)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    started = time.time()
    transfer_start = time.perf_counter()
    host_buffers: dict[str, torch.Tensor] = {}

    def upload(name: str, dtype: torch.dtype | None = None) -> torch.Tensor:
        host = torch.from_numpy(arrays[name]).pin_memory()
        host_buffers[name] = host
        return host.to(device=device, dtype=dtype, non_blocking=True)

    codes = upload("codes")
    scale_bits = upload("scale_bits")
    activations = upload("activations", torch.float64)
    routing = upload("routing_weights", torch.float64)
    shared = upload("shared", torch.float64)
    residual = upload("residual", torch.float64)
    captured_down = upload("captured_down")
    captured_aggregate = upload("captured_aggregate")
    captured_hidden = upload("captured_hidden")
    torch.cuda.synchronize()
    h2d_ms = (time.perf_counter() - transfer_start) * 1000.0

    scales, scale_decode_ms = _event_call(lambda: _decode_scale_bits_on_cuda(scale_bits))
    scale_expanded = scales[..., None]

    def exact_fallback() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q8_weights = codes.to(torch.float64) * scale_expanded
        q8_weights = q8_weights.reshape(2, 8, 2048, 512)
        expert = _row_dots(q8_weights, activations)
        aggregate = _left_fold_routed(expert, routing)
        hidden = (aggregate + shared) + residual
        return expert, aggregate, hidden

    (q8_expert, q8_aggregate, q8_hidden), q8_fallback_ms = _event_call(exact_fallback)
    q8_target_word = q8_hidden.to(torch.float32)
    backend_expert_match = _bits_equal(q8_expert, captured_down)
    backend_aggregate_match = _bits_equal(q8_aggregate, captured_aggregate)
    backend_match = _bits_equal(q8_target_word, captured_hidden)

    def sparse_exact_continuous_fallback(layer_index: int, row_indices: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Recompute complete selected Q8 rows for one compacted CUDA mask."""

        if row_indices.numel() == 0:
            return torch.empty(0, dtype=torch.float32, device=device), 0.0

        def compute() -> torch.Tensor:
            selected_codes = torch.index_select(codes[layer_index], 1, row_indices)
            selected_scales = torch.index_select(scales[layer_index], 1, row_indices)
            q8_weights = selected_codes.to(torch.float64) * selected_scales[..., None]
            count = row_indices.shape[0]
            q8_weights = q8_weights.reshape(8, count, 512)
            expert = torch.sum(q8_weights * activations[layer_index, :, None, :], dim=-1)
            aggregate = expert[0] * routing[layer_index, 0]
            for slot in range(1, 8):
                aggregate = aggregate + expert[slot] * routing[layer_index, slot]
            hidden = (
                aggregate + torch.index_select(shared[layer_index], 0, row_indices)
            ) + torch.index_select(residual[layer_index], 0, row_indices)
            return hidden.to(torch.float32)

        return _event_call(compute)

    result_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []
    fallback_rows: list[dict[str, Any]] = []
    masks_for_output: dict[str, np.ndarray] = {}
    layers_host = arrays["layers"].tolist()

    for block_width in BLOCK_WIDTHS:
        previous_h = torch.ones((2, 2048), dtype=torch.bool, device=device)
        previous_a = torch.ones((2, 2048), dtype=torch.bool, device=device)
        # Fail closed: the mixed vector starts unassigned.  Initialising it
        # from the target would make every unresolved coordinate compare equal
        # even if the sparse fallback were never merged.
        mixed_h = torch.empty_like(q8_target_word)
        assigned_h = torch.zeros_like(previous_h)
        for stage, total_bits in STAGE_BITS.items():
            def stage_compute() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                centre_units, tail_units = _nested_code_centre(codes, total_bits)
                centre_weights = (centre_units * scale_expanded).reshape(2, 8, 2048, 512)
                tail_weights = (tail_units * scale_expanded).reshape(2, 8, 2048, 512)
                expert_centres = _row_dots(centre_weights, activations)
                aggregate_centres = _left_fold_routed(expert_centres, routing)
                radii, _contributions = _diagnostic_radius(tail_weights, activations, routing, block_width)
                return expert_centres, aggregate_centres, radii, tail_weights

            (expert_centres, aggregate_centres, radii, _tail_weights), compute_ms = _event_call(stage_compute)

            def seal_compute() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
                aggregate_seal = _rounding_cell_test(aggregate_centres, radii)
                hidden_centres = (aggregate_centres + shared) + residual
                hidden_seal = _rounding_cell_test(hidden_centres, radii)
                return aggregate_seal, hidden_seal

            (aggregate_seal, hidden_seal), seal_ms = _event_call(seal_compute)
            raw_a = ~aggregate_seal["sealed"]
            raw_h = ~hidden_seal["sealed"]
            survivors_a = previous_a & raw_a
            survivors_h = previous_h & raw_h
            newly_a = previous_a & ~survivors_a
            newly_h = previous_h & ~survivors_h

            def compact() -> tuple[torch.Tensor, torch.Tensor]:
                return torch.nonzero(survivors_a, as_tuple=False), torch.nonzero(survivors_h, as_tuple=False)

            (compact_a, compact_h), compact_ms = _event_call(compact)
            containment_a = (q8_aggregate >= aggregate_seal["lower"]) & (q8_aggregate <= aggregate_seal["upper"])
            containment_h = (q8_hidden >= hidden_seal["lower"]) & (q8_hidden <= hidden_seal["upper"])
            false_a = newly_a & ~_bits_equal(aggregate_seal["word"], q8_aggregate)
            false_h = newly_h & ~_bits_equal(hidden_seal["word"], q8_hidden)
            mixed_h = torch.where(newly_h, hidden_seal["word"], mixed_h)
            assigned_h = assigned_h | newly_h

            for layer_index, layer in enumerate(layers_host):
                for location, seal, survivors, newly, containment, false in (
                    ("A", aggregate_seal, survivors_a, newly_a, containment_a, false_a),
                    ("H", hidden_seal, survivors_h, newly_h, containment_h, false_h),
                ):
                    ambiguous = int(survivors[layer_index].sum().item())
                    raw_ambiguous = int((~seal["sealed"][layer_index]).sum().item())
                    result_rows.append(
                        {
                            "run_id": run_id,
                            "layer": int(layer),
                            "stage": stage,
                            "precision_bits": total_bits,
                            "location": location,
                            "block_width": block_width,
                            "rows": 2048,
                            "raw_ambiguous_count": raw_ambiguous,
                            "ambiguous_count": ambiguous,
                            "ambiguity_fraction": ambiguous / 2048.0,
                            "newly_sealed_count": int(newly[layer_index].sum().item()),
                            "containment_failures": int((~containment[layer_index]).sum().item()),
                            "false_seals": int(false[layer_index].sum().item()),
                            "slack_min": float(seal["slack"][layer_index].min().item()),
                            "slack_p50": float(torch.quantile(seal["slack"][layer_index], 0.5).item()),
                            "slack_p95": float(torch.quantile(seal["slack"][layer_index], 0.95).item()),
                            "target_dtype": "float32",
                            "evidence_grade": "GRADE A GPU numerical diagnostic",
                            "directed_bound_validated": False,
                            "heldout_opened": False,
                        }
                    )
            timing_rows.append(
                {
                    "run_id": run_id,
                    "stage": stage,
                    "block_width": block_width,
                    "logical_layers": 2,
                    "logical_rows_per_layer": 2048,
                    "stage_compute_ms": compute_ms,
                    "cell_test_ms": seal_ms,
                    "mask_compaction_ms": compact_ms,
                    "aggregate_survivor_pairs": int(compact_a.shape[0]),
                    "hidden_survivor_pairs": int(compact_h.shape[0]),
                    "timing_scope": "PyTorch multi-kernel prototype; not production throughput",
                }
            )
            if block_width in (32, 1):
                masks_for_output[f"B{block_width}_{stage}_H"] = survivors_h.detach().cpu().numpy()
            previous_a = survivors_a
            previous_h = survivors_h

        # The complete Q8 exact-continuous row is fetched/recomputed on CUDA
        # for every D6 survivor.  Merge those words before auditing the full
        # vector; no coordinate is pre-populated from the target.
        for layer_index, layer in enumerate(layers_host):
            row_indices = torch.nonzero(previous_h[layer_index], as_tuple=False).reshape(-1)
            sparse_words, sparse_ms = sparse_exact_continuous_fallback(layer_index, row_indices)
            sparse_reference = torch.index_select(q8_target_word[layer_index], 0, row_indices)
            sparse_mismatches = int((~_bits_equal(sparse_words, sparse_reference)).sum().item())
            mixed_h[layer_index].index_copy_(0, row_indices, sparse_words)
            assigned_h[layer_index].index_fill_(0, row_indices, True)
            all_rows_accounted = bool(assigned_h[layer_index].all().item())
            if not all_rows_accounted:
                raise AssertionError("sealed/repaired CUDA merge omitted a hidden coordinate")
            mixed_mismatches = int(
                (~_bits_equal(mixed_h[layer_index], q8_target_word[layer_index])).sum().item()
            )
            fallback_rows.append(
                {
                    "run_id": run_id,
                    "layer": int(layer),
                    "block_width": block_width,
                    "d6_fallback_rows": int(previous_h[layer_index].sum().item()),
                    "logical_complete_q8_row_bytes": int(previous_h[layer_index].sum().item()) * 8 * 544,
                    "all_rows_accounted": all_rows_accounted,
                    "mixed_vector_mismatches": mixed_mismatches,
                    "sparse_fallback_mismatches": sparse_mismatches,
                    "sparse_fallback_ms": sparse_ms,
                    "q8_exact_continuous_fallback_device": "cuda:0",
                    "evidence_grade": "GRADE A GPU numerical diagnostic against a nominal continuous construction",
                    "heldout_opened": False,
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    tables = output_dir / "tables"
    checkpoints = output_dir / "checkpoints"
    logs = output_dir / "logs"
    plots = output_dir / "plots"
    failures = output_dir / "failures"
    for directory in (tables, checkpoints, logs, plots, failures):
        directory.mkdir(parents=True, exist_ok=True)
    _csv_write(tables / "gpu_ambiguity.csv", result_rows)
    _csv_write(tables / "gpu_timings.csv", timing_rows)
    _csv_write(tables / "gpu_exact_row_fallback.csv", fallback_rows)
    mask_path = checkpoints / "ambiguity_masks.npz"
    mask_temporary = mask_path.with_suffix(mask_path.suffix + ".tmp")
    with mask_temporary.open("wb") as handle:
        np.savez(handle, **masks_for_output)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(mask_temporary, mask_path)

    properties = torch.cuda.get_device_properties(device)
    summary = {
        "schema": "rankbounds-gpu-exact-row-pytorch-pilot-v1",
        "run_id": run_id,
        "status": "complete_diagnostic",
        "evidence_grade": "GRADE A GPU numerical diagnostic",
        "scientific_limitation": "CUDA float64 norm reductions plus one final nextafter are not directed-rounding certificates",
        "throughput_limitation": "PyTorch multi-kernel prototype timings are not production kernel timings",
        "source_commit": input_manifest["source_commit"],
        "model_sha256": input_manifest["model_sha256"],
        "trace_manifest_sha256": input_manifest["trace_manifest_sha256"],
        "input_npz_sha256": input_manifest["npz_sha256"],
        "layers": layers_host,
        "block_widths": list(BLOCK_WIDTHS),
        "stages": list(STAGE_BITS),
        "target_dtype": "float32",
        "cuda_device": properties.name,
        "cuda_device_total_memory": int(properties.total_memory),
        "cuda_compute_capability": [properties.major, properties.minor],
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "nvidia_smi": _nvidia_smi(),
        "platform": platform.platform(),
        "h2d_ms": h2d_ms,
        "scale_decode_ms": scale_decode_ms,
        "q8_exact_continuous_fallback_ms": q8_fallback_ms,
        "q8_continuous_vs_captured_backend_expert_word_mismatches": int((~backend_expert_match).sum().item()),
        "q8_continuous_vs_captured_backend_aggregate_word_mismatches": int((~backend_aggregate_match).sum().item()),
        "q8_continuous_vs_captured_backend_word_mismatches": int((~backend_match).sum().item()),
        "containment_failures": sum(int(row["containment_failures"]) for row in result_rows),
        "false_seals": sum(int(row["false_seals"]) for row in result_rows),
        "mixed_vector_mismatches": sum(int(row["mixed_vector_mismatches"]) for row in fallback_rows),
        "cpu_expert_matrix_arithmetic": False,
        "numpy_expert_matrix_arithmetic": False,
        "h2d_staging": "pinned host buffers with nonblocking CUDA copies",
        "source_code_residency_limitation": "bounded pilot stages complete Q8 source codes once; D4/D6 access is logically gated but DMA traffic is not simulated",
        "intended_runtime_host_work": ["authenticate static pack", "H2D submission", "receive masks/counters", "serialize diagnostics"],
        "elapsed_seconds": time.time() - started,
        "heldout_opened": False,
    }
    _json_write(output_dir / "resolved_config.json", {
        "run_id": run_id,
        "input_npz": str(npz_path),
        "input_manifest": str(manifest_path),
        "block_widths": list(BLOCK_WIDTHS),
        "stages": STAGE_BITS,
        "device": "cuda:0",
    })
    _json_write(output_dir / "provenance.json", summary)
    _json_write(output_dir / "summary.json", summary)
    (output_dir / "STATUS.md").write_text(
        "# Status\n\n- run: `complete_diagnostic`\n- evidence: `GRADE A GPU numerical diagnostic`\n- directed containment certificate: `not established by this GPU prototype`\n",
        encoding="utf-8",
    )
    (output_dir / "REPORT.md").write_text(
        "# Runpod CUDA pilot\n\nAll expert row arithmetic and mask compaction ran on CUDA. Results are diagnostic because the PyTorch norm reductions are not directed-rounding proofs. See `summary.json` and `tables/`.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", default="runpod-gpu-pilot-20260802-01")
    arguments = parser.parse_args(argv)
    run_pilot(arguments.input.resolve(), arguments.manifest.resolve(), arguments.output_dir.resolve(), arguments.run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
