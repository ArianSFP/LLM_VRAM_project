"""Real-weight diagnostics T00-T02 and derived memory/soundness rows."""

from __future__ import annotations

from collections.abc import Callable, Iterable
import time
from typing import Any

import numpy as np

from .bounds import (
    evaluate_rank_bound,
    exact_residual_row_fallback,
    orthonormalize,
    routed_aggregate_bound,
)
from .codecs import CODECS, apply_scales
from .gguf import GGUFFile, RoutedExpertTensor, t01_tensor_inventory_rows
from .q8_store import Q8Store
from .rounding import rounding_cell, same_target_bits


Progress = Callable[[str], None]


def t01_rows(gguf: GGUFFile) -> list[dict[str, Any]]:
    return list(t01_tensor_inventory_rows(gguf))


def validate_codec_domain(codec_names: Iterable[str]) -> dict[str, int]:
    codes = np.arange(-128, 128, dtype=np.int16).astype(np.int8)
    failures: dict[str, int] = {}
    for name in codec_names:
        split = CODECS[name].split_codes(codes)
        failures[name] = int(
            np.count_nonzero(
                split.reconstructed_units() != codes.astype(np.float64)
            )
        )
    return failures


def t02_rows(
    store: Q8Store,
    *,
    layers: Iterable[int],
    experts: Iterable[int],
    projections: Iterable[str] = ("gate", "up", "down"),
    codec_names: Iterable[str] = tuple(CODECS),
    progress: Progress | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate exact decomposition and residual statistics on real experts."""

    selected_layers = tuple(int(value) for value in layers)
    selected_experts = tuple(int(value) for value in experts)
    selected_projections = tuple(projections)
    selected_codecs = tuple(codec_names)
    domain_failures = validate_codec_domain(selected_codecs)
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    matrices = 0
    weights_checked = 0

    for layer in selected_layers:
        for projection in selected_projections:
            routed = store.routed_tensor(layer, projection)
            for expert in selected_experts:
                if not 0 <= expert < routed.expert_count:
                    raise ValueError(
                        f"expert {expert} outside model range "
                        f"[0, {routed.expert_count})"
                    )
                label = f"layer={layer} expert={expert} projection={projection}"
                if progress is not None:
                    progress(label)
                with store.expert(routed, expert) as view:
                    codes = np.asarray(view.codes)
                    scales = view.scales(dtype=np.float64)
                    matrix_weights = int(codes.size)
                    matrices += 1
                    weights_checked += matrix_weights
                    for name in selected_codecs:
                        codec = CODECS[name]
                        split = codec.split_codes(codes)
                        scaled = apply_scales(split, scales, codes)
                        reconstructed = scaled.reconstructed()
                        mismatch = reconstructed != scaled.source
                        mismatch_count = int(np.count_nonzero(mismatch))
                        maximum_error = (
                            float(
                                np.max(
                                    np.abs(reconstructed - scaled.source)
                                )
                            )
                            if matrix_weights
                            else 0.0
                        )
                        residual = scaled.residual.reshape(
                            view.output_size, view.input_size
                        )
                        absolute = np.abs(residual)
                        row_norms = np.linalg.norm(residual, axis=1)
                        byte_counts = codec.encoded_bytes(
                            matrix_weights, matrix_weights // 32
                        )
                        rows.append(
                            {
                                "codec": name,
                                "layer": layer,
                                "expert": expert,
                                "projection": projection,
                                "weights": matrix_weights,
                                "source_quant_type": "Q8_0",
                                "base_encoded_bytes": byte_counts.base_total,
                                "residual_encoded_bytes": (
                                    byte_counts.residual_total
                                ),
                                "exact_code_reconstruction": (
                                    domain_failures[name] == 0
                                ),
                                "dequant_mismatch_count": mismatch_count,
                                "max_abs_reconstruction_error": maximum_error,
                                "mean_abs_residual": float(np.mean(absolute)),
                                "rms_residual": float(
                                    np.sqrt(np.mean(residual * residual))
                                ),
                                "max_abs_residual": float(np.max(absolute)),
                                "row_norm_p50": float(
                                    np.percentile(row_norms, 50)
                                ),
                                "row_norm_p90": float(
                                    np.percentile(row_norms, 90)
                                ),
                                "row_norm_p99": float(
                                    np.percentile(row_norms, 99)
                                ),
                            }
                        )
                        del split, scaled, reconstructed, mismatch
                        del residual, absolute, row_norms

    elapsed = time.perf_counter() - started
    audit = {
        "matrices": matrices,
        "weights_per_codec": weights_checked,
        "codec_domain_cases": 256,
        "codec_domain_failures": domain_failures,
        "elapsed_seconds": elapsed,
        "layers": selected_layers,
        "experts": selected_experts,
        "projections": selected_projections,
        "codecs": selected_codecs,
    }
    return rows, audit


def t20_reconstruction_rows(
    audit: dict[str, Any], t02: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    by_codec: dict[str, list[dict[str, Any]]] = {}
    for row in t02:
        by_codec.setdefault(str(row["codec"]), []).append(row)
    for codec in audit["codecs"]:
        selected = by_codec.get(codec, [])
        failures = int(audit["codec_domain_failures"][codec]) + sum(
            int(row["dequant_mismatch_count"]) for row in selected
        )
        worst = max(
            (float(row["max_abs_reconstruction_error"]) for row in selected),
            default=0.0,
        )
        cases = int(audit["codec_domain_cases"]) + int(
            audit["weights_per_codec"]
        )
        rows.append(
            {
                "check": "q8_reconstruction",
                "projection": "gate_up_down_real_subset",
                "codec": codec,
                "method": "exhaustive_code_domain_plus_real_q8_experts",
                "rank": 0,
                "precision": "source_q8_0",
                "cases": cases,
                "failures": failures,
                "worst_violation": worst,
                "status": "pass" if failures == 0 else "blocking_failure",
                "notes": (
                    "All 256 signed code values plus configured real expert "
                    "matrices; applies exact source binary16 scales."
                ),
            }
        )
    return rows


def t20_reference_unit_rows(seed: int = 20260729) -> list[dict[str, Any]]:
    """Execute deterministic mathematical soundness checks.

    These rows are explicitly labelled controlled synthetic unit evidence and
    are never interpreted as real-Qwen sealing statistics.
    """

    rng = np.random.default_rng(seed)
    counters = {
        "interval_contains_reference": [0, 0, 0.0],
        "sealed_value_equals_reference": [0, 0, 0.0],
        "fallback_equals_reference": [0, 0, 0.0],
        "orthogonality": [0, 0, 0.0],
        "nonfinite_values": [0, 0, 0.0],
    }
    for _ in range(24):
        output, width = 7, 12
        w8 = rng.normal(scale=0.25, size=(output, width))
        w0 = np.round(w8 * 4.0) / 4.0
        residual = w8 - w0
        activation = rng.normal(size=width)
        full = orthonormalize(rng.normal(size=(width, width)))
        orth_error = float(
            np.max(np.abs(full.T @ full - np.eye(width)))
        )
        counters["orthogonality"][0] += width * width
        if orth_error > 1e-10:
            counters["orthogonality"][1] += 1
            counters["orthogonality"][2] = max(
                counters["orthogonality"][2], orth_error
            )
        for rank in (0, 4, 8, 12):
            result = evaluate_rank_bound(
                w0,
                residual,
                activation,
                full[:, :rank],
                8,
                target=np.float32,
            )
            reference64 = w0 @ activation + residual @ activation
            violation = np.maximum(
                result.seal.lower - reference64,
                reference64 - result.seal.upper,
            )
            failures = int(np.count_nonzero(violation > 0))
            counters["interval_contains_reference"][0] += output
            counters["interval_contains_reference"][1] += failures
            counters["interval_contains_reference"][2] = max(
                counters["interval_contains_reference"][2],
                float(np.max(np.maximum(violation, 0.0))),
            )

            reference32 = np.asarray(reference64, dtype=np.float32)
            sealed = result.seal.sealed
            sealed_failures = int(
                np.count_nonzero(
                    ~same_target_bits(
                        result.seal.rounded[sealed],
                        reference32[sealed],
                        np.float32,
                    )
                )
            )
            counters["sealed_value_equals_reference"][0] += int(
                np.count_nonzero(sealed)
            )
            counters["sealed_value_equals_reference"][1] += sealed_failures

            repaired = exact_residual_row_fallback(
                w0, residual, activation, result, target=np.float32
            )
            fallback_failures = int(
                np.count_nonzero(
                    ~same_target_bits(repaired, reference32, np.float32)
                )
            )
            counters["fallback_equals_reference"][0] += output
            counters["fallback_equals_reference"][1] += fallback_failures

            finite = (
                np.isfinite(result.centre)
                & np.isfinite(result.radius)
                & np.isfinite(result.seal.lower)
                & np.isfinite(result.seal.upper)
            )
            counters["nonfinite_values"][0] += output * 4
            counters["nonfinite_values"][1] += int(
                np.count_nonzero(~finite) * 4
            )

    # A deterministic exact-zero case exercises positive sealing authority
    # rather than allowing the false-seal audit to pass vacuously.
    zero_w = np.zeros((32, 8), dtype=np.float64)
    zero_w[:, 0] = 1.0
    zero_x = np.ones(8, dtype=np.float64)
    zero_basis = np.empty((8, 0), dtype=np.float64)
    zero_result = evaluate_rank_bound(
        zero_w,
        np.zeros_like(zero_w),
        zero_x,
        zero_basis,
        8,
        target=np.float32,
    )
    zero_sealed = zero_result.seal.sealed
    zero_reference = np.ones(32, dtype=np.float32)
    counters["sealed_value_equals_reference"][0] += int(
        np.count_nonzero(zero_sealed)
    )
    counters["sealed_value_equals_reference"][1] += int(
        np.count_nonzero(
            ~same_target_bits(
                zero_result.seal.rounded[zero_sealed],
                zero_reference[zero_sealed],
                np.float32,
            )
        )
    )

    # Exercise nonzero residual correction, full-rank metadata, and positive
    # sealing authority with exactly float32-representable coefficients.
    nontrivial_width = 8
    nontrivial_w0 = np.zeros(
        (nontrivial_width, nontrivial_width), dtype=np.float64
    )
    nontrivial_residual = np.diag(
        np.arange(1, nontrivial_width + 1, dtype=np.float64) / 16.0
    )
    nontrivial_activation = (
        np.arange(1, nontrivial_width + 1, dtype=np.float64) / 8.0
    )
    nontrivial_result = evaluate_rank_bound(
        nontrivial_w0,
        nontrivial_residual,
        nontrivial_activation,
        np.eye(nontrivial_width),
        32,
        target=np.float32,
    )
    nontrivial_reference = np.asarray(
        nontrivial_residual @ nontrivial_activation, dtype=np.float32
    )
    nontrivial_sealed = nontrivial_result.seal.sealed
    nontrivial_failures = int(np.count_nonzero(~nontrivial_sealed))
    nontrivial_failures += int(
        np.count_nonzero(
            ~same_target_bits(
                nontrivial_result.seal.rounded[nontrivial_sealed],
                nontrivial_reference[nontrivial_sealed],
                np.float32,
            )
        )
    )
    counters["sealed_value_equals_reference"][0] += nontrivial_width
    counters["sealed_value_equals_reference"][1] += nontrivial_failures

    # Exercise exact fallback as a merge: the first row is sealed while the
    # second is unresolved and repaired from the original residual row.
    mixed_w0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    mixed_residual = np.array(
        [[0.0, 0.0], [1.0, 0.0]], dtype=np.float64
    )
    mixed_activation = np.array([1.0, 0.0], dtype=np.float64)
    mixed_result = evaluate_rank_bound(
        mixed_w0,
        mixed_residual,
        mixed_activation,
        np.empty((2, 0), dtype=np.float64),
        8,
        target=np.float32,
    )
    mixed_output = exact_residual_row_fallback(
        mixed_w0, mixed_residual, mixed_activation, mixed_result
    )
    mixed_reference = np.asarray(
        mixed_w0 @ mixed_activation + mixed_residual @ mixed_activation,
        dtype=np.float32,
    )
    mixed_mask_expected = np.array([True, False])
    mixed_failures = int(
        np.count_nonzero(mixed_result.seal.sealed != mixed_mask_expected)
        + np.count_nonzero(
            ~same_target_bits(mixed_output, mixed_reference, np.float32)
        )
    )

    aggregate_cases = 0
    aggregate_failures = 0
    aggregate_worst = 0.0
    for _ in range(32):
        centres = rng.normal(size=(8, 11))
        radii = rng.uniform(1e-5, 1e-2, size=centres.shape)
        exact_values = centres + rng.uniform(-1.0, 1.0, size=centres.shape) * radii
        routing = rng.uniform(0.0, 1.0, size=8)
        routing /= routing.sum()
        aggregate = routed_aggregate_bound(
            centres, radii, routing, target=np.float32
        )
        reference = routing @ exact_values
        violation = np.maximum(
            aggregate.seal.lower - reference,
            reference - aggregate.seal.upper,
        )
        aggregate_cases += reference.size
        aggregate_failures += int(np.count_nonzero(violation > 0))
        aggregate_worst = max(
            aggregate_worst, float(np.max(np.maximum(violation, 0.0)))
        )

    midpoint_cases = 0
    midpoint_failures = 0
    for dtype in (np.float16, np.float32):
        for value in (0.0, 1.0, -1.0, 0.5, -0.5):
            z = np.asarray(value, dtype=dtype)[()]
            cell = rounding_cell(z, dtype)
            midpoint_cases += 2
            expected_closed = (
                np.asarray(z, dtype=dtype).view(
                    np.uint16 if dtype is np.float16 else np.uint32
                ).item()
                & 1
            ) == 0
            midpoint_failures += int(cell.lower_closed != expected_closed)
            midpoint_failures += int(cell.upper_closed != expected_closed)

    rows: list[dict[str, Any]] = []
    for check, (cases, failures, worst) in counters.items():
        rows.append(
            {
                "check": check,
                "projection": "controlled_synthetic_unit",
                "codec": "not_applicable",
                "method": "float64_mathematical_reference",
                "rank": "0_4_8_12",
                "precision": 8,
                "cases": int(cases),
                "failures": int(failures),
                "worst_violation": float(worst),
                "status": "pass" if int(failures) == 0 else "blocking_failure",
                "notes": "Correctness-only deterministic synthetic audit; not Qwen science.",
            }
        )
    rows.extend(
        (
            {
                "check": "aggregate_interval_contains_reference",
                "projection": "controlled_synthetic_unit",
                "codec": "not_applicable",
                "method": "routed_weighted_interval",
                "rank": "not_applicable",
                "precision": "float64",
                "cases": aggregate_cases,
                "failures": aggregate_failures,
                "worst_violation": aggregate_worst,
                "status": (
                    "pass" if aggregate_failures == 0 else "blocking_failure"
                ),
                "notes": "Correctness-only deterministic synthetic audit; not Qwen science.",
            },
            {
                "check": "rounding_midpoint_cases",
                "projection": "controlled_synthetic_unit",
                "codec": "not_applicable",
                "method": "ieee_rne_cell_boundaries",
                "rank": "not_applicable",
                "precision": "float16_float32",
                "cases": midpoint_cases,
                "failures": midpoint_failures,
                "worst_violation": 0.0 if midpoint_failures == 0 else 1.0,
                "status": (
                    "pass" if midpoint_failures == 0 else "blocking_failure"
                ),
                "notes": "Explicit ties-to-even open/closed midpoint checks.",
            },
            {
                "check": "nontrivial_true_seal",
                "projection": "controlled_synthetic_unit",
                "codec": "not_applicable",
                "method": "full_rank_nonzero_residual_correction",
                "rank": nontrivial_width,
                "precision": 32,
                "cases": nontrivial_width,
                "failures": nontrivial_failures,
                "worst_violation": (
                    0.0 if nontrivial_failures == 0 else 1.0
                ),
                "status": (
                    "pass"
                    if nontrivial_failures == 0
                    else "blocking_failure"
                ),
                "notes": (
                    "Positive true-seal cases with nonzero rank correction "
                    "and exactly representable metadata."
                ),
            },
            {
                "check": "fallback_mixed_mask",
                "projection": "controlled_synthetic_unit",
                "codec": "not_applicable",
                "method": "sealed_plus_unresolved_row_merge",
                "rank": 0,
                "precision": 8,
                "cases": 2,
                "failures": mixed_failures,
                "worst_violation": 0.0 if mixed_failures == 0 else 1.0,
                "status": (
                    "pass" if mixed_failures == 0 else "blocking_failure"
                ),
                "notes": (
                    "One sealed row plus one exact residual-row fallback; "
                    "checks merge semantics and no correction double-count."
                ),
            },
        )
    )
    return rows


def t18_weight_memory_rows(
    routed: Iterable[RoutedExpertTensor],
    *,
    model_bytes: int,
    codec_name: str,
) -> list[dict[str, Any]]:
    tensors = tuple(routed)
    weights = sum(item.tensor.n_elements for item in tensors)
    blocks = weights // 32
    counts = CODECS[codec_name].encoded_bytes(weights, blocks)
    routed_source_bytes = sum(item.tensor.encoded_nbytes or 0 for item in tensors)

    def row(
        location: str,
        component: str,
        byte_count: int,
        resident_or_streamed: str,
        notes: str,
    ) -> dict[str, Any]:
        return {
            "location": location,
            "component": component,
            "bytes": byte_count,
            "mib": byte_count / (1024**2),
            "gib": byte_count / (1024**3),
            "resident_or_streamed": resident_or_streamed,
            "scales_with_layers": True,
            "scales_with_experts": True,
            "scales_with_context": False,
            "notes": notes,
        }

    return [
        row(
            "candidate_accelerator",
            f"Q8FP2 routed base ({codec_name})",
            counts.base_total,
            "resident",
            "Derived exact packed 2-bit prefixes plus original Q8_0 scales.",
        ),
        row(
            "host_or_storage",
            f"exact routed residual payload ({codec_name})",
            counts.residual_total,
            "streamed",
            "Derived packed low-six-bit symbols; per-row transfers depend on traces.",
        ),
        row(
            "host_mmap",
            "authoritative routed Q8_0 tensors",
            routed_source_bytes,
            "resident_or_mapped",
            "Measured from GGUF tensor descriptors.",
        ),
        row(
            "storage",
            "complete authoritative GGUF",
            model_bytes,
            "resident_or_mapped",
            "Measured file size including non-expert backbone and metadata.",
        ),
    ]
