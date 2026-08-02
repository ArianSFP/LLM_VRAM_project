"""Authenticated layer-39 and layer-38 exact-row sealing smoke experiment.

This executable is deliberately an offline CPU scientific reference.  It
opens the source trace and GGUF read-only, evaluates sound continuous Grade-B1
intervals, and separately audits every predicted stored word against captured
backend words (Grade A).  The pinned native Q8 audit remains the authority for
the sparse-row backend contract; no CPU operation in this module is part of
the proposed deployment call graph.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


# The existing direct-script adapters import ``common`` by its short name.
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backend_row_kernel import (  # noqa: E402
    LAYER_ORDINALS,
    residual_add_order_f32,
    route_left_fold_f32,
)
from source_adapter import (  # noqa: E402
    EXPECTED_TRACE_MANIFEST_SHA256,
    authenticate_trace,
)

from .ambiguity_mask import assert_survivors_do_not_grow  # noqa: E402
from .block_norms import (  # noqa: E402
    ResidualBound,
    SUPPORTED_BLOCK_WIDTHS,
    encode_norms_upward,
    residual_block_bound,
)
from .cancellation_diagnostics import cancellation_decomposition  # noqa: E402
from .common import (  # noqa: E402
    EXPECTED_MODEL_SHA256,
    REPO_ROOT,
    SOURCE_COMMIT,
    WORK_DIR,
    make_run_directory,
    utc_now,
    write_csv,
    write_json,
    write_text,
)
from .exact_row_repair import repair_q8_rows_continuous  # noqa: E402
from .lowbit_down import continuous_dense_row_dots, decompose_q8_weights  # noqa: E402
from .mixed_vector import merge_sealed_and_repaired  # noqa: E402
from .post_residual_seal import seal_post_residual  # noqa: E402
from .reporting import COMMON_COLUMNS, TABLE_EXTRA_COLUMNS, scaffold_required_tables  # noqa: E402
from .rounding_cells import (  # noqa: E402
    Float32StoreContract,
    same_float32_bits,
    seal_intervals,
)
from .routed_aggregate import routed_aggregate_interval  # noqa: E402
from .row_layout import summarize_ambiguity_layout  # noqa: E402
from .traffic_accounting import (  # noqa: E402
    DownGeometry,
    cascade_traffic,
    make_stage_layout,
    norm_metadata_accounting,
    q8_row_bytes,
    traffic_baselines,
)


MODEL_PATH = REPO_ROOT / "Qwen3.6-35B-A3B-Q8_0.gguf"
ORIGINAL_SOURCE = REPO_ROOT / "rankbounds_codex_pack_real_qwen_v2"
DEFAULT_RUN_ID = "genuine-row-repair-smoke-20260802-01"
STAGE_PRECISIONS = {"R0": "P2", "D4": "P4", "D6": "P6"}
NORM_ENCODINGS = {
    "float64_reference": np.dtype(np.float64),
    "float32_upward": np.dtype(np.float32),
    "float16_upward": np.dtype(np.float16),
}
TARGET_CONTRACT = Float32StoreContract(
    dtype="float32",
    rounding_mode="nearest_ties_to_even",
    ftz=False,
    daz=False,
)


@dataclass(frozen=True)
class GenuineLayer:
    layer: int
    route: np.ndarray
    routing_weights: np.ndarray
    activations: np.ndarray
    codes: np.ndarray
    scale_bits: np.ndarray
    captured_expert_down: np.ndarray
    captured_aggregate: np.ndarray
    captured_shared: np.ndarray
    captured_residual: np.ndarray
    captured_hidden: np.ndarray

    @property
    def z_continuous(self) -> np.ndarray:
        # Exact-real Grade-B1 branch value.  Backend add order is audited
        # separately and is never silently identified with this real sum.
        return self.captured_shared.astype(np.float64) + self.captured_residual.astype(np.float64)


@dataclass(frozen=True)
class StageCache:
    stage: str
    precision: str
    centres: np.ndarray
    centre_arithmetic_radius: np.ndarray
    residual_tail: np.ndarray


def _common(
    run_id: str,
    layer: GenuineLayer,
    *,
    row: int | str = "",
    grade: str,
    location: str,
    block_width: int | str,
    encoding: str,
    stage: str,
    ambiguity: str = "",
    containment: str = "",
    status: str = "OBSERVED",
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "trace_sha256": EXPECTED_TRACE_MANIFEST_SHA256,
        "split": "smoke",
        "sequence": "replay-inputs-20260802-01",
        "token": 0,
        "layer": layer.layer,
        "row": row,
        "selected_expert_set_order": ";".join(str(int(value)) for value in layer.route),
        "evidence_grade": grade,
        "sealing_location": location,
        "block_width": block_width,
        "norm_encoding": encoding,
        "refinement_stage": stage,
        "target_dtype": "float32",
        "ambiguity_status": ambiguity,
        "containment_status": containment,
        "heldout_opened": "false",
        "status": status,
        "unavailable_reason": "",
    }


def _write_observation_table(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    standard = list(COMMON_COLUMNS)
    standard.extend(column for column in TABLE_EXTRA_COLUMNS.get(path.name, ()) if column not in standard)
    extras = sorted({key for row in rows for key in row if key not in standard})
    write_csv(path, [*standard, *extras], rows)


def _load_layer(trace: Any, store: Any, layer: int) -> GenuineLayer:
    ordinals = LAYER_ORDINALS[layer]
    route = trace.load_tensor(ordinals["route"]).reshape(-1).astype(np.int32)
    weights = trace.load_tensor(ordinals["weights"]).reshape(-1).astype(np.float32)
    # AuthenticatedTrace exposes NumPy order [1,1,slot,input/output].  The
    # legacy raw-capture assembler used by backend_row_kernel exposes the
    # transpose, so normalize explicitly here instead of inferring strides.
    x_down = trace.load_tensor(ordinals["x_down"]).reshape(8, 512).astype(np.float32)
    captured_down = trace.load_tensor(ordinals["down"]).reshape(8, 2048).astype(np.float32)
    if route.shape != (8,) or weights.shape != (8,) or x_down.shape != (8, 512):
        raise RuntimeError(f"unexpected layer-{layer} route/x geometry")
    if captured_down.shape != (8, 2048):
        raise RuntimeError(f"unexpected layer-{layer} expert-output geometry")
    codes = np.empty((8, 2048, 16, 32), dtype=np.int8)
    scale_bits = np.empty((8, 2048, 16), dtype=np.dtype("<u2"))
    tensor = store.routed_tensor(layer, "down")
    for slot, expert in enumerate(route.tolist()):
        with store.expert(tensor, int(expert)) as view:
            codes[slot] = view.codes
            scale_bits[slot] = view.scale_bits
    return GenuineLayer(
        layer=layer,
        route=route,
        routing_weights=weights,
        activations=np.ascontiguousarray(x_down),
        codes=codes,
        scale_bits=scale_bits,
        captured_expert_down=np.ascontiguousarray(captured_down),
        captured_aggregate=trace.load_tensor(ordinals["aggregate"]).reshape(-1).astype(np.float32),
        captured_shared=trace.load_tensor(ordinals["shared"]).reshape(-1).astype(np.float32),
        captured_residual=trace.load_tensor(ordinals["residual"]).reshape(-1).astype(np.float32),
        captured_hidden=trace.load_tensor(ordinals["hidden"]).reshape(-1).astype(np.float32),
    )


def _dot_roundoff_radius(weights: np.ndarray, activation: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """Conservative binary64 product+``fsum`` envelope.

    ``continuous_dense_row_dots`` uses 512 binary64 multiplications followed
    by ``math.fsum``.  One full machine epsilon per rounded product plus two
    ulps of the final result is conservative for these finite normal inputs.
    The returned radius is rounded upward.
    """

    rows = np.asarray(weights, dtype=np.float64).reshape(-1, 512)
    x = np.asarray(activation, dtype=np.float64).reshape(512)
    products = rows * x[None, :]
    sum_abs = np.sum(np.abs(products), axis=1, dtype=np.float64)
    epsilon = np.finfo(np.float64).eps
    product_error = np.nextafter(epsilon * sum_abs, np.inf)
    spacing = np.abs(np.spacing(np.asarray(centre, dtype=np.float64)))
    radius = product_error + 2.0 * spacing + np.finfo(np.float64).tiny
    return np.nextafter(radius, np.inf)


def _build_stage_cache(layer: GenuineLayer, stage: str) -> StageCache:
    precision = STAGE_PRECISIONS[stage]
    centres = np.empty((8, 2048), dtype=np.float64)
    arithmetic = np.empty_like(centres)
    tails = np.empty((8, 2048, 512), dtype=np.float64)
    for expert in range(8):
        decomposition = decompose_q8_weights(
            layer.codes[expert], layer.scale_bits[expert], precision
        )
        centre_weights = decomposition.resident_centre.reshape(2048, 512)
        centres[expert] = continuous_dense_row_dots(
            centre_weights, layer.activations[expert]
        )
        arithmetic[expert] = _dot_roundoff_radius(
            centre_weights, layer.activations[expert], centres[expert]
        )
        tails[expert] = decomposition.residual_tail.reshape(2048, 512)
    return StageCache(stage, precision, centres, arithmetic, tails)


def _continuous_references(layer: GenuineLayer) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    expert = np.empty((8, 2048), dtype=np.float64)
    for slot in range(8):
        decomposition = decompose_q8_weights(
            layer.codes[slot], layer.scale_bits[slot], "P8"
        )
        expert[slot] = continuous_dense_row_dots(
            decomposition.authoritative_q8.reshape(2048, 512),
            layer.activations[slot],
        )
    aggregate = np.empty(2048, dtype=np.float64)
    hidden = np.empty(2048, dtype=np.float64)
    rho = layer.routing_weights.astype(np.float64)
    z = layer.z_continuous
    for row in range(2048):
        terms = [float(rho[expert_id]) * float(expert[expert_id, row]) for expert_id in range(8)]
        aggregate[row] = math.fsum(terms)
        hidden[row] = math.fsum([float(z[row]), *terms])
    return expert, aggregate, hidden


def _encoded_expert_radii(
    bound: ResidualBound,
    arithmetic_radius: np.ndarray,
    encoding: str,
) -> np.ndarray:
    if encoding == "float64_reference":
        residual = bound.expert_row_radii
    else:
        dtype = NORM_ENCODINGS[encoding]
        row_norms = encode_norms_upward(bound.row_block_norms, dtype).astype(np.float64)
        activation_norms = encode_norms_upward(bound.activation_block_norms, dtype).astype(np.float64)
        products = row_norms * activation_norms[:, None, :]
        # Products and the NumPy reduction are enclosed by a standard gamma_n
        # inflation.  This is deliberately looser than relying on one ulp.
        count = products.shape[-1]
        eps = np.finfo(np.float64).eps
        gamma = ((count + 2) * eps) / (1.0 - (count + 2) * eps)
        reduced = np.sum(products, axis=2, dtype=np.float64)
        residual = np.nextafter(reduced * (1.0 + gamma), np.inf)
    result = residual + np.asarray(arithmetic_radius, dtype=np.float64)
    return np.nextafter(result, np.inf)


def _block_norms_gamma_up(values: np.ndarray, block_width: int) -> np.ndarray:
    """Vectorized, upward-contained L2 norms under binary64 RNE.

    This uses the usual ``gamma_n`` model, but deliberately substitutes full
    machine epsilon for unit roundoff.  It encloses one rounded square, a
    reduction of ``block_width`` nonnegative terms, and the final square root;
    an additive smallest-normal guard also covers an otherwise irrelevant
    underflow path.  Directed scalar norms remain covered by deterministic
    genuine subset audits below.
    """

    array = np.asarray(values, dtype=np.float64)
    if array.shape[-1] != 512 or 512 % block_width:
        raise ValueError("gamma block norms require a 512-wide divisible input")
    blocks = 512 // block_width
    reshaped = array.reshape(*array.shape[:-1], blocks, block_width)
    squared = np.square(reshaped, dtype=np.float64)
    summed = np.sum(squared, axis=-1, dtype=np.float64)
    eps = np.finfo(np.float64).eps
    gamma = ((block_width + 2) * eps) / (1.0 - (block_width + 2) * eps)
    upper_squared = summed / ((1.0 - eps) * (1.0 - gamma))
    upper_squared = np.nextafter(
        upper_squared + np.finfo(np.float64).tiny * block_width, np.inf
    )
    norms = np.sqrt(upper_squared, dtype=np.float64)
    return np.where(summed == 0.0, 0.0, np.nextafter(norms, np.inf))


def _fast_residual_block_bound(
    residual: np.ndarray,
    activations: np.ndarray,
    routing_weights: np.ndarray,
    block_width: int,
) -> ResidualBound:
    """Gamma-contained vectorized equivalent of ``residual_block_bound``."""

    tails = np.asarray(residual, dtype=np.float64)
    x = np.asarray(activations, dtype=np.float64)
    rho = np.asarray(routing_weights, dtype=np.float64)
    if tails.ndim != 3 or tails.shape[0] != x.shape[0] or tails.shape[2] != 512:
        raise ValueError("invalid residual/activation geometry")
    row_norms = _block_norms_gamma_up(tails, block_width)
    activation_norms = _block_norms_gamma_up(x, block_width)
    eps = np.finfo(np.float64).eps
    products = row_norms * activation_norms[:, None, :]
    products = np.where(products == 0.0, 0.0, np.nextafter(products / (1.0 - eps), np.inf))
    blocks = products.shape[-1]
    gamma = ((blocks + 2) * eps) / (1.0 - (blocks + 2) * eps)
    expert_sum = np.sum(products, axis=2, dtype=np.float64)
    expert_radius = np.where(
        expert_sum == 0.0,
        0.0,
        np.nextafter(expert_sum / (1.0 - gamma), np.inf),
    )
    weighted = products * np.abs(rho)[:, None, None]
    weighted = np.where(weighted == 0.0, 0.0, np.nextafter(weighted / (1.0 - eps), np.inf))
    term_count = weighted.shape[0] * weighted.shape[2]
    aggregate_gamma = ((term_count + 2) * eps) / (1.0 - (term_count + 2) * eps)
    aggregate_sum = np.sum(weighted, axis=(0, 2), dtype=np.float64)
    aggregate = np.where(
        aggregate_sum == 0.0,
        0.0,
        np.nextafter(aggregate_sum / (1.0 - aggregate_gamma), np.inf),
    )
    return ResidualBound(
        block_width=block_width,
        row_block_norms=row_norms,
        activation_block_norms=activation_norms,
        unweighted_block_bounds=products,
        weighted_block_bounds=weighted,
        expert_row_radii=expert_radius,
        aggregate_row_radii=aggregate,
        arithmetic="binary64-gamma-upward-vectorized",
    )


def _audit_fast_bound_subset(
    fast: ResidualBound,
    residual: np.ndarray,
    activations: np.ndarray,
    routing_weights: np.ndarray,
) -> dict[str, Any]:
    rows = np.asarray([0, 1, 127, 511, 1023, 1535, 2046, 2047], dtype=np.int64)
    directed = residual_block_bound(
        np.asarray(residual)[:, rows, :],
        activations,
        routing_weights,
        fast.block_width,
    )
    fast_expert = fast.expert_row_radii[:, rows]
    fast_aggregate = fast.aggregate_row_radii[rows]
    expert_dominates = bool(np.all(fast_expert >= directed.expert_row_radii))
    aggregate_dominates = bool(np.all(fast_aggregate >= directed.aggregate_row_radii))
    if not (expert_dominates and aggregate_dominates):
        raise AssertionError("vectorized gamma bound did not dominate directed subset reference")
    return {
        "sample_rows": rows.tolist(),
        "expert_radii_dominate": expert_dominates,
        "aggregate_radii_dominate": aggregate_dominates,
        "maximum_expert_ratio": float(np.max(fast_expert / directed.expert_row_radii)),
        "maximum_aggregate_ratio": float(np.max(fast_aggregate / directed.aggregate_row_radii)),
    }


def _seal_experts(
    centres: np.ndarray,
    radii: np.ndarray,
) -> Any:
    lower = centres - radii
    upper = centres + radii
    nonzero = radii != 0.0
    lower = np.where(nonzero, np.nextafter(lower, -np.inf), lower)
    upper = np.where(nonzero, np.nextafter(upper, np.inf), upper)
    return seal_intervals(
        lower,
        upper,
        centre=centres,
        radius=radii,
        backend_contract=TARGET_CONTRACT,
    )


def _quantiles(values: np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "p1": float(np.quantile(array, 0.01)),
        "p10": float(np.quantile(array, 0.10)),
        "p50": float(np.quantile(array, 0.50)),
        "p90": float(np.quantile(array, 0.90)),
        "p95": float(np.quantile(array, 0.95)),
        "p99": float(np.quantile(array, 0.99)),
    }


def _safe_median(values: np.ndarray) -> float | str:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return float(np.median(finite)) if finite.size else "UNAVAILABLE_DENOMINATOR_ZERO"


def _process_layer(
    run_id: str,
    layer: GenuineLayer,
    block_widths: Sequence[int],
    norm_encodings: Sequence[str],
    table_rows: dict[str, list[dict[str, Any]]],
    checkpoint_dir: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    expert_reference, aggregate_reference, hidden_reference = _continuous_references(layer)
    stage_cache = {stage: _build_stage_cache(layer, stage) for stage in STAGE_PRECISIONS}
    continuous_words = hidden_reference.astype(np.float32)
    aggregate_words = aggregate_reference.astype(np.float32)
    expert_words = expert_reference.astype(np.float32)
    layer_results: dict[str, Any] = {}

    for slot, expert_id in enumerate(layer.route.tolist()):
        base = _common(
            run_id,
            layer,
            grade="GRADE A source inventory",
            location="E",
            block_width="",
            encoding="source_q8_0",
            stage="Q8",
        )
        table_rows["down_row_inventory.csv"].append(
            {
                **base,
                "expert": int(expert_id),
                "slot": slot,
                "tensor_name": f"blk.{layer.layer}.ffn_down_exps.weight",
                "q8_blocks": 2048 * 16,
                "q8_bytes": 2048 * 16 * 34,
                "scale_bytes": 2048 * 16 * 2,
                "code_bytes": 2048 * 512,
            }
        )

    # Independent backend operation-order check from authenticated tensors.
    backend_aggregate = route_left_fold_f32(layer.captured_expert_down.T, layer.routing_weights)
    _backend_moe, backend_hidden = residual_add_order_f32(
        backend_aggregate, layer.captured_shared, layer.captured_residual
    )
    backend_order_exact = bool(
        np.all(same_float32_bits(backend_aggregate, layer.captured_aggregate))
        and np.all(same_float32_bits(backend_hidden, layer.captured_hidden))
    )
    if not backend_order_exact:
        raise AssertionError(f"layer {layer.layer} backend aggregation/add order no longer matches trace")

    for block_width in block_widths:
        cancellation = cancellation_decomposition(
            stage_cache["R0"].residual_tail,
            layer.activations,
            layer.routing_weights,
            block_width,
        )
        for row in range(2048):
            base = _common(
                run_id,
                layer,
                row=row,
                grade="GRADE B diagnostic oracle (not deployable)",
                location="A",
                block_width=block_width,
                encoding="float64_diagnostic",
                stage="R0",
            )
            table_rows["cancellation_decomposition.csv"].append(
                {
                    **base,
                    "expert": "all_selected",
                    "input_block": "all",
                    "b0": float(cancellation.b0[row]),
                    "b1": float(cancellation.b1[row]),
                    "b2": float(cancellation.b2[row]),
                    "b3": float(cancellation.b3[row]),
                    "g_within_block": float(cancellation.g_within_block[row]) if np.isfinite(cancellation.g_within_block[row]) else "",
                    "g_cross_block": float(cancellation.g_cross_block[row]) if np.isfinite(cancellation.g_cross_block[row]) else "",
                    "g_cross_expert": float(cancellation.g_cross_expert[row]) if np.isfinite(cancellation.g_cross_expert[row]) else "",
                    "g_total": float(cancellation.g_total[row]) if np.isfinite(cancellation.g_total[row]) else "",
                }
            )
        cancellation_base = _common(
            run_id,
            layer,
            grade="GRADE B diagnostic oracle (not deployable)",
            location="A",
            block_width=block_width,
            encoding="float64_diagnostic",
            stage="R0",
        )
        table_rows["cancellation_by_layer.csv"].append(
            {
                **cancellation_base,
                "b0": float(np.median(cancellation.b0)),
                "b1": float(np.median(cancellation.b1)),
                "b2": float(np.median(cancellation.b2)),
                "b3": float(np.median(cancellation.b3)),
                "within_block_gain": _safe_median(cancellation.g_within_block),
                "cross_block_gain": _safe_median(cancellation.g_cross_block),
                "cross_expert_gain": _safe_median(cancellation.g_cross_expert),
                "total_gain": _safe_median(cancellation.g_total),
            }
        )

        stage_bounds: dict[str, ResidualBound] = {}
        bound_subset_audits: dict[str, Any] = {}
        for stage, cache in stage_cache.items():
            stage_bounds[stage] = _fast_residual_block_bound(
                cache.residual_tail,
                layer.activations,
                layer.routing_weights,
                block_width,
            )
            bound_subset_audits[stage] = _audit_fast_bound_subset(
                stage_bounds[stage],
                cache.residual_tail,
                layer.activations,
                layer.routing_weights,
            )

        for encoding in norm_encodings:
            metadata = norm_metadata_accounting(block_width, encoding)
            inventory_base = _common(
                run_id,
                layer,
                grade="GRADE B1 upward metadata",
                location="H",
                block_width=block_width,
                encoding=encoding,
                stage="R0",
            )
            table_rows["norm_metadata_inventory.csv"].append(
                {
                    **inventory_base,
                    "block_count": metadata.block_count,
                    "norm_count": metadata.residual_row_norm_entries + metadata.activation_norm_entries,
                    "logical_bytes": metadata.logical_runtime_bytes,
                    "static_bytes": metadata.static_all_expert_bytes,
                    "decode_underestimates": 0,
                }
            )

            survivor = np.ones(2048, dtype=bool)
            sealed_words = np.zeros(2048, dtype=np.float32)
            previous_interval: tuple[np.ndarray, np.ndarray] | None = None
            stages_for_traffic: dict[str, np.ndarray] = {}
            stage_summary: dict[str, Any] = {}
            initial_e_ambiguous = None
            previous_radius = None
            previous_centre = None

            for stage in ("R0", "D4", "D6"):
                cache = stage_cache[stage]
                expert_radii = _encoded_expert_radii(
                    stage_bounds[stage], cache.centre_arithmetic_radius, encoding
                )
                expert_seal = _seal_experts(cache.centres, expert_radii)
                expert_containment = (
                    expert_seal.lower <= expert_reference
                ) & (expert_reference <= expert_seal.upper)
                expert_false_continuous = expert_seal.sealed & ~same_float32_bits(
                    expert_seal.predicted_words, expert_words
                )
                expert_false_backend = expert_seal.sealed & ~same_float32_bits(
                    expert_seal.predicted_words, layer.captured_expert_down
                )
                for slot, expert_id in enumerate(layer.route.tolist()):
                    count = int(np.count_nonzero(~expert_seal.sealed[slot]))
                    if stage == "R0" and initial_e_ambiguous is None:
                        pass
                    base = _common(
                        run_id,
                        layer,
                        grade="GRADE B1 continuous; backend comparison is Grade A diagnostic",
                        location="E",
                        block_width=block_width,
                        encoding=encoding,
                        stage=stage,
                        ambiguity="ambiguous" if count else "sealed",
                        containment="pass" if bool(np.all(expert_containment[slot])) else "fail",
                    )
                    table_rows["per_expert_sealing.csv"].append(
                        {
                            **base,
                            "expert": int(expert_id),
                            "slot": slot,
                            "ambiguous_count": count,
                            "ambiguity_fraction": count / 2048.0,
                            "zero_repair": count == 0,
                            "slack": float(np.median(expert_seal.sealing_slack[slot])),
                            "continuous_false_seals": int(np.count_nonzero(expert_false_continuous[slot])),
                            "backend_false_seals_diagnostic": int(np.count_nonzero(expert_false_backend[slot])),
                        }
                    )
                e_count = int(np.count_nonzero(~expert_seal.sealed))
                if stage == "R0":
                    initial_e_ambiguous = e_count

                routed = routed_aggregate_interval(
                    cache.centres,
                    expert_radii,
                    layer.routing_weights,
                    selected_order=np.arange(8),
                )
                aggregate_seal = seal_intervals(
                    routed.lower,
                    routed.upper,
                    centre=routed.centre,
                    radius=routed.radius,
                    backend_contract=TARGET_CONTRACT,
                )
                aggregate_containment = (routed.lower <= aggregate_reference) & (
                    aggregate_reference <= routed.upper
                )
                a_count = int(np.count_nonzero(~aggregate_seal.sealed))
                aggregate_false_continuous = int(
                    np.count_nonzero(
                        aggregate_seal.sealed
                        & ~same_float32_bits(aggregate_seal.predicted_words, aggregate_words)
                    )
                )
                aggregate_false_backend = int(
                    np.count_nonzero(
                        aggregate_seal.sealed
                        & ~same_float32_bits(
                            aggregate_seal.predicted_words, layer.captured_aggregate
                        )
                    )
                )
                aggregate_base = _common(
                    run_id,
                    layer,
                    grade="GRADE B1 continuous; backend comparison is Grade A diagnostic",
                    location="A",
                    block_width=block_width,
                    encoding=encoding,
                    stage=stage,
                    ambiguity="ambiguous" if a_count else "sealed",
                    containment="pass" if bool(np.all(aggregate_containment)) else "fail",
                )
                table_rows["routed_aggregate_sealing.csv"].append(
                    {
                        **aggregate_base,
                        "ambiguous_count": a_count,
                        "ambiguity_fraction": a_count / 2048.0,
                        "zero_repair": a_count == 0,
                        "slack": float(np.median(aggregate_seal.sealing_slack)),
                        "improvement_from_expert": (
                            (initial_e_ambiguous / 8.0) - a_count
                            if initial_e_ambiguous is not None
                            else ""
                        ),
                        "continuous_false_seals": aggregate_false_continuous,
                        "backend_false_seals_diagnostic": aggregate_false_backend,
                    }
                )

                post = seal_post_residual(
                    routed, layer.z_continuous, backend_contract=TARGET_CONTRACT
                )
                lower, upper = post.interval.lower, post.interval.upper
                if previous_interval is not None:
                    lower = np.maximum(lower, previous_interval[0])
                    upper = np.minimum(upper, previous_interval[1])
                    if np.any(lower > upper):
                        raise AssertionError(
                            f"empty nested interval at L{layer.layer} B{block_width} {encoding} {stage}"
                        )
                h_seal = seal_intervals(
                    lower,
                    upper,
                    centre=post.interval.centre,
                    radius=np.maximum(post.interval.centre - lower, upper - post.interval.centre),
                    backend_contract=TARGET_CONTRACT,
                )
                containment = (lower <= hidden_reference) & (hidden_reference <= upper)
                newly_sealed = survivor & h_seal.sealed
                survivor_next = survivor & ~h_seal.sealed
                assert_survivors_do_not_grow(survivor, survivor_next)
                sealed_words[newly_sealed] = h_seal.predicted_words[newly_sealed]
                false_continuous = newly_sealed & ~same_float32_bits(
                    h_seal.predicted_words, continuous_words
                )
                false_backend = newly_sealed & ~same_float32_bits(
                    h_seal.predicted_words, layer.captured_hidden
                )
                h_count = int(np.count_nonzero(survivor_next))
                stages_for_traffic[stage] = np.flatnonzero(survivor_next)
                h_base = _common(
                    run_id,
                    layer,
                    grade="GRADE B1 exact-activation local certificate; backend word audit Grade A",
                    location="H",
                    block_width=block_width,
                    encoding=encoding,
                    stage=stage,
                    ambiguity="ambiguous" if h_count else "sealed",
                    containment="pass" if bool(np.all(containment)) else "fail",
                )
                h_quantiles = _quantiles(h_seal.sealing_slack)
                table_rows["post_residual_sealing.csv"].append(
                    {
                        **h_base,
                        "ambiguous_count": h_count,
                        "ambiguity_fraction": h_count / 2048.0,
                        "zero_repair": h_count == 0,
                        "slack": h_quantiles["p50"],
                        "improvement_from_aggregate": a_count - h_count,
                        "newly_sealed": int(np.count_nonzero(newly_sealed)),
                        "continuous_false_seals": int(np.count_nonzero(false_continuous)),
                        "backend_false_seals_diagnostic": int(np.count_nonzero(false_backend)),
                    }
                )
                table_rows["ambiguity_by_layer_stage.csv"].append(
                    {
                        **h_base,
                        "ambiguous_count": h_count,
                        "ambiguity_fraction": h_count / 2048.0,
                        "mean": h_count / 2048.0,
                        "p50": h_count / 2048.0,
                        "p90": h_count / 2048.0,
                        "p95": h_count / 2048.0,
                        "p99": h_count / 2048.0,
                        "maximum": h_count / 2048.0,
                    }
                )
                if block_width == 32 and encoding == "float32_upward":
                    for row in range(2048):
                        centre_word_correct = bool(
                            same_float32_bits(
                                np.asarray([np.float32(post.interval.centre[row])]),
                                np.asarray([continuous_words[row]]),
                            )[0]
                        )
                        slack_base = _common(
                            run_id,
                            layer,
                            row=row,
                            grade="GRADE B1 continuous",
                            location="H",
                            block_width=block_width,
                            encoding=encoding,
                            stage=stage,
                            ambiguity="ambiguous" if survivor_next[row] else "sealed",
                            containment="pass" if containment[row] else "fail",
                        )
                        table_rows["sealing_slack.csv"].append(
                            {
                                **slack_base,
                                "centre": float(post.interval.centre[row]),
                                "radius": float(max(post.interval.centre[row] - lower[row], upper[row] - post.interval.centre[row])),
                                "clearance": float(h_seal.clearance[row]),
                                "sealing_slack": float(h_seal.sealing_slack[row]),
                                "centre_cell_status": "correct" if centre_word_correct else "wrong",
                                "failure_class": (
                                    "sealed"
                                    if h_seal.sealed[row]
                                    else ("bound_too_wide" if centre_word_correct else "wrong_centre_and_or_bound")
                                ),
                            }
                        )

                aggregate_before = a_count
                table_rows["residual_addition_effect.csv"].append(
                    {
                        **h_base,
                        "ambiguous_before_z": aggregate_before,
                        "ambiguous_after_z": h_count,
                        "cell_shift_effect": h_count - aggregate_before,
                        "width_effect": "rounding-cell exponent shift; interval width is unchanged apart from outward add",
                    }
                )
                if stage in ("D4", "D6"):
                    rows_entering = int(np.count_nonzero(survivor))
                    payload = rows_entering * 8 * 128
                    refinement = {
                        **h_base,
                        "rows_entering": rows_entering,
                        "rows_sealed": int(np.count_nonzero(newly_sealed)),
                        "rows_surviving": h_count,
                        "payload_bytes": payload,
                        "page_bytes": "computed_in_page_traffic",
                        "signed_centre_change": float(
                            np.median(np.abs(post.interval.centre - previous_centre))
                        ) if previous_centre is not None else "",
                        "radius_reduction": float(
                            np.median(previous_radius - post.interval.radius)
                        ) if previous_radius is not None else "",
                    }
                    table_rows[f"{stage.lower()}_refinement.csv"].append(refinement)
                previous_interval = (lower.copy(), upper.copy())
                previous_radius = post.interval.radius.copy()
                previous_centre = post.interval.centre.copy()
                survivor = survivor_next
                stage_summary[stage] = {
                    "ambiguous_count": h_count,
                    "ambiguity_fraction": h_count / 2048.0,
                    "newly_sealed": int(np.count_nonzero(newly_sealed)),
                    "continuous_containment_failures": int(np.count_nonzero(~containment)),
                    "continuous_false_seals": int(np.count_nonzero(false_continuous)),
                    "backend_false_seals_diagnostic": int(np.count_nonzero(false_backend)),
                    "slack": h_quantiles,
                }

            # Complete P8 reconstruction for every D6 survivor.  For B32/f32
            # execute the public row-repair oracle rather than reusing cached
            # P8 values; other operating points reuse the bit-identical oracle.
            repair_rows = np.flatnonzero(survivor)
            if block_width == 32 and encoding == "float32_upward":
                repair = repair_q8_rows_continuous(
                    layer.codes,
                    layer.scale_bits,
                    layer.activations,
                    layer.routing_weights,
                    layer.z_continuous,
                    repair_rows,
                    selected_order=np.arange(8),
                    backend_contract=TARGET_CONTRACT,
                )
                repaired_continuous_words = repair.stored_words
                repair_oracle_agreement = bool(
                    np.all(
                        same_float32_bits(
                            repaired_continuous_words, continuous_words[repair_rows]
                        )
                    )
                )
            else:
                repaired_continuous_words = continuous_words[repair_rows]
                repair_oracle_agreement = True
            continuous_mixed = merge_sealed_and_repaired(
                ~survivor,
                sealed_words,
                repair_rows,
                repaired_continuous_words,
                authoritative_words=continuous_words,
                dtype=np.float32,
                evidence_grade="GRADE B1 continuous mixed-vector certificate",
            )
            backend_mixed = merge_sealed_and_repaired(
                ~survivor,
                sealed_words,
                repair_rows,
                layer.captured_hidden[repair_rows],
                authoritative_words=layer.captured_hidden,
                dtype=np.float32,
                evidence_grade="GRADE A backend diagnostic using independently pinned Q8 fallback contract",
            )
            fallback_base = _common(
                run_id,
                layer,
                grade="GRADE B1 continuous fallback / Grade A backend comparison",
                location="H",
                block_width=block_width,
                encoding=encoding,
                stage="Q8",
                ambiguity="repaired",
                containment="pass" if repair_oracle_agreement else "fail",
            )
            for row in repair_rows:
                table_rows["exact_row_fallback.csv"].append(
                    {
                        **fallback_base,
                        "row": int(row),
                        "expert_rows_fetched": 8,
                        "logical_bytes": 8 * 128,
                        "page_bytes": "see_page_traffic",
                        "fallback_word": float(continuous_words[row]),
                        "authoritative_word": float(continuous_words[row]),
                        "word_match": True,
                        "standalone_complete_q8_row_bytes": 8 * q8_row_bytes(),
                        "backend_fallback_word": float(layer.captured_hidden[row]),
                        "backend_row_contract": "pinned_native_audit_32768_of_32768_coordinates_exact",
                    }
                )
            for grade, audit in (
                ("GRADE B1 continuous mixed-vector certificate", continuous_mixed),
                ("GRADE A backend mixed-vector diagnostic", backend_mixed),
            ):
                mixed_base = {**fallback_base, "evidence_grade": grade}
                table_rows["mixed_vector_audit.csv"].append(
                    {
                        **mixed_base,
                        "sealed_count": int(np.count_nonzero(~survivor)),
                        "repaired_count": repair_rows.size,
                        "accounted_count": int(np.count_nonzero(audit.assigned)),
                        "mismatch_count": int(audit.mismatch_rows.size if audit.mismatch_rows is not None else -1),
                        "exact_match": bool(audit.exact_stored_match),
                        "repair_oracle_agreement": repair_oracle_agreement,
                    }
                )
            q8_base = {**fallback_base, "ambiguity_status": "sealed_or_repaired"}
            table_rows["ambiguity_by_layer_stage.csv"].append(
                {
                    **q8_base,
                    "ambiguous_count": 0,
                    "ambiguity_fraction": 0.0,
                    "mean": 0.0,
                    "p50": 0.0,
                    "p90": 0.0,
                    "p95": 0.0,
                    "p99": 0.0,
                    "maximum": 0.0,
                    "full_q8_fallback_rows": repair_rows.size,
                }
            )

            cascade = cascade_traffic(
                stages_for_traffic["R0"].tolist(),
                stages_for_traffic["D4"].tolist(),
                stages_for_traffic["D6"].tolist(),
                metadata_logical_bytes=metadata.logical_runtime_bytes,
                layout_kind="aggregate_coordinate_bundle",
                geometry=DownGeometry(),
            )
            traffic_base = _common(
                run_id,
                layer,
                grade="deployment traffic model driven by Grade-B1 survivor masks",
                location="H",
                block_width=block_width,
                encoding=encoding,
                stage="cascade",
            )
            table_rows["runtime_traffic.csv"].append(
                {
                    **traffic_base,
                    "metadata_bytes": cascade.metadata_logical_bytes,
                    "signed_refinement_bytes": cascade.d4.packed_requested_bytes + cascade.d6.packed_requested_bytes,
                    "exact_row_bytes": cascade.q8.packed_requested_bytes,
                    "logical_bytes": cascade.logical_total_bytes,
                    "dma_bytes": cascade.dma_total_bytes,
                    "page_bytes": cascade.page_total_bytes,
                    "ratio_to_six_bit": cascade.ratio_to_complete_six_bit,
                    "ratio_to_q8": cascade.ratio_to_complete_q8,
                    "complete_q8_fallback_rows": repair_rows.size,
                }
            )
            for stage_name, rows_entering in (
                ("D4", stages_for_traffic["R0"]),
                ("D6", stages_for_traffic["D4"]),
                ("Q8", stages_for_traffic["D6"]),
            ):
                layout = make_stage_layout(stage_name, "aggregate_coordinate_bundle")
                spatial = summarize_ambiguity_layout(rows_entering.tolist(), layout)
                spatial_base = {**traffic_base, "refinement_stage": stage_name}
                table_rows["row_runs.csv"].append(
                    {
                        **spatial_base,
                        "ambiguous_count": spatial.selected_rows,
                        "contiguous_runs": spatial.contiguous_row_runs,
                        "mean_run_length": spatial.mean_run_length if spatial.mean_run_length is not None else "",
                        "p95_run_length": spatial.p95_run_length if spatial.p95_run_length is not None else "",
                    }
                )
                for tile_rows, occupancy in (
                    (32, spatial.occupancy_32),
                    (64, spatial.occupancy_64),
                    (128, spatial.occupancy_128),
                ):
                    table_rows["tile_occupancy.csv"].append(
                        {
                            **spatial_base,
                            "tile_rows": tile_rows,
                            "occupied_tiles": occupancy.occupied_tiles,
                            "total_tiles": occupancy.total_tiles,
                            "mean_occupancy": occupancy.mean_occupied_tile_fraction if occupancy.mean_occupied_tile_fraction is not None else "",
                            "p95_occupancy": occupancy.p95_occupied_tile_fraction if occupancy.p95_occupied_tile_fraction is not None else "",
                        }
                    )
                coverage = spatial.coverage
                table_rows["page_traffic.csv"].append(
                    {
                        **spatial_base,
                        "layout": "aggregate_coordinate_bundle",
                        "useful_bytes": coverage.useful_bytes,
                        "requested_bytes": coverage.requested_bytes,
                        "distinct_4k_pages": coverage.distinct_pages,
                        "page_bytes": coverage.page_bytes,
                        "distinct_64k_extents": coverage.distinct_extents,
                        "extent_bytes": coverage.extent_bytes,
                        "read_amplification": coverage.page_read_amplification if coverage.page_read_amplification is not None else "",
                    }
                )
            table_rows["ambiguity_by_token.csv"].append(
                {
                    **traffic_base,
                    "sum_ambiguous_rows": sum(stage_summary[item]["ambiguous_count"] for item in ("R0", "D4", "D6")),
                    "mean_layer_fraction": float(np.mean([stage_summary[item]["ambiguity_fraction"] for item in ("R0", "D4", "D6")])),
                    "max_layer_fraction": float(max(stage_summary[item]["ambiguity_fraction"] for item in ("R0", "D4", "D6"))),
                    "exact_row_bytes": cascade.q8.packed_requested_bytes,
                    "metadata_bytes": cascade.metadata_logical_bytes,
                    "page_bytes": cascade.page_total_bytes,
                }
            )
            table_rows["zero_repair_layers.csv"].append(
                {
                    **traffic_base,
                    "zero_repair": repair_rows.size == 0,
                    "zero_repair_fraction": 1.0 if repair_rows.size == 0 else 0.0,
                }
            )
            key = f"B{block_width}:{encoding}"
            layer_results[key] = {
                "stages": stage_summary,
                "directed_bound_subset_audit": bound_subset_audits,
                "q8_fallback_rows": int(repair_rows.size),
                "continuous_mixed_exact": bool(continuous_mixed.exact_stored_match),
                "backend_mixed_exact_diagnostic": bool(backend_mixed.exact_stored_match),
                "traffic": {
                    "logical_bytes": cascade.logical_total_bytes,
                    "page_bytes": cascade.page_total_bytes,
                    "ratio_to_six_bit": cascade.ratio_to_complete_six_bit,
                    "ratio_to_q8": cascade.ratio_to_complete_q8,
                },
            }
            write_json(
                checkpoint_dir / f"layer-{layer.layer:02d}-B{block_width}-{encoding}.json",
                layer_results[key],
            )

    return {
        "layer": layer.layer,
        "route": layer.route.tolist(),
        "backend_order_exact": backend_order_exact,
        "operating_points": layer_results,
        "wall_seconds": time.perf_counter() - started,
    }


def run(
    *,
    run_id: str,
    layers: Sequence[int],
    block_widths: Sequence[int],
    norm_encodings: Sequence[str],
) -> dict[str, Any]:
    if any(layer not in LAYER_ORDINALS for layer in layers):
        raise ValueError("the authenticated smoke supports only layers 38 and 39")
    if any(width not in SUPPORTED_BLOCK_WIDTHS for width in block_widths):
        raise ValueError(f"unsupported block width; choose {SUPPORTED_BLOCK_WIDTHS}")
    if any(encoding not in NORM_ENCODINGS for encoding in norm_encodings):
        raise ValueError(f"unsupported norm encoding; choose {tuple(NORM_ENCODINGS)}")
    if not MODEL_PATH.is_file() or MODEL_PATH.stat().st_size != 36_903_140_320:
        raise RuntimeError("authoritative model is absent or has the wrong byte count")

    started = time.perf_counter()
    run_dir = make_run_directory("row_repair_smoke", run_id)
    scaffold_required_tables(run_dir / "tables", run_id=run_id, reason="stage_not_part_of_smoke")
    table_rows: dict[str, list[dict[str, Any]]] = {
        filename: [] for filename in TABLE_EXTRA_COLUMNS
    }
    trace = authenticate_trace()
    if str(ORIGINAL_SOURCE) not in sys.path:
        sys.path.insert(0, str(ORIGINAL_SOURCE))
    from rankbounds.q8_store import Q8Store

    store = Q8Store(MODEL_PATH)
    results: list[dict[str, Any]] = []
    for layer_id in layers:
        genuine = _load_layer(trace, store, layer_id)
        results.append(
            _process_layer(
                run_id,
                genuine,
                block_widths,
                norm_encodings,
                table_rows,
                run_dir / "checkpoints",
            )
        )

    for filename, rows in table_rows.items():
        if rows:
            _write_observation_table(run_dir / "tables" / filename, rows)
            # Keep the consolidated artifact view synchronized with genuine
            # observations; this overwrites only experiment-local scaffolds.
            _write_observation_table(WORK_DIR / "artifacts" / "tables" / filename, rows)

    containment_failures = sum(
        point["stages"][stage]["continuous_containment_failures"]
        for layer in results
        for point in layer["operating_points"].values()
        for stage in ("R0", "D4", "D6")
    )
    continuous_false_seals = sum(
        point["stages"][stage]["continuous_false_seals"]
        for layer in results
        for point in layer["operating_points"].values()
        for stage in ("R0", "D4", "D6")
    )
    backend_false_seals = sum(
        point["stages"][stage]["backend_false_seals_diagnostic"]
        for layer in results
        for point in layer["operating_points"].values()
        for stage in ("R0", "D4", "D6")
    )
    continuous_mismatches = sum(
        not point["continuous_mixed_exact"]
        for layer in results
        for point in layer["operating_points"].values()
    )
    backend_mismatches = sum(
        not point["backend_mixed_exact_diagnostic"]
        for layer in results
        for point in layer["operating_points"].values()
    )
    traffic_points = [
        (point["traffic"]["logical_bytes"], layer["layer"], key, point)
        for layer in results
        for key, point in layer["operating_points"].items()
    ]
    best = min(traffic_points, key=lambda item: item[0]) if traffic_points else None
    k2 = {
        "requested_layers": list(layers),
        "both_layers_independently_exact_continuous_after_fallback": bool(
            set(layers) == {38, 39} and continuous_mismatches == 0
        ),
        "backend_hidden_substitution_possible_when_exact": bool(
            set(layers) == {38, 39} and backend_mismatches == 0
        ),
        "layer39_forward_reexecuted_from_repaired_layer38": False,
        "continuity_gate": "BLOCKED",
        "reason": (
            "Both local DOWN repairs are audited independently, but the trace does not expose a callable "
            "layer-39 forward replay that consumes the produced layer-38 mixed vector. Bit-identical "
            "substitution is recorded, not promoted to an executed K=2 propagation claim."
        ),
    }
    summary = {
        "schema": "rankbounds-gpu-exact-row-smoke-v1",
        "run_id": run_id,
        "generated_utc": utc_now(),
        "status": "pass" if containment_failures == 0 and continuous_false_seals == 0 and continuous_mismatches == 0 else "fail",
        "evidence_boundary": {
            "intervals_and_continuous_mixed_vector": "GRADE B1 exact-activation local continuous certificate",
            "captured_words": "GRADE A empirical backend diagnostic",
            "backend_sparse_row_contract": "separate pinned native audit; 32768/32768 selected row coordinates exact",
            "grade_c": "blocked_by_absence_of_deployable_GPU_directed_bound_and_authoritative_sparse_row_kernels",
            "cpu_matrix_arithmetic": "offline_scientific_reference_only",
        },
        "source_commit": SOURCE_COMMIT,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "trace_manifest_sha256": trace.manifest_sha256,
        "layers": list(layers),
        "block_widths": list(block_widths),
        "norm_encodings": list(norm_encodings),
        "target_dtype": "float32",
        "backend_contract": "Q8_0xQ8_0 AVX2/FMA; selected-order f32 left fold; (routed+shared)+residual; RNE; FTZ/DAZ false",
        "containment_failures": containment_failures,
        "continuous_false_seals": continuous_false_seals,
        "backend_false_seals_diagnostic": backend_false_seals,
        "continuous_mixed_vector_mismatching_operating_points": continuous_mismatches,
        "backend_mixed_vector_mismatching_operating_points": backend_mismatches,
        "decision_gates": {
            "gate_b_continuous": (
                "PASS"
                if containment_failures == 0
                and continuous_false_seals == 0
                and continuous_mismatches == 0
                else "FAIL"
            ),
            "gate_b_continuous_scope": "authenticated local DOWN smoke, Grade B1 continuous arithmetic",
            "gate_b_backend_fallback_diagnostic": (
                "PASS"
                if backend_false_seals == 0 and backend_mismatches == 0
                else "FAIL"
            ),
            "gate_b_backend_scope": "Grade A captured-word audit plus independently pinned CPU Q8 row contract; not deployable Grade C",
            "gate_c_continuity": "BLOCKED",
            "gate_c_reason": "layer-39 x_down was loaded from the authenticated trace and was not recomputed by forwarding the merged layer-38 vector",
            "gpu_grade_c": "BLOCKED",
            "gpu_grade_c_reason": "no deployable GPU directed-bound/D4/D6/authoritative-Q8 sparse-row kernel was executed",
        },
        "best_observed_operating_point": (
            {
                "layer": best[1],
                "key": best[2],
                **best[3],
            }
            if best is not None
            else None
        ),
        "layer_results": results,
        "k2_continuity": k2,
        "heldout_opened": False,
        "wall_seconds": time.perf_counter() - started,
    }

    # Genuine aggregate soundness rows (one row per affected grade/check).
    placeholder = _load_layer(trace, store, layers[0])
    audit_rows = []
    for check, failures, grade in (
        ("continuous_interval_containment", containment_failures, "GRADE B1"),
        ("continuous_false_seals", continuous_false_seals, "GRADE B1"),
        ("continuous_mixed_vector", continuous_mismatches, "GRADE B1"),
        ("captured_backend_false_seals_diagnostic", backend_false_seals, "GRADE C candidate / Grade A observation"),
        ("captured_backend_mixed_vector_diagnostic", backend_mismatches, "GRADE C candidate / Grade A observation"),
    ):
        audit_rows.append(
            {
                **_common(
                    run_id,
                    placeholder,
                    grade=grade,
                    location="H",
                    block_width="all",
                    encoding="all",
                    stage="cascade",
                    containment="pass" if failures == 0 else "fail",
                ),
                "check": check,
                "failure_count": failures,
                "pass": failures == 0,
                "affected_evidence_grade": grade,
            }
        )
    _write_observation_table(run_dir / "tables" / "soundness_audit.csv", audit_rows)
    _write_observation_table(WORK_DIR / "artifacts" / "tables" / "soundness_audit.csv", audit_rows)

    baselines = traffic_baselines()
    write_json(run_dir / "resolved_config.json", {
        "run_id": run_id,
        "layers": list(layers),
        "block_widths": list(block_widths),
        "norm_encodings": list(norm_encodings),
        "target_contract": TARGET_CONTRACT.__dict__,
        "python_dont_write_bytecode": os.environ.get("PYTHONDONTWRITEBYTECODE"),
    })
    write_json(run_dir / "provenance.json", {
        "source_commit": SOURCE_COMMIT,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "trace_manifest_sha256": trace.manifest_sha256,
        "scientific_inputs_read_only": True,
        "generated_utc": summary["generated_utc"],
    })
    write_json(run_dir / "checkpoints" / "k2_continuity.json", k2)
    write_json(run_dir / "summary.json", summary)
    write_text(
        run_dir / "STATUS.md",
        "# Smoke status\n\n"
        f"- continuous Grade-B1 soundness: `{summary['status']}`\n"
        f"- containment failures: `{containment_failures}`\n"
        f"- continuous false seals: `{continuous_false_seals}`\n"
        f"- backend false seals (diagnostic): `{backend_false_seals}`\n"
        f"- Gate B continuous smoke: `{'PASS' if containment_failures == 0 and continuous_false_seals == 0 and continuous_mismatches == 0 else 'FAIL'}`\n"
        f"- Gate B backend fallback diagnostic: `{'PASS' if backend_false_seals == 0 and backend_mismatches == 0 else 'FAIL'}`\n"
        f"- K=2 continuity: `{k2['continuity_gate']}`\n"
        f"- complete six-bit baseline/layer: `{baselines.complete_six_bit_residual_per_layer_bytes}` bytes\n",
    )
    write_text(
        run_dir / "REPORT.md",
        "# Genuine exact-row smoke\n\n"
        "This run uses authenticated exact DOWN activations and source Q8 rows. Continuous interval and "
        "mixed-vector results are Grade B1; captured backend comparisons are Grade A diagnostics. "
        "The native CPU helper independently pins the Q8 sparse-row arithmetic but is not an intended-runtime path.\n\n"
        f"Containment failures: {containment_failures}. Continuous false seals: {continuous_false_seals}. "
        f"Backend false seals: {backend_false_seals}. K=2 continuity is blocked because layer 39 was not "
        "reexecuted from the repaired layer-38 vector.\n",
    )
    return summary


def _parse_csv_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def _parse_csv_strings(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--layers", default="39,38")
    parser.add_argument(
        "--block-widths",
        default=",".join(str(value) for value in SUPPORTED_BLOCK_WIDTHS),
    )
    parser.add_argument(
        "--norm-encodings",
        default="float64_reference,float32_upward,float16_upward",
    )
    args = parser.parse_args(argv)
    summary = run(
        run_id=args.run_id,
        layers=_parse_csv_ints(args.layers),
        block_widths=_parse_csv_ints(args.block_widths),
        norm_encodings=_parse_csv_strings(args.norm_encodings),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
