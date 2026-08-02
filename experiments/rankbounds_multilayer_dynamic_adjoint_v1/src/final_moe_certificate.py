"""Rigorous complete-final-MoE validation scope sweep.

The deployment phase reads only final-MoE inputs, fixed routes, static model
metadata, and the folded output head.  Exact continuous scores are attached
only after every full-vocabulary decision has been digest-sealed.

The implemented coarse proof deliberately uses inexpensive row-L2 metadata
for gate, up, and (in B5) down residuals.  This is a scientifically useful
fail-closed screen even when it proves too loose: unavailable signs are never
replaced by nominal Jacobians or exact target activations.  The complete head
scan compares independent row-score intervals with a direct outward
candidate-versus-competitor contraction ``(G_d-G_j)^T h`` and their sound
intersection.  This direct contraction tightens only the final head; it does
not masquerade as affine-generator propagation through the routed MoE.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

try:  # Package import used by tests and library callers.
    from . import final_moe_survivor_direct_d as survivor_d
    from .swiglu_bounds import (
        DownDirectionalEnclosure,
        Interval,
        SignedEnclosure,
        SwiGLUTaylorEnclosure,
        directional_interval,
        interval_add,
        interval_intersection,
        interval_mul,
        interval_scale,
        interval_sub,
        interval_sum,
        joint_down_directional_enclosure,
        silu_interval,
        swiglu_first_order_enclosure,
    )
except ImportError:  # Explicit file-spec runner import under a unique name.
    import final_moe_survivor_direct_d as survivor_d
    from swiglu_bounds import (
        DownDirectionalEnclosure,
        Interval,
        SignedEnclosure,
        SwiGLUTaylorEnclosure,
        directional_interval,
        interval_add,
        interval_intersection,
        interval_mul,
        interval_scale,
        interval_sub,
        interval_sum,
        joint_down_directional_enclosure,
        silu_interval,
        swiglu_first_order_enclosure,
    )


SOURCE_COMMIT = "f957a5f78faa1cf66cfbec487daf4590e0b1956b"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
G_SHA = "b51a0e348b5a87bd1bbc9896f9583c92797193cdf92f7376043ee3299e0efc6e"
V = 248_320
D = 2_048
W = 512
PAGE = 4096
RECORD_HEADER_BYTES = 96
Q8_EXPERT_PROJECTION_BYTES = 1_114_112
FOLDED_G_F64_BYTES = V * D * np.dtype("<f8").itemsize
FOLDED_G_Q8_0_BYTES = V * D // 32 * 34
RUN_ID = "final_moe_scope_sweep"
GRADE_B1 = "GRADE_B1_exact_activation_local_certificate"
GRADE_B2 = "GRADE_B2_deployable_continuous_suffix_certificate"


class FinalMoEError(RuntimeError):
    """A complete-final-MoE soundness invariant failed."""


class FinalMoeScope(str, Enum):
    """Predeclared final-MoE uncertainty scopes from the experiment contract."""

    B0_DOWN_RESIDUAL_ONLY = "B0_down_residual_only"
    B1_GATE_RESIDUAL_ONLY = "B1_gate_residual_only"
    B2_UP_RESIDUAL_ONLY = "B2_up_residual_only"
    B3_GATE_UP_RESIDUAL_EXACT_DOWN = "B3_gate_up_residual_exact_down"
    B4_EXACT_GATE_UP_DOWN_RESIDUAL = "B4_exact_gate_up_down_residual"
    B5_GATE_UP_DOWN_RESIDUAL = "B5_gate_up_down_residual"


FORBIDDEN_DEPLOYMENT_FIELDS = frozenset(
    {
        "full_hidden",
        "direct_full_hidden",
        "correction_hidden",
        "full_hidden_minus_base_hidden",
        "full_hidden_base_hidden",
        "exact_hidden_correction",
        "exact_final_residual_correction",
        "exact_target_logits",
        "target_logits",
        "exact_target_token",
        "target_token",
        "validation_label",
        "test_label",
    }
)


def _normalise_field_name(name: object) -> str:
    return str(name).strip().lower().replace(" - ", "_").replace(" ", "_")


def validate_deployment_payload(payload: Mapping[str, Any]) -> None:
    """Reject unavailable/post-decision fields, including nested mappings."""

    stack: list[tuple[str, Mapping[str, Any]]] = [("", payload)]
    violations: list[str] = []
    while stack:
        prefix, current = stack.pop()
        for key, value in current.items():
            normalised = _normalise_field_name(key)
            qualified = f"{prefix}.{key}" if prefix else str(key)
            if normalised in FORBIDDEN_DEPLOYMENT_FIELDS:
                violations.append(qualified)
            if isinstance(value, Mapping):
                stack.append((qualified, value))
    if violations:
        raise ValueError(
            "deployment payload contains unavailable/post-hoc fields: "
            + ", ".join(sorted(violations))
        )


def zero_interval(shape: tuple[int, ...]) -> Interval:
    zeros = np.zeros(shape, dtype=np.float64)
    return Interval(zeros, zeros)


def linear_map_interval(weight: Interval, vector: Interval) -> Interval:
    """Reference outward dense matrix-vector interval product."""

    if weight.lower.ndim != 2 or vector.lower.ndim != 1:
        raise ValueError("linear map requires matrix and vector intervals")
    if weight.lower.shape[1] != vector.lower.size:
        raise ValueError("linear-map shapes do not align")
    products = interval_mul(
        weight,
        Interval(vector.lower[np.newaxis, :], vector.upper[np.newaxis, :]),
    )
    return interval_sum(products, axis=1)


def center_plus_error_matrix(center: object, error: Interval) -> Interval:
    center_array = np.asarray(center, dtype=np.float64)
    if center_array.shape != error.shape:
        raise ValueError("matrix center/error shapes differ")
    return interval_add(Interval.point(center_array), error)


@dataclass(frozen=True)
class DirectionalIdentityAudit:
    left_interval: Interval
    right_interval: Interval
    intersection: Interval
    nominal_left: float
    nominal_right: float
    absolute_float_discrepancy: float


def residual_directional_identity(
    direction: object, residual: object, activation: object
) -> DirectionalIdentityAudit:
    """Audit ``q.T@(R@x) == (R.T@q).T@x`` with two outward paths."""

    q = np.asarray(direction, dtype=np.float64)
    matrix = np.asarray(residual, dtype=np.float64)
    x = np.asarray(activation, dtype=np.float64)
    if matrix.shape != (q.size, x.size):
        raise ValueError("direction/residual/activation shapes do not align")
    projected = linear_map_interval(Interval.point(matrix), Interval.point(x))
    left = directional_interval(q, projected)
    exact = joint_down_directional_enclosure(
        q,
        matrix,
        zero_interval(matrix.shape),
        x,
        zero_interval(x.shape),
    )
    right = exact.intersection
    intersection = interval_intersection(left, right)
    nominal_left = float(q @ (matrix @ x))
    nominal_right = float((matrix.T @ q) @ x)
    return DirectionalIdentityAudit(
        left_interval=left,
        right_interval=right,
        intersection=intersection,
        nominal_left=nominal_left,
        nominal_right=nominal_right,
        absolute_float_discrepancy=abs(nominal_left - nominal_right),
    )


def projection_interval(
    weight_center: object, weight_error: Interval, activation: Interval
) -> Interval:
    return linear_map_interval(
        center_plus_error_matrix(weight_center, weight_error), activation
    )


@dataclass(frozen=True)
class FinalMoeExpertEnclosure:
    scope: FinalMoeScope
    gate_interval: Interval
    up_interval: Interval
    swiglu: SwiGLUTaylorEnclosure
    down: DownDirectionalEnclosure
    routed_directional_interval: Interval
    routed_signed: SignedEnclosure


def _scope_uses_gate(scope: FinalMoeScope) -> bool:
    return scope in {
        FinalMoeScope.B1_GATE_RESIDUAL_ONLY,
        FinalMoeScope.B3_GATE_UP_RESIDUAL_EXACT_DOWN,
        FinalMoeScope.B5_GATE_UP_DOWN_RESIDUAL,
    }


def _scope_uses_up(scope: FinalMoeScope) -> bool:
    return scope in {
        FinalMoeScope.B2_UP_RESIDUAL_ONLY,
        FinalMoeScope.B3_GATE_UP_RESIDUAL_EXACT_DOWN,
        FinalMoeScope.B5_GATE_UP_DOWN_RESIDUAL,
    }


def _scope_uses_down(scope: FinalMoeScope) -> bool:
    return scope in {
        FinalMoeScope.B0_DOWN_RESIDUAL_ONLY,
        FinalMoeScope.B4_EXACT_GATE_UP_DOWN_RESIDUAL,
        FinalMoeScope.B5_GATE_UP_DOWN_RESIDUAL,
    }


def final_moe_expert_directional_enclosure(
    *,
    scope: FinalMoeScope,
    direction: object,
    routing_weight: float,
    moe_input: object,
    gate_center_weight: object,
    gate_weight_error: Interval,
    up_center_weight: object,
    up_weight_error: Interval,
    down_center_weight: object,
    down_weight_error: Interval,
    derivative_subdivisions: int = 32,
) -> FinalMoeExpertEnclosure:
    """Enclose one selected expert's complete routed scalar contribution."""

    q = np.asarray(direction, dtype=np.float64)
    h = np.asarray(moe_input, dtype=np.float64)
    gate_center_matrix = np.asarray(gate_center_weight, dtype=np.float64)
    up_center_matrix = np.asarray(up_center_weight, dtype=np.float64)
    down_center_matrix = np.asarray(down_center_weight, dtype=np.float64)
    if gate_center_matrix.shape != up_center_matrix.shape:
        raise ValueError("gate and up matrix shapes differ")
    intermediate, residual_width = gate_center_matrix.shape
    if h.shape != (residual_width,):
        raise ValueError("MoE input width does not match gate/up")
    if down_center_matrix.shape != (q.size, intermediate):
        raise ValueError("down matrix does not match direction/intermediate width")

    gate_error = (
        gate_weight_error
        if _scope_uses_gate(scope)
        else zero_interval(gate_center_matrix.shape)
    )
    up_error = (
        up_weight_error
        if _scope_uses_up(scope)
        else zero_interval(up_center_matrix.shape)
    )
    down_error = (
        down_weight_error
        if _scope_uses_down(scope)
        else zero_interval(down_center_matrix.shape)
    )
    h_interval = Interval.point(h)
    gate = projection_interval(gate_center_matrix, gate_error, h_interval)
    up = projection_interval(up_center_matrix, up_error, h_interval)

    # The binary64 products are only expansion centres.  Their complete
    # outward projection intervals remain in gate_delta/up_delta.
    gate_nominal = gate_center_matrix @ h
    up_nominal = up_center_matrix @ h
    gate_delta = interval_sub(gate, Interval.point(gate_nominal))
    up_delta = interval_sub(up, Interval.point(up_nominal))
    swiglu = swiglu_first_order_enclosure(
        gate_nominal,
        up_nominal,
        gate_delta,
        up_delta,
        derivative_subdivisions=derivative_subdivisions,
    )

    x_center = swiglu.intersection.midpoint()
    x_error = interval_sub(swiglu.intersection, Interval.point(x_center))
    down = joint_down_directional_enclosure(
        q,
        down_center_matrix,
        down_error,
        x_center,
        x_error,
    )
    routed = interval_scale(down.intersection, float(routing_weight))
    return FinalMoeExpertEnclosure(
        scope=scope,
        gate_interval=gate,
        up_interval=up,
        swiglu=swiglu,
        down=down,
        routed_directional_interval=routed,
        routed_signed=SignedEnclosure.from_interval(routed),
    )


def sum_routed_expert_intervals(expert_intervals: list[Interval]) -> Interval:
    if not expert_intervals:
        return Interval.point(0.0)
    result = expert_intervals[0]
    for interval in expert_intervals[1:]:
        result = interval_add(result, interval)
    return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        .encode("ascii")
    ).hexdigest()


def load_file_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write_json(path: Path, value: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return sha256_file(path)


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> str:
    materialized = [dict(row) for row in rows]
    if not materialized:
        raise FinalMoEError(f"empty table: {path.name}")
    fields: list[str] = []
    for row in materialized:
        for name in row:
            if name not in fields:
                fields.append(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(materialized)
    os.replace(temporary, path)
    return sha256_file(path)


def _declared_output(manifest: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    outputs = manifest.get("output_files")
    if isinstance(outputs, Mapping) and isinstance(outputs.get(name), Mapping):
        return outputs[name]
    raw = manifest.get("raw_files")
    matches = [item for item in raw or () if isinstance(item, Mapping) and item.get("path") == name]
    if len(matches) != 1:
        raise FinalMoEError(f"trace manifest lacks {name}")
    return matches[0]


def load_x_gu(
    *, trace_root: Path, selection: Sequence[tuple[str, int]], trace_sha: Mapping[tuple[str, int], str]
) -> tuple[dict[tuple[str, int], np.ndarray], list[dict[str, object]]]:
    """Selectively read only final-layer MoE inputs; never open logits/targets."""

    by_sequence: dict[str, set[int]] = {}
    for sequence, position in selection:
        if "_test_" in sequence or sequence.endswith("_test"):
            raise FinalMoEError("test sequence reached validation x_gu loader")
        by_sequence.setdefault(sequence, set()).add(int(position))
    result: dict[tuple[str, int], np.ndarray] = {}
    events: list[dict[str, object]] = []
    for sequence, positions in sorted(by_sequence.items()):
        directory = trace_root / f"{sequence}__offset_000"
        manifest_path = directory / "manifest.json"
        metadata_path = directory / "tensors.jsonl"
        payload_path = directory / "tensors.bin"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_sha = sha256_file(manifest_path)
        if any(trace_sha[(sequence, position)] != manifest_sha for position in positions):
            raise FinalMoEError("trace manifest SHA differs from deployment token")
        metadata_decl = _declared_output(manifest, "tensors.jsonl")
        payload_decl = _declared_output(manifest, "tensors.bin")
        if (
            metadata_path.stat().st_size != int(metadata_decl.get("bytes", -1))
            or sha256_file(metadata_path) != str(metadata_decl.get("sha256", ""))
            or payload_path.stat().st_size != int(payload_decl.get("bytes", -1))
        ):
            raise FinalMoEError("trace metadata/payload declaration differs")
        entries: dict[int, dict[str, Any]] = {}
        with metadata_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if (
                    row.get("name") == "attn_post_norm-39"
                    and row.get("semantic_role") == "x_gu"
                    and int(row.get("token_position", -1)) in positions
                ):
                    position = int(row["token_position"])
                    if position in entries:
                        raise FinalMoEError("duplicate x_gu trace entry")
                    entries[position] = row
        if set(entries) != positions:
            raise FinalMoEError(f"x_gu coverage differs for {sequence}")
        with payload_path.open("rb", buffering=0) as stream:
            for position in sorted(positions):
                row = entries[position]
                if row.get("dtype") != "f32" or tuple(row.get("shape", ())) != (2048, 1, 1, 1):
                    raise FinalMoEError("x_gu geometry differs")
                offset, length = int(row["payload_offset"]), int(row["payload_length"])
                if length != D * 4:
                    raise FinalMoEError("x_gu payload byte count differs")
                stream.seek(offset)
                payload = stream.read(length)
                observed = hashlib.sha256(payload).hexdigest()
                if observed != str(row.get("payload_sha256", "")):
                    raise FinalMoEError("x_gu payload SHA differs")
                result[(sequence, position)] = np.frombuffer(payload, dtype="<f4").astype(
                    np.float64
                )
                events.append(
                    {
                        "sequence": sequence,
                        "token_position": position,
                        "role": "x_gu",
                        "payload_offset": offset,
                        "payload_bytes": length,
                        "payload_sha256": observed,
                        "final_logits_opened": False,
                        "target_opened": False,
                        "test_opened": False,
                    }
                )
    return result, events


def point_matvec(matrix: np.ndarray, vector: np.ndarray, builder: Any) -> Interval:
    center, radius = builder.signed_matvec_interval(matrix, vector)
    return Interval.from_center_radius(center, radius)


def interval_matvec(matrix: np.ndarray, value: Interval, builder: Any) -> Interval:
    signed = SignedEnclosure.from_interval(value)
    center, rounding = builder.signed_matvec_interval(matrix, signed.center)
    propagation = builder.nonnegative_matmul_upper(
        np.abs(matrix), np.asarray(signed.radius, dtype=np.float64)[:, None]
    )[:, 0]
    radius = builder.up(rounding + propagation)
    return Interval.from_center_radius(center, radius)


def residual_l2_interval(
    base: np.ndarray,
    residual: np.ndarray,
    vector: np.ndarray,
    *,
    builder: Any,
    compact: Any,
) -> tuple[Interval, np.ndarray, int]:
    """Base signed centre plus FLOAT16_UPWARD per-row residual L2 radius."""

    base_interval = point_matvec(base, vector, builder)
    row_norm = builder.l2_upper_nonnegative(np.abs(residual), axis=1)
    encoded = compact.encode_float16_upper(row_norm)
    decoded = compact.decode_float16_upper(encoded)
    compact.verify_upper_decode(row_norm, decoded)
    xnorm = builder.l2_upper_nonnegative(np.abs(vector))
    radius = builder.nonnegative_product_upper(decoded, xnorm)
    residual_interval = Interval.from_center_radius(np.zeros_like(radius), radius)
    return interval_add(base_interval, residual_interval), decoded, int(encoded.nbytes)


def down_residual_interval(
    base: np.ndarray,
    residual: np.ndarray,
    x: Interval,
    *,
    builder: Any,
    compact: Any,
) -> tuple[Interval, np.ndarray, int]:
    """Sound joint uncertain-input/uncertain-down row-L2 enclosure."""

    base_effect = interval_matvec(base, x, builder)
    row_norm = builder.l2_upper_nonnegative(np.abs(residual), axis=1)
    encoded = compact.encode_float16_upper(row_norm)
    decoded = compact.decode_float16_upper(encoded)
    compact.verify_upper_decode(row_norm, decoded)
    xnorm = builder.l2_upper_nonnegative(x.max_abs())
    radius = builder.nonnegative_product_upper(decoded, xnorm)
    residual_effect = Interval.from_center_radius(np.zeros_like(radius), radius)
    return interval_add(base_effect, residual_effect), decoded, int(encoded.nbytes)


def score_row_interval(
    row: object, hidden_center: object, hidden_radius: object, *, builder: Any
) -> tuple[float, float]:
    """Enclose one vocabulary-row score with the builder's 2-D API."""

    vocabulary_row = np.asarray(row, dtype=np.float64)
    center_vector = np.asarray(hidden_center, dtype=np.float64)
    radius_vector = np.asarray(hidden_radius, dtype=np.float64)
    if (
        vocabulary_row.ndim != 1
        or center_vector.shape != vocabulary_row.shape
        or radius_vector.shape != vocabulary_row.shape
        or np.any(radius_vector < 0.0)
    ):
        raise ValueError("score-row geometry or radius differs")
    center, rounding = builder.signed_matvec_interval(
        vocabulary_row[np.newaxis, :], center_vector
    )
    propagation = builder.nonnegative_product_upper(
        np.abs(vocabulary_row), radius_vector
    )
    total_radius = builder.up(
        rounding[0] + builder.nonnegative_sum_upper(propagation)
    )
    return float(center[0]), float(total_radius)


MARGIN_BOUND_MODES = (
    "hidden_coordinate_rowwise_scores",
    "candidate_competitor_scalar_directional",
    "rowwise_directional_intersection",
)


def direct_margin_chunk_interval(
    *,
    candidate_rows: object,
    competitor_rows: object,
    hidden_centres: object,
    hidden_radii: object,
    candidates: object,
    builder: Any,
    row_batch: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Enclose ``(G_d-G_j)^T h`` directly for every row/scenario.

    ``G_d-G_j`` is formed as an outward interval, rather than treating a
    rounded binary64 subtraction as exact.  If ``q = q_c + dq`` and
    ``h = h_c + dh``, the returned radius contains the dot-product rounding,
    ``dq^T h_c``, and ``q^T dh`` (the latter uses an upper bound on ``|q|``
    and therefore also contains ``dq^T dh``).

    Scenarios sharing a runtime candidate are evaluated together.  The
    additional row batching bounds the temporary ``[rows, 2048]`` difference
    matrix independently of the caller's vocabulary chunk size.
    """

    rows = np.asarray(competitor_rows, dtype=np.float64)
    candidate_matrix = np.asarray(candidate_rows, dtype=np.float64)
    centres = np.asarray(hidden_centres, dtype=np.float64)
    radii = np.asarray(hidden_radii, dtype=np.float64)
    candidate_ids = np.asarray(candidates, dtype=np.int64)
    if (
        rows.ndim != 2
        or candidate_matrix.ndim != 2
        or centres.ndim != 2
        or radii.shape != centres.shape
        or rows.shape[1] != centres.shape[0]
        or candidate_matrix.shape != (centres.shape[1], rows.shape[1])
        or candidate_ids.shape != (centres.shape[1],)
        or np.any(radii < 0.0)
        or row_batch < 1
    ):
        raise ValueError("direct-margin geometry differs")

    out_center = np.empty((rows.shape[0], centres.shape[1]), dtype=np.float64)
    out_radius = np.empty_like(out_center)
    groups: dict[int, list[int]] = {}
    for column, candidate in enumerate(candidate_ids):
        groups.setdefault(int(candidate), []).append(column)

    for start in range(0, rows.shape[0], row_batch):
        stop = min(rows.shape[0], start + row_batch)
        row_block = rows[start:stop]
        zero = np.zeros_like(row_block)
        for candidate, columns_raw in groups.items():
            columns = np.asarray(columns_raw, dtype=np.int64)
            candidate_row = candidate_matrix[int(columns[0])]
            # Candidate equality is authenticated by the caller-provided IDs;
            # reject an accidental grouping mismatch before using one row for
            # several scenarios.
            if not np.all(candidate_matrix[columns] == candidate_row):
                raise ValueError(f"candidate-row mismatch for candidate {candidate}")
            repeated = np.broadcast_to(candidate_row, row_block.shape)
            q_center, q_radius = builder.subtract_intervals(
                repeated, zero, row_block, zero
            )
            selected_centres = centres[:, columns]
            selected_radii = radii[:, columns]
            center, dot_rounding = builder.signed_matmul_interval(
                q_center, selected_centres
            )
            q_error_on_center = builder.nonnegative_matmul_upper(
                q_radius, np.abs(selected_centres)
            )
            q_absolute_upper = builder.interval_absolute_upper(q_center, q_radius)
            hidden_propagation = builder.nonnegative_matmul_upper(
                q_absolute_upper, selected_radii
            )
            radius = builder.up(
                builder.up(dot_rounding + q_error_on_center)
                + hidden_propagation
            )
            out_center[start:stop, columns] = center
            out_radius[start:stop, columns] = radius
    return out_center, out_radius


def complete_margin_chunk_intervals(
    *,
    candidate_rows: object,
    competitor_rows: object,
    hidden_centres: object,
    hidden_radii: object,
    candidates: object,
    candidate_score_centres: object,
    candidate_score_radii: object,
    builder: Any,
    directional_row_batch: int = 512,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return rowwise, direct-``q``, and intersected margin endpoints."""

    rows = np.asarray(competitor_rows, dtype=np.float64)
    centres = np.asarray(hidden_centres, dtype=np.float64)
    radii = np.asarray(hidden_radii, dtype=np.float64)
    candidate_centres = np.asarray(candidate_score_centres, dtype=np.float64)
    candidate_radii = np.asarray(candidate_score_radii, dtype=np.float64)
    if candidate_centres.shape != (centres.shape[1],) or candidate_radii.shape != (
        centres.shape[1],
    ):
        raise ValueError("candidate-score geometry differs")

    score_center, score_rounding = builder.signed_matmul_interval(rows, centres)
    score_propagation = builder.nonnegative_matmul_upper(np.abs(rows), radii)
    score_radius = builder.up(score_rounding + score_propagation)
    rowwise_center = candidate_centres[None, :] - score_center
    rowwise_radius = builder.up(candidate_radii[None, :] + score_radius)
    rowwise_lower = builder.down(rowwise_center - rowwise_radius)
    rowwise_upper = builder.up(rowwise_center + rowwise_radius)

    direct_center, direct_radius = direct_margin_chunk_interval(
        candidate_rows=candidate_rows,
        competitor_rows=rows,
        hidden_centres=centres,
        hidden_radii=radii,
        candidates=candidates,
        builder=builder,
        row_batch=directional_row_batch,
    )
    direct_lower = builder.down(direct_center - direct_radius)
    direct_upper = builder.up(direct_center + direct_radius)
    intersection_lower = np.maximum(rowwise_lower, direct_lower)
    intersection_upper = np.minimum(rowwise_upper, direct_upper)
    if np.any(intersection_lower > intersection_upper):
        row, column = np.argwhere(intersection_lower > intersection_upper)[0]
        raise FinalMoEError(
            "rowwise/directional interval intersection is empty at "
            f"chunk row {int(row)}, scenario {int(column)}"
        )
    return {
        "hidden_coordinate_rowwise_scores": (rowwise_lower, rowwise_upper),
        "candidate_competitor_scalar_directional": (direct_lower, direct_upper),
        "rowwise_directional_intersection": (
            intersection_lower,
            intersection_upper,
        ),
    }


def swiglu_coordinate(gate: Interval, up: Interval) -> tuple[Interval, dict[str, float]]:
    silu = silu_interval(gate)
    assert isinstance(silu, Interval)
    value = interval_mul(silu, up)
    return value, {
        "cross_radius_sum": float("nan"),
        "curvature_radius_sum": float("nan"),
        "remainder_radius_sum": float("nan"),
    }


def swiglu_taylor(gate: Interval, up: Interval) -> tuple[Interval, dict[str, float]]:
    gate_signed, up_signed = SignedEnclosure.from_interval(gate), SignedEnclosure.from_interval(up)
    gate_delta = Interval.from_center_radius(
        np.zeros_like(gate_signed.center), gate_signed.radius
    )
    up_delta = Interval.from_center_radius(
        np.zeros_like(up_signed.center), up_signed.radius
    )
    enclosure = swiglu_first_order_enclosure(
        gate_signed.center, up_signed.center, gate_delta, up_delta
    )
    return enclosure.intersection, {
        "cross_radius_sum": float(np.sum(enclosure.cross_radius)),
        "curvature_radius_sum": float(np.sum(enclosure.silu_curvature_radius)),
        "remainder_radius_sum": float(np.sum(enclosure.remainder_radius)),
    }


def _lowest_argmax(values: np.ndarray) -> int:
    maximum = float(np.max(values))
    return int(np.flatnonzero(values == maximum)[0])


def _common(
    *, token: Any, candidate: int, scope: str, method: str, grade: str
) -> dict[str, object]:
    return {
        "run_id": RUN_ID,
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "trace_sha": token.trace_manifest_sha256,
        "split": "validation",
        "sequence": token.sequence_id,
        "token_position": int(token.token_position),
        "candidate": candidate,
        "competitor": "all_vocabulary",
        "evidence_grade": grade,
        "suffix_depth": 1,
        "uncertainty_scope": scope,
        "layer": 39,
        "projection": "gate+up+down" if scope == "B5" else scope,
        "expert": "all_8_selected",
        "basis": "not_applicable",
        "rank": 0,
        "landmark_count": 0,
        "storage_budget": "final_layer_row_norm_metadata",
        "precision_stage": "coarse_interval",
        "nonlinear_method": method,
        "complete_vocabulary_status": "complete_0_through_248319_exactly_once",
        "containment_status": "contained",
        "test_opened_status": False,
    }


def proof_metadata_traffic(scope: str) -> dict[str, int]:
    """Return logical and concrete page traffic for selected-expert norms.

    Each selected expert/projection is a separately authenticated record.  A
    down record contains 4,096 payload bytes and therefore occupies two 4-KiB
    pages once its 96-byte identity/checksum header is included.  Keeping this
    calculation in one pure helper makes it difficult for report code to
    silently charge one header per projection instead of one per record.
    """

    projection_values = {
        "gate": W if scope in {"B1", "B3", "B5"} else 0,
        "up": W if scope in {"B2", "B3", "B5"} else 0,
        "down": D if scope == "B5" else 0,
    }
    result: dict[str, int] = {}
    logical_total = 0
    pages_total = 0
    for projection, values in projection_values.items():
        if values:
            payload = 8 * values * 2
            headers = 8 * RECORD_HEADER_BYTES
            record_bytes = values * 2 + RECORD_HEADER_BYTES
            pages = 8 * math.ceil(record_bytes / PAGE)
        else:
            payload = headers = pages = 0
        result[f"{projection}_metadata_payload_bytes"] = payload
        result[f"{projection}_metadata_header_bytes"] = headers
        result[f"{projection}_metadata_pages_4k"] = pages
        logical_total += payload + headers
        pages_total += pages
    result["logical_proof_bytes"] = logical_total
    result["pages_4k"] = pages_total
    result["page_bytes"] = pages_total * PAGE
    return result


def low_memory_complete_scan_traffic(scope: str) -> dict[str, int | str]:
    """Charge the complete folded-G interval pass required by this runner.

    A fused/resident head is retained only as a hypothetical projection.  The
    low-memory experimental gate uses the actual cache-cold binary64 folded-G
    pass plus the authenticated residual metadata.
    """

    metadata = proof_metadata_traffic(scope)
    g_pages = math.ceil(FOLDED_G_F64_BYTES / PAGE)
    return {
        **metadata,
        "metadata_logical_proof_bytes": metadata["logical_proof_bytes"],
        "metadata_pages_4k": metadata["pages_4k"],
        "metadata_page_bytes": metadata["page_bytes"],
        "folded_g_interval_pass_logical_bytes": FOLDED_G_F64_BYTES,
        "folded_g_interval_pass_pages_4k": g_pages,
        "folded_g_interval_pass_page_bytes": g_pages * PAGE,
        "logical_proof_bytes": metadata["logical_proof_bytes"] + FOLDED_G_F64_BYTES,
        "pages_4k": metadata["pages_4k"] + g_pages,
        "page_bytes": metadata["page_bytes"] + g_pages * PAGE,
        "hypothetical_fused_resident_logical_bytes": metadata["logical_proof_bytes"],
        "hypothetical_fused_resident_pages_4k": metadata["pages_4k"],
        "gate_traffic_contract": "low_memory_actual_full_folded_G_interval_pass",
    }


def exact_projection_q8_dependency(scope: str) -> tuple[str, int]:
    """Disclose exact-Q8 projections assumed fixed by each diagnostic scope."""

    projections = {
        "B1": ("up", "down"),
        "B2": ("gate", "down"),
        "B3": ("down",),
        "B5": (),
    }.get(scope, ())
    return "+".join(projections) if projections else "none", (
        len(projections) * 8 * Q8_EXPERT_PROJECTION_BYTES
    )


def nonlinear_summary_rows(
    *, traces: Sequence[Any], nonlinear_budget: Mapping[tuple[int, str, str], Mapping[str, float]]
) -> list[dict[str, object]]:
    """Build aggregate nonlinear rows without capturing a stale token row."""

    methods = ("coordinate_interval", "first_order_plus_remainder_intersection")
    result: list[dict[str, object]] = []
    for method in methods:
        row = {
            **_common(
                token=traces[0],
                candidate=0,
                scope="B5",
                method=method,
                grade=GRADE_B2,
            ),
            "sequence": "aggregate_4_sequences",
            "token_position": "aggregate_32_positions",
            "candidate": "runtime_shadow",
            "nonlinear_method": method,
            "method_status": "implemented_genuine_complete_vocabulary",
            "projection_mode": "compared_rowwise_direct_q_and_intersection",
            "directional_full_vocabulary_implementation": (
                "complete_q_equals_Gd_minus_Gj_after_hidden_coordinate_enclosure"
            ),
            "affine_generator_directional_status": (
                "unavailable_row_L2_metadata_does_not_encode_shared_generators"
            ),
            "positions": len(traces),
            "cross_radius_sum": sum(
                nonlinear_budget[(i, "B5", method)]["cross_radius_sum"]
                for i in range(len(traces))
            ),
            "curvature_radius_sum": sum(
                nonlinear_budget[(i, "B5", method)]["curvature_radius_sum"]
                for i in range(len(traces))
            ),
            "remainder_radius_sum": sum(
                nonlinear_budget[(i, "B5", method)]["remainder_radius_sum"]
                for i in range(len(traces))
            ),
        }
        result.append(row)
    result.append(
        {
            **_common(
                token=traces[0],
                candidate=0,
                scope="B5",
                method="affine_generator_directional",
                grade="not_applicable_unavailable",
            ),
            "sequence": "aggregate_4_sequences",
            "token_position": "aggregate_32_positions",
            "candidate": "runtime_shadow",
            "nonlinear_method": "affine_generator_directional",
            "method_status": "unavailable_not_executed",
            "unavailable_reason": (
                "FLOAT16_UPWARD row-L2 weight metadata supplies coordinate boxes but no "
                "shared signed affine generators linking gate, up, and down residuals; "
                "the controlled affine helper therefore cannot be instantiated as a "
                "genuine deployment path"
            ),
            "projection_mode": "unavailable",
            "directional_full_vocabulary_implementation": "unavailable",
            "affine_generator_directional_status": "unavailable_not_executed",
            "positions": len(traces),
            "cross_radius_sum": "unavailable",
            "curvature_radius_sum": "unavailable",
            "remainder_radius_sum": "unavailable",
        }
    )
    return result


def stage_a_scope_rows(stage_a_summary: Mapping[str, Any]) -> list[dict[str, object]]:
    """Authenticate B0/B4 aggregate rows from the completed Stage-A run."""

    if stage_a_summary.get("status") != "complete":
        raise FinalMoEError("Stage-A result is not complete")
    metrics = stage_a_summary.get("selected_metrics")
    if not isinstance(metrics, Mapping):
        raise FinalMoEError("Stage-A summary lacks selected_metrics")
    required = {
        "positions",
        "correct_candidates",
        "conditional_certification",
        "unconditional_certification",
        "median_logical_bytes",
        "p95_logical_bytes",
        "containment_failures",
        "false_certificates",
    }
    missing = required - metrics.keys()
    if missing:
        raise FinalMoEError(f"Stage-A selected metrics missing: {sorted(missing)}")
    if int(metrics["positions"]) != 32 or int(metrics["correct_candidates"]) != 31:
        raise FinalMoEError("Stage-A validation corpus differs")
    result: list[dict[str, object]] = []
    for scope in ("B0", "B4"):
        result.append(
            {
                "run_id": RUN_ID,
                "source_commit": SOURCE_COMMIT,
                "model_sha": MODEL_SHA,
                "trace_sha": "four_authenticated_validation_sequences",
                "split": "validation",
                "sequence": "aggregate_4_sequences",
                "token_position": "aggregate_32_positions",
                "candidate": "runtime_shadow",
                "candidate_source": "rank_zero_shadow_candidate",
                "competitor": "all_vocabulary",
                "evidence_grade": GRADE_B2,
                "suffix_depth": 1,
                "uncertainty_scope": scope,
                "layer": 39,
                "projection": "down",
                "expert": "selected_top8",
                "basis": "not_applicable",
                "rank": 0,
                "landmark_count": 0,
                "storage_budget": "candidate_major_width512",
                "precision_stage": "FLOAT16_UPWARD_then_D4_D6_exact",
                "nonlinear_method": "exact_gate_up_materialized_x_down",
                "projection_mode": "candidate_major_directional_down_rows",
                "complete_vocabulary_status": "complete_0_through_248319_exactly_once",
                "containment_status": "contained",
                "test_opened_status": False,
                "scope_contract_note": (
                    "deployable under the down-only declared uncertainty contract; "
                    "diagnostic partial scope for complete-MoE comparison"
                ),
                "norm_encoding": stage_a_summary.get("selected_encoding", "unavailable"),
                "positions": int(metrics["positions"]),
                "correct_candidates": int(metrics["correct_candidates"]),
                "candidate_agreement": int(metrics["correct_candidates"])
                / int(metrics["positions"]),
                "certificates": int(
                    round(
                        float(metrics["conditional_certification"])
                        * int(metrics["correct_candidates"])
                    )
                ),
                "conditional_certification": float(metrics["conditional_certification"]),
                "unconditional_certification": float(metrics["unconditional_certification"]),
                "survivor_p50": metrics.get("coarse_survivor_p50", "see_stage_A_table"),
                "survivor_p95": metrics.get("coarse_survivor_p95", "see_stage_A_table"),
                "survivor_max": metrics.get("coarse_survivor_max", "see_stage_A_table"),
                "median_logical_bytes": float(metrics["median_logical_bytes"]),
                "p95_logical_bytes": float(metrics["p95_logical_bytes"]),
                "containment_failures": int(metrics["containment_failures"]),
                "false_certificates": int(metrics["false_certificates"]),
            }
        )
    return result


def select_b5_operating_point(
    scope_rows: Sequence[Mapping[str, object]],
) -> Mapping[str, object]:
    """Select B5 across every nonlinear and margin-bound comparison mode."""

    rows = [row for row in scope_rows if row.get("uncertainty_scope") == "B5"]
    if not rows:
        raise FinalMoEError("B5 operating-point comparison is empty")
    expected_modes = set(MARGIN_BOUND_MODES)
    observed_modes = {str(row.get("margin_bound_mode")) for row in rows}
    if observed_modes != expected_modes:
        raise FinalMoEError(
            "B5 operating-point comparison lacks margin modes: "
            f"expected={sorted(expected_modes)}, observed={sorted(observed_modes)}"
        )
    # All three head modes consume the same static row-norm streams.  Select
    # first by proven-certificate count, then by survivor geometry and finally
    # deterministically by declared method/mode.
    return min(
        rows,
        key=lambda row: (
            -int(row["certificates"]),
            float(row["survivor_p50"]),
            float(row["survivor_p95"]),
            int(row["survivor_max"]),
            str(row["nonlinear_method"]),
            str(row["margin_bound_mode"]),
        ),
    )


def run(
    work_dir: Path,
    chunk_rows: int = 4096,
    directional_row_batch: int = 512,
) -> dict[str, Any]:
    started = time.perf_counter()
    work = Path(work_dir).resolve()
    repo = work.parents[1]
    adaptive = repo / "experiments" / "rankbounds_adaptive_survivor_refinement_v1"
    direct = repo / "experiments" / "rankbounds_candidate_major_direct_pair_v1"
    trace_source = repo / "experiments" / "rankbounds_token_certification_v1"
    dual_source = repo / "experiments" / "rankbounds_signed_dual_atlas_v1"
    run_dir = work / "runs" / RUN_ID
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    write_json(
        run_dir / "resolved_config.json",
        {
            "source_commit": SOURCE_COMMIT,
            "scopes": ["B0", "B1", "B2", "B3", "B4", "B5"],
            "nonlinear_methods": ["coordinate_interval", "first_order_plus_remainder_intersection"],
            "margin_bound_modes": list(MARGIN_BOUND_MODES),
            "affine_generator_directional": (
                "unavailable_row_L2_metadata_does_not_encode_shared_generators"
            ),
            "residual_metadata": "FLOAT16_UPWARD_row_L2",
            "survivor_direct_D": {
                "stages": ["D4", "D6", "DEXACT"],
                "coefficient_source": "candidate_major_Rd_transpose_times_Gd_minus_Gj",
                "activation_contract": "gate_up_derived_interval_not_exact_x",
                "max_survivors": survivor_d.DEFAULT_MAX_SURVIVORS,
                "page_budget_bytes": survivor_d.FULL_FINAL_MOE_SIX_BIT_BYTES,
                "comparison_Q8_bytes": survivor_d.FULL_FINAL_MOE_Q8_BYTES,
                "record_encoding": "binary64_lower_upper_endpoints_each_stage",
                "logical_bytes_per_expert_stage": survivor_d.stage_payload_per_route(
                    "D4"
                ),
                "conservative_pages_per_expert_stage": survivor_d.stage_pages_per_route(
                    "D4"
                ),
                "compact_D4_D6_status": "not_implemented_not_charged",
                "page_layout": "expert_specific_separate_endpoint_arrays",
                "selection_inputs": "runtime_survivor_counts_only",
            },
            "stage_B_gate_traffic_contract": (
                "low_memory_actual_full_folded_G_interval_pass_plus_metadata_and_refinement"
            ),
            "fused_resident_folded_G": "hypothetical_projection_not_gate_eligible",
            "chunk_rows": chunk_rows,
            "directional_row_batch": directional_row_batch,
            "test_opened": False,
        },
    )
    fixed = load_file_module("rbm_final_moe_fixed", adaptive / "src" / "fixed_width_cascade.py")
    trace_loader = load_file_module(
        "rbm_final_moe_trace_loader", adaptive / "src" / "deployment_trace_loader.py"
    )
    compact = load_file_module("rbm_final_moe_compact", adaptive / "src" / "compact_norms.py")
    builder = load_file_module("rbm_final_moe_builder", direct / "src" / "candidate_major_builder.py")
    source_modules = fixed._load_source_modules(repo)
    gsc = source_modules.gsc
    selection, _, _ = fixed.authenticate_scan(direct)
    g_path = (
        repo
        / "experiments"
        / "rankbounds_folded_mips_certificate_v1"
        / "databases"
        / "genuine_factor_validation"
        / "G_folded.f64"
    )
    g, g_auth = gsc.open_folded_g(g_path, verify_hash=True)
    if str(g_auth.sha256) != G_SHA:
        raise FinalMoEError("folded G SHA differs")
    adaptive_src = str((adaptive / "src").resolve())
    if adaptive_src in sys.path:
        sys.path.remove(adaptive_src)
    sys.path.insert(0, adaptive_src)
    genuine = fixed._deployment_only_validation_inputs(
        g=g,
        model_path=repo / "Qwen3.6-35B-A3B-Q8_0.gguf",
        trace_source=trace_source,
        dual_source=dual_source,
        selection=selection,
    )
    deploy_by_key = {
        (token.sequence, int(token.position)): token for token in genuine.deployment
    }
    trace_batch = trace_loader.load_selective_deployment_traces(
        trace_source=trace_source, dual_source=dual_source, splits=("validation",)
    )
    selected_set = set(selection)
    traces = tuple(
        sorted(
            (
                token
                for token in trace_batch.tokens
                if (token.sequence_id, int(token.token_position)) in selected_set
            ),
            key=lambda token: selection.index((token.sequence_id, int(token.token_position))),
        )
    )
    if len(traces) != 32:
        raise FinalMoEError("validation trace selection differs")
    for token in traces:
        deployment = deploy_by_key[(token.sequence_id, int(token.token_position))]
        validate_deployment_payload(
            {
                "h0": deployment.h0,
                "selected_expert_ids": token.selected_experts,
                "routing_weights": token.routing_weights,
                "moe_input": "authenticated_selective_x_gu_range",
                "shadow_candidate_id": int(deployment.candidate),
                "proof_metadata_hash": G_SHA,
            }
        )
    x_gu, xgu_events = load_x_gu(
        trace_root=trace_source / "traces" / "pilot_128_q8_contract_20260730",
        selection=selection,
        trace_sha={
            (token.sequence_id, int(token.token_position)): token.trace_manifest_sha256
            for token in traces
        },
    )

    scenario_keys = (
        ("B1", "coordinate_interval", GRADE_B1),
        ("B2", "coordinate_interval", GRADE_B1),
        ("B3", "coordinate_interval", GRADE_B1),
        ("B3", "first_order_plus_remainder_intersection", GRADE_B1),
        ("B5", "coordinate_interval", GRADE_B2),
        ("B5", "first_order_plus_remainder_intersection", GRADE_B2),
    )
    hidden: dict[tuple[int, str, str], Interval] = {}
    b5_methods = tuple(
        sorted({method for scope, method, _grade in scenario_keys if scope == "B5"})
    )
    # These are deployment-state intervals, not captured exact down inputs.
    # Survivor direct-D refinement must contract its coefficient intervals
    # against exactly these gate/up-derived x intervals.
    b5_x_intervals: dict[
        tuple[int, str, int], survivor_d.DerivedActivationInterval
    ] = {}
    b5_base_hidden: dict[tuple[int, str], Interval] = {}
    for index, token in enumerate(traces):
        fixed_hidden = np.asarray(token.residual_pre_moe, dtype=np.float64) + np.asarray(
            token.shared_expert_gated, dtype=np.float64
        )
        for scope, method, _ in scenario_keys:
            hidden[(index, scope, method)] = Interval.point(fixed_hidden)
        for method in b5_methods:
            b5_base_hidden[(index, method)] = Interval.point(fixed_hidden)
    nonlinear_budget: dict[tuple[int, str, str], dict[str, float]] = {
        (index, scope, method): {
            "cross_radius_sum": 0.0,
            "curvature_radius_sum": 0.0,
            "remainder_radius_sum": 0.0,
        }
        for index in range(len(traces))
        for scope, method, _ in scenario_keys
    }
    occurrences: dict[int, list[tuple[int, int]]] = {}
    for index, token in enumerate(traces):
        for slot, expert_raw in enumerate(token.selected_experts):
            occurrences.setdefault(int(expert_raw), []).append((index, slot))

    token_src = str((trace_source / "src").resolve())
    if token_src not in sys.path:
        sys.path.insert(0, token_src)
    from token_certification.model_io import ModelFinalHead  # type: ignore

    metadata_rows: list[dict[str, object]] = []
    with ModelFinalHead.open(repo / "Qwen3.6-35B-A3B-Q8_0.gguf") as model:
        for expert_number, expert in enumerate(sorted(occurrences), start=1):
            bg, rg = model.experts.base_and_residual(39, expert, "gate", "high2_centered")
            bu, ru = model.experts.base_and_residual(39, expert, "up", "high2_centered")
            bd, rd = model.experts.base_and_residual(39, expert, "down", "high2_centered")
            fg, fu, fd = bg + rg, bu + ru, bd + rd
            hashes = {
                projection: model.experts.expert_sha256(39, expert, projection)
                for projection in ("gate", "up", "down")
            }
            gate_norm = compact.decode_float16_upper(
                compact.encode_float16_upper(builder.l2_upper_nonnegative(np.abs(rg), axis=1))
            )
            up_norm = compact.decode_float16_upper(
                compact.encode_float16_upper(builder.l2_upper_nonnegative(np.abs(ru), axis=1))
            )
            down_norm = compact.decode_float16_upper(
                compact.encode_float16_upper(builder.l2_upper_nonnegative(np.abs(rd), axis=1))
            )
            metadata_rows.extend(
                {
                    "run_id": RUN_ID,
                    "source_commit": SOURCE_COMMIT,
                    "model_sha": MODEL_SHA,
                    "trace_sha": "static_authenticated_database",
                    "split": "validation_emulated_static_database",
                    "sequence": "static_database",
                    "token_position": "not_applicable",
                    "candidate": "runtime",
                    "competitor": "all_vocabulary",
                    "evidence_grade": GRADE_B2,
                    "suffix_depth": 1,
                    "uncertainty_scope": "B5",
                    "layer": 39,
                    "projection": projection,
                    "expert": expert,
                    "basis": "not_applicable",
                    "rank": 0,
                    "landmark_count": 0,
                    "storage_budget": "row_norm_metadata",
                    "precision_stage": "FLOAT16_UPWARD",
                    "complete_vocabulary_status": "projection_metadata_all_output_rows",
                    "containment_status": "contained",
                    "test_opened_status": False,
                    "values": int(values.size),
                    "logical_bytes": int(values.size * 2),
                    "source_tensor_sha256": hashes[projection],
                    "decoded_min": float(np.min(values)),
                    "decoded_max": float(np.max(values)),
                }
                for projection, values in (("gate", gate_norm), ("up", up_norm), ("down", down_norm))
            )
            for token_index, slot in occurrences[expert]:
                token = traces[token_index]
                h = x_gu[(token.sequence_id, int(token.token_position))]
                gate_uncertain, _, _gate_bytes = residual_l2_interval(
                    bg, rg, h, builder=builder, compact=compact
                )
                up_uncertain, _, _up_bytes = residual_l2_interval(
                    bu, ru, h, builder=builder, compact=compact
                )
                gate_exact = point_matvec(fg, h, builder)
                up_exact = point_matvec(fu, h, builder)
                for scope, method, _grade in scenario_keys:
                    gate = gate_uncertain if scope in {"B1", "B3", "B5"} else gate_exact
                    up_value = up_uncertain if scope in {"B2", "B3", "B5"} else up_exact
                    if method == "coordinate_interval":
                        x_interval, budget = swiglu_coordinate(gate, up_value)
                    else:
                        x_interval, budget = swiglu_taylor(gate, up_value)
                    if scope == "B5":
                        x_key = (token_index, method, slot)
                        prior_x = b5_x_intervals.get(x_key)
                        if prior_x is not None and (
                            not np.array_equal(prior_x.interval.lower, x_interval.lower)
                            or not np.array_equal(prior_x.interval.upper, x_interval.upper)
                        ):
                            raise FinalMoEError("B5 SwiGLU interval changed across reuse")
                        b5_x_intervals[x_key] = survivor_d.bind_derived_activation_interval(
                            x_interval,
                            sequence=token.sequence_id,
                            token_position=int(token.token_position),
                            slot=slot,
                            nonlinear_method=method,
                        )
                        base_y_interval = interval_matvec(bd, x_interval, builder)
                        b5_base_hidden[(token_index, method)] = interval_add(
                            b5_base_hidden[(token_index, method)],
                            interval_scale(
                                base_y_interval, float(token.routing_weights[slot])
                            ),
                        )
                        y_interval, _, _down_bytes = down_residual_interval(
                            bd, rd, x_interval, builder=builder, compact=compact
                        )
                    else:
                        y_interval = interval_matvec(fd, x_interval, builder)
                    weighted = interval_scale(y_interval, float(token.routing_weights[slot]))
                    hidden[(token_index, scope, method)] = interval_add(
                        hidden[(token_index, scope, method)], weighted
                    )
                    for key, value in budget.items():
                        if math.isfinite(value):
                            nonlinear_budget[(token_index, scope, method)][key] += value
            write_json(
                run_dir / "checkpoints" / "expert_progress.json",
                {
                    "status": "in_progress",
                    "expert": expert,
                    "expert_number": expert_number,
                    "expert_total": len(occurrences),
                    "test_opened": False,
                },
            )
            del bg, rg, bu, ru, bd, rd, fg, fu, fd

    scenario_list = [
        (token_index, scope, method, grade)
        for token_index in range(len(traces))
        for scope, method, grade in scenario_keys
    ]
    centres = np.stack(
        [SignedEnclosure.from_interval(hidden[(i, s, m)]).center for i, s, m, _ in scenario_list],
        axis=1,
    )
    radii = np.stack(
        [SignedEnclosure.from_interval(hidden[(i, s, m)]).radius for i, s, m, _ in scenario_list],
        axis=1,
    )
    # Each declared uncertainty scope has its own runtime-computable nominal
    # centre (for example, B1 keeps exact up/down while B5 uses all three base
    # projections).  Select its candidate from that centre without consulting
    # any exact target or post-hoc score.  This first pass is the ordinary
    # centre-logit pass; the later interval scan covers every competitor.
    candidates = np.zeros(len(scenario_list), dtype=np.int64)
    best_scores = np.full(len(scenario_list), -np.inf, dtype=np.float64)
    for start in range(0, V, chunk_rows):
        stop = min(V, start + chunk_rows)
        score = np.asarray(g[start:stop], dtype=np.float64) @ centres
        local = np.argmax(score, axis=0)
        local_scores = score[local, np.arange(score.shape[1])]
        for column in range(score.shape[1]):
            token_id = start + int(local[column])
            if local_scores[column] > best_scores[column] or (
                local_scores[column] == best_scores[column]
                and token_id < candidates[column]
            ):
                best_scores[column] = local_scores[column]
                candidates[column] = token_id
    for column, (token_index, scope, method, _grade) in enumerate(scenario_list):
        validate_deployment_payload(
            {
                "moe_input": "authenticated_selective_x_gu_range",
                "selected_expert_ids": traces[token_index].selected_experts,
                "routing_weights": traces[token_index].routing_weights,
                "candidate_id": int(candidates[column]),
                "candidate_source": f"{scope}:{method}:signed_center_argmax",
                "proof_metadata_hash": G_SHA,
            }
        )

    candidate_centres = np.empty(len(scenario_list), dtype=np.float64)
    candidate_radii = np.empty(len(scenario_list), dtype=np.float64)
    for column, candidate in enumerate(candidates):
        center, radius = score_row_interval(
            g[int(candidate)],
            centres[:, column],
            radii[:, column],
            builder=builder,
        )
        candidate_centres[column] = center
        candidate_radii[column] = radius

    candidate_rows = np.stack(
        [np.asarray(g[int(candidate)], dtype=np.float64) for candidate in candidates],
        axis=0,
    )
    survivor_counts = {
        mode: np.zeros(len(scenario_list), dtype=np.int64)
        for mode in MARGIN_BOUND_MODES
    }
    survivor_hashes = {
        mode: [hashlib.sha256() for _ in scenario_list]
        for mode in MARGIN_BOUND_MODES
    }
    min_lower = {
        mode: np.full(len(scenario_list), np.inf, dtype=np.float64)
        for mode in MARGIN_BOUND_MODES
    }
    for start in range(0, V, chunk_rows):
        stop = min(V, start + chunk_rows)
        rows = np.asarray(g[start:stop], dtype=np.float64)
        endpoints = complete_margin_chunk_intervals(
            candidate_rows=candidate_rows,
            competitor_rows=rows,
            hidden_centres=centres,
            hidden_radii=radii,
            candidates=candidates,
            candidate_score_centres=candidate_centres,
            candidate_score_radii=candidate_radii,
            builder=builder,
            directional_row_batch=directional_row_batch,
        )
        token_ids = np.arange(start, stop, dtype=np.int64)
        for mode, (lower, _upper) in endpoints.items():
            for column, candidate in enumerate(candidates):
                survive = lower[:, column] <= 0.0
                if start <= candidate < stop:
                    survive[int(candidate) - start] = False
                survivor_ids = token_ids[survive]
                survivor_counts[mode][column] += survivor_ids.size
                survivor_hashes[mode][column].update(
                    np.ascontiguousarray(survivor_ids.astype("<i8")).tobytes()
                )
                competitor_lower = lower[:, column].copy()
                if start <= candidate < stop:
                    competitor_lower[int(candidate) - start] = np.inf
                min_lower[mode][column] = min(
                    min_lower[mode][column], float(np.min(competitor_lower))
                )

    # Choose the B5 refinement path before target/audit fields are attached.
    # The selector receives survivor counts only; candidate correctness cannot
    # influence which proof work is performed.
    runtime_b5_selection = survivor_d.select_runtime_b5_scenario(
        scenario_list, survivor_counts
    )
    selected_method = str(runtime_b5_selection["nonlinear_method"])
    selected_mode = str(runtime_b5_selection["margin_bound_mode"])
    selected_columns = tuple(map(int, runtime_b5_selection["scenario_columns"]))
    if len(selected_columns) != len(traces):
        raise FinalMoEError("selected B5 scenario does not cover every validation token")
    selected_by_token: dict[int, int] = {}
    for column in selected_columns:
        token_index, scope, method, _grade = scenario_list[column]
        if scope != "B5" or method != selected_method or token_index in selected_by_token:
            raise FinalMoEError("selected B5 scenario identity differs")
        selected_by_token[token_index] = column
    if set(selected_by_token) != set(range(len(traces))):
        raise FinalMoEError("selected B5 token coverage differs")

    selected_survivors: dict[int, np.ndarray] = {}
    selected_coarse_lower: dict[int, np.ndarray] = {}
    selected_coarse_upper: dict[int, np.ndarray] = {}
    selected_hashes = {token_index: hashlib.sha256() for token_index in range(len(traces))}
    selected_id_chunks: dict[int, list[np.ndarray]] = {
        token_index: [] for token_index in range(len(traces))
    }
    selected_lower_chunks: dict[int, list[np.ndarray]] = {
        token_index: [] for token_index in range(len(traces))
    }
    selected_upper_chunks: dict[int, list[np.ndarray]] = {
        token_index: [] for token_index in range(len(traces))
    }
    selected_column_array = np.asarray(selected_columns, dtype=np.int64)
    for start in range(0, V, chunk_rows):
        stop = min(V, start + chunk_rows)
        rows = np.asarray(g[start:stop], dtype=np.float64)
        endpoints = complete_margin_chunk_intervals(
            candidate_rows=candidate_rows[selected_column_array],
            competitor_rows=rows,
            hidden_centres=centres[:, selected_column_array],
            hidden_radii=radii[:, selected_column_array],
            candidates=candidates[selected_column_array],
            candidate_score_centres=candidate_centres[selected_column_array],
            candidate_score_radii=candidate_radii[selected_column_array],
            builder=builder,
            directional_row_batch=directional_row_batch,
        )
        lower, upper = endpoints[selected_mode]
        token_ids = np.arange(start, stop, dtype=np.int64)
        for local_column, global_column in enumerate(selected_columns):
            token_index = scenario_list[global_column][0]
            candidate = int(candidates[global_column])
            keep = lower[:, local_column] <= 0.0
            if start <= candidate < stop:
                keep[candidate - start] = False
            ids = np.ascontiguousarray(token_ids[keep].astype("<i8"))
            selected_hashes[token_index].update(ids.tobytes())
            selected_id_chunks[token_index].append(ids)
            selected_lower_chunks[token_index].append(
                np.ascontiguousarray(lower[keep, local_column], dtype=np.float64)
            )
            selected_upper_chunks[token_index].append(
                np.ascontiguousarray(upper[keep, local_column], dtype=np.float64)
            )
    survivor_database = work / "databases" / "final_moe_survivor_direct_d"
    survivor_manifest_rows: list[dict[str, object]] = []
    for token_index, token in enumerate(traces):
        column = selected_by_token[token_index]
        ids = np.concatenate(selected_id_chunks[token_index])
        lower = np.concatenate(selected_lower_chunks[token_index])
        upper = np.concatenate(selected_upper_chunks[token_index])
        if ids.size != int(survivor_counts[selected_mode][column]):
            raise FinalMoEError("selected B5 survivor rerun count differs")
        if selected_hashes[token_index].hexdigest() != survivor_hashes[selected_mode][column].hexdigest():
            raise FinalMoEError("selected B5 survivor rerun checksum differs")
        if lower.shape != ids.shape or upper.shape != ids.shape or np.any(lower > upper):
            raise FinalMoEError("selected B5 coarse endpoint geometry differs")
        selected_survivors[token_index] = ids
        selected_coarse_lower[token_index] = lower
        selected_coarse_upper[token_index] = upper
        manifest = survivor_d.persist_survivor_set(
            survivor_database / "survivors",
            sequence=token.sequence_id,
            token_position=int(token.token_position),
            candidate=int(candidates[column]),
            survivor_ids=ids,
            complete_scan_checksum=selected_hashes[token_index].hexdigest(),
            method=selected_method,
            margin_mode=selected_mode,
            source_commit=SOURCE_COMMIT,
            model_sha=MODEL_SHA,
            trace_sha=token.trace_manifest_sha256,
        )
        survivor_manifest_rows.append(
            {
                **_common(
                    token=token,
                    candidate=int(candidates[column]),
                    scope="B5",
                    method=selected_method,
                    grade=GRADE_B2,
                ),
                "margin_bound_mode": selected_mode,
                "survivor_count": int(ids.size),
                "survivor_ids_sha256": manifest["survivor_ids_sha256"],
                "payload_sha256": manifest["payload_sha256"],
                "manifest_sha256": manifest["manifest_sha256"],
                "complete_scan_checksum": manifest["complete_scan_checksum"],
                "status": "persisted_authenticated",
            }
        )

    # Survivor-only direct-D construction is deliberately stage-gated by
    # runtime survivor counts and projected page traffic.  No target/audit
    # field has been opened at this point.
    refinement_policy = survivor_d.RefinementPolicy()
    down_expert_hashes = {
        int(row["expert"]): str(row["source_tensor_sha256"])
        for row in metadata_rows
        if row["projection"] == "down"
    }
    refinement_outputs: dict[int, survivor_d.RefinementOutput] = {}
    refinement_base_intervals: dict[int, Interval] = {}
    refinement_route_rows: list[dict[str, object]] = []
    refinement_stage_rows: list[dict[str, object]] = []
    refinement_endpoint_rows: list[dict[str, object]] = []
    with ModelFinalHead.open(repo / "Qwen3.6-35B-A3B-Q8_0.gguf") as model:
        for token_index, token in enumerate(traces):
            column = selected_by_token[token_index]
            candidate = int(candidates[column])
            ids = selected_survivors[token_index]
            base_hidden = SignedEnclosure.from_interval(
                b5_base_hidden[(token_index, selected_method)]
            )
            if ids.size:
                base_center, base_radius = direct_margin_chunk_interval(
                    candidate_rows=np.asarray(g[candidate], dtype=np.float64)[None, :],
                    competitor_rows=np.asarray(g[ids], dtype=np.float64),
                    hidden_centres=np.asarray(base_hidden.center, dtype=np.float64)[:, None],
                    hidden_radii=np.asarray(base_hidden.radius, dtype=np.float64)[:, None],
                    candidates=np.asarray([candidate], dtype=np.int64),
                    builder=builder,
                    row_batch=directional_row_batch,
                )
                base_interval = Interval.from_center_radius(
                    base_center[:, 0], base_radius[:, 0]
                )
            else:
                empty = np.empty(0, dtype=np.float64)
                base_interval = Interval(empty, empty)
            refinement_base_intervals[token_index] = base_interval
            decision = survivor_d.initial_refinement_decision(ids.size, refinement_policy)
            route_databases: list[survivor_d.RouteStageDatabase] = []
            if ids.size and bool(decision["execute"]):
                competitor_rows = np.asarray(g[ids], dtype=np.float64)
                route_root = survivor_database / "routes"
                for slot, expert_raw in enumerate(token.selected_experts):
                    expert = int(expert_raw)
                    source_hash = down_expert_hashes.get(expert)
                    if source_hash is None:
                        raise FinalMoEError("selected down expert hash is missing")
                    stem = (
                        f"{token.sequence_id}_position_{int(token.token_position):02d}_"
                        f"candidate_{candidate:06d}_slot_{slot:02d}_expert_{expert:03d}"
                    )
                    manifest_path = route_root / f"{stem}.manifest.json"
                    if manifest_path.is_file():
                        route_database, route_manifest = survivor_d.load_route_stage_database(
                            route_root,
                            manifest_path.name,
                            expected_candidate=candidate,
                            expected_expert=expert,
                            expected_slot=slot,
                            expected_survivor_ids=ids,
                            expected_model_sha=MODEL_SHA,
                            expected_trace_sha=token.trace_manifest_sha256,
                            expected_folded_g_sha=G_SHA,
                            expected_source_tensor_sha256=source_hash,
                        )
                        reuse_status = "reused_authenticated"
                    else:
                        _base_down, residual_down = model.experts.base_and_residual(
                            39, expert, "down", "high2_centered"
                        )
                        residual_down = np.asarray(residual_down, dtype=np.float64)
                        seed = builder.candidate_seed(
                            np.asarray(g[candidate], dtype=np.float64),
                            residual_down,
                            candidate=candidate,
                            expert=expert,
                        )
                        pair = builder.build_direct_pair_chunk(
                            competitor_rows, residual_down, seed, start=0
                        )
                        route_database = survivor_d.build_route_stage_database(
                            survivor_ids=ids,
                            pair_center=pair.centre,
                            pair_radius=pair.radius,
                            candidate=candidate,
                            expert=expert,
                            slot=slot,
                            source_tensor_sha256=source_hash,
                            pair_record_checksum=pair.record_checksum,
                            progressive_module=gsc,
                        )
                        route_manifest = survivor_d.persist_route_stage_database(
                            route_root,
                            route_database,
                            sequence=token.sequence_id,
                            token_position=int(token.token_position),
                            candidate=candidate,
                            model_sha=MODEL_SHA,
                            trace_sha=token.trace_manifest_sha256,
                            folded_g_sha=G_SHA,
                        )
                        reuse_status = "built_survivor_only"
                        del _base_down, residual_down, seed, pair
                    route_databases.append(route_database)
                    refinement_route_rows.append(
                        {
                            **_common(
                                token=token,
                                candidate=candidate,
                                scope="B5",
                                method=selected_method,
                                grade=GRADE_B2,
                            ),
                            "margin_bound_mode": selected_mode,
                            "slot": slot,
                            "expert": expert,
                            "survivor_count": int(ids.size),
                            "status": reuse_status,
                            "progressive_record_checksum": route_database.record_checksum,
                            "source_tensor_sha256": source_hash,
                            "database_payload_bytes": route_manifest["payload_bytes"],
                            "database_payload_sha256": route_manifest["payload_sha256"],
                            "manifest_sha256": route_manifest["manifest_sha256"],
                            "activation_contract": "gate_up_derived_interval_not_exact_x",
                        }
                    )
            activations = tuple(
                b5_x_intervals[(token_index, selected_method, slot)] for slot in range(8)
            )
            output = survivor_d.execute_refinement(
                survivor_ids=ids,
                coarse_lower=selected_coarse_lower[token_index],
                coarse_upper=selected_coarse_upper[token_index],
                base_interval=base_interval,
                route_databases=route_databases,
                activation_intervals=activations,
                routing_weights=token.routing_weights,
                policy=refinement_policy,
            )
            refinement_outputs[token_index] = output
            for row in output.stage_rows:
                refinement_stage_rows.append(
                    {
                        **_common(
                            token=token,
                            candidate=candidate,
                            scope="B5",
                            method=selected_method,
                            grade=GRADE_B2,
                        ),
                        "margin_bound_mode": selected_mode,
                        **row,
                    }
                )
            for row in output.endpoint_rows:
                refinement_endpoint_rows.append(
                    {
                        **_common(
                            token=token,
                            candidate=candidate,
                            scope="B5",
                            method=selected_method,
                            grade=GRADE_B2,
                        ),
                        "margin_bound_mode": selected_mode,
                        **row,
                    }
                )

    decision_record = [
        {
            "sequence": traces[i].sequence_id,
            "token_position": int(traces[i].token_position),
            "scope": scope,
            "method": method,
            "margin_bound_mode": mode,
            "candidate": int(candidates[column]),
            "survivors": int(survivor_counts[mode][column]),
            "survivor_sha256": survivor_hashes[mode][column].hexdigest(),
        }
        for mode in MARGIN_BOUND_MODES
        for column, (i, scope, method, _grade) in enumerate(scenario_list)
    ]
    decision_record.extend(
        {
            "sequence": traces[token_index].sequence_id,
            "token_position": int(traces[token_index].token_position),
            "scope": "B5",
            "method": selected_method,
            "margin_bound_mode": selected_mode,
            "candidate": int(candidates[selected_by_token[token_index]]),
            "coarse_survivors": len(output.initial_survivors),
            "final_survivors": len(output.final_survivors),
            "final_survivors_sha256": hashlib.sha256(
                np.ascontiguousarray(
                    np.asarray(output.final_survivors, dtype="<i8")
                ).tobytes()
            ).hexdigest(),
            "refinement_status": output.status,
            "first_clear_stage": output.first_clear_stage,
            "stop_reason": output.stop_reason,
            "stage_record_checksums": [
                row.get("stage_records_checksum", "NOT_EXECUTED_PROJECTED")
                for row in output.stage_rows
            ],
        }
        for token_index, output in sorted(refinement_outputs.items())
    )
    proof_digest = genuine.seal_proof_decisions(decision_record)
    audit_by_key = {(audit.sequence, int(audit.position)): audit for audit in genuine.audit}
    if genuine.evidence_boundary_event["proof_decision_digest"] != proof_digest:
        raise FinalMoEError("post-decision audit digest differs")

    # Recompute post-decision endpoints with the same chunked rowwise and
    # candidate-grouped direct-q kernels.  The G chunk is opened once and
    # reused across candidate groups; exact audit arrays are still attached
    # only after `seal_proof_decisions` above.
    audits_by_column = [
        audit_by_key[
            (traces[token_index].sequence_id, int(traces[token_index].token_position))
        ]
        for token_index, _scope, _method, _grade in scenario_list
    ]
    correct = np.asarray(
        [
            int(candidates[column]) == int(audit.exact_target)
            for column, audit in enumerate(audits_by_column)
        ],
        dtype=np.bool_,
    )
    exact_candidate_centres = np.asarray(
        [
            np.asarray(audit.exact_scores, dtype=np.float64)[int(candidates[column])]
            for column, audit in enumerate(audits_by_column)
        ],
        dtype=np.float64,
    )
    exact_candidate_radii = np.asarray(
        [
            np.asarray(audit.exact_score_error, dtype=np.float64)[int(candidates[column])]
            for column, audit in enumerate(audits_by_column)
        ],
        dtype=np.float64,
    )
    failures_by_mode = {
        mode: np.zeros(len(scenario_list), dtype=np.int64)
        for mode in MARGIN_BOUND_MODES
    }
    maximum_undercoverage = {
        mode: np.zeros(len(scenario_list), dtype=np.float64)
        for mode in MARGIN_BOUND_MODES
    }
    for start in range(0, V, chunk_rows):
        stop = min(V, start + chunk_rows)
        rows = np.asarray(g[start:stop], dtype=np.float64)
        endpoints = complete_margin_chunk_intervals(
            candidate_rows=candidate_rows,
            competitor_rows=rows,
            hidden_centres=centres,
            hidden_radii=radii,
            candidates=candidates,
            candidate_score_centres=candidate_centres,
            candidate_score_radii=candidate_radii,
            builder=builder,
            directional_row_batch=directional_row_batch,
        )
        exact_scores = np.stack(
            [
                np.asarray(audit.exact_scores, dtype=np.float64)[start:stop]
                for audit in audits_by_column
            ],
            axis=1,
        )
        exact_errors = np.stack(
            [
                np.asarray(audit.exact_score_error, dtype=np.float64)[start:stop]
                for audit in audits_by_column
            ],
            axis=1,
        )
        exact_center = exact_candidate_centres[None, :] - exact_scores
        exact_radius = builder.up(exact_candidate_radii[None, :] + exact_errors)
        exact_lower = builder.down(exact_center - exact_radius)
        exact_upper = builder.up(exact_center + exact_radius)
        for mode, (lower, upper) in endpoints.items():
            bad = (lower > exact_lower) | (upper < exact_upper)
            for column, candidate in enumerate(candidates):
                if start <= candidate < stop:
                    bad[int(candidate) - start, column] = False
            failures_by_mode[mode] += np.count_nonzero(bad, axis=0).astype(
                np.int64
            )
            undercoverage = np.maximum(lower - exact_lower, exact_upper - upper)
            undercoverage[~bad] = 0.0
            maximum_undercoverage[mode] = np.maximum(
                maximum_undercoverage[mode], np.max(undercoverage, axis=0)
            )

    refinement_soundness_rows: list[dict[str, object]] = []
    refinement_token_rows: list[dict[str, object]] = []
    refinement_containment_failures = 0
    refinement_false_certificates = 0
    selected_coarse_traffic = low_memory_complete_scan_traffic("B5")
    for token_index, token in enumerate(traces):
        column = selected_by_token[token_index]
        candidate = int(candidates[column])
        audit = audits_by_column[column]
        output = refinement_outputs[token_index]
        candidate_center = float(np.asarray(audit.exact_scores, dtype=np.float64)[candidate])
        candidate_error = float(
            np.asarray(audit.exact_score_error, dtype=np.float64)[candidate]
        )
        exact_lower_by_competitor: dict[int, float] = {}
        exact_upper_by_competitor: dict[int, float] = {}
        for competitor in output.initial_survivors:
            competitor_center = float(
                np.asarray(audit.exact_scores, dtype=np.float64)[competitor]
            )
            competitor_error = float(
                np.asarray(audit.exact_score_error, dtype=np.float64)[competitor]
            )
            exact_center = candidate_center - competitor_center
            exact_radius = float(
                builder.up(np.float64(candidate_error) + np.float64(competitor_error))
            )
            exact_lower_by_competitor[competitor] = float(
                builder.down(np.float64(exact_center) - np.float64(exact_radius))
            )
            exact_upper_by_competitor[competitor] = float(
                builder.up(np.float64(exact_center) + np.float64(exact_radius))
            )
        endpoint_rows = [
            row
            for row in refinement_endpoint_rows
            if row["sequence"] == token.sequence_id
            and int(row["token_position"]) == int(token.token_position)
        ]
        endpoint_audit = survivor_d.audit_endpoint_rows(
            endpoint_rows, exact_lower_by_competitor, exact_upper_by_competitor
        )
        refinement_containment_failures += int(
            endpoint_audit["endpoint_containment_failures"]
        )
        for row in endpoint_rows:
            competitor = int(row["competitor"])
            row["exact_margin_lower_postdecision"] = exact_lower_by_competitor[competitor]
            row["exact_margin_upper_postdecision"] = exact_upper_by_competitor[competitor]
            row["postdecision_containment"] = (
                float(row["lower"]) <= exact_lower_by_competitor[competitor]
                and float(row["upper"]) >= exact_upper_by_competitor[competitor]
            )
        candidate_correct = candidate == int(audit.exact_target)
        certified = not output.final_survivors
        false_certificate = bool(certified and not candidate_correct)
        refinement_false_certificates += int(false_certificate)
        d_bytes: int | str = output.logical_bytes
        d_pages: int | str = output.pages_4k
        d_macs: int | str = output.macs
        if output.status == "NOT_EXECUTED_PROJECTED":
            d_bytes = d_pages = d_macs = "NOT_EXECUTED_PROJECTED"
        row = {
            **_common(
                token=token,
                candidate=candidate,
                scope="B5",
                method=selected_method,
                grade=GRADE_B2,
            ),
            "margin_bound_mode": selected_mode,
            "coarse_survivors": len(output.initial_survivors),
            "final_survivors": len(output.final_survivors),
            "final_survivor_ids_sha256": hashlib.sha256(
                np.ascontiguousarray(
                    np.asarray(output.final_survivors, dtype="<i8")
                ).tobytes()
            ).hexdigest(),
            "refinement_status": output.status,
            "first_clear_stage": output.first_clear_stage,
            "certified": certified,
            "candidate_correct": candidate_correct,
            "false_certificate": false_certificate,
            "stop_reason": output.stop_reason,
            "coarse_logical_bytes": selected_coarse_traffic["logical_proof_bytes"],
            "coarse_pages_4k": selected_coarse_traffic["pages_4k"],
            "D_logical_bytes": d_bytes,
            "D_pages_4k": d_pages,
            "D_macs": d_macs,
            "measured_total_logical_bytes": (
                selected_coarse_traffic["logical_proof_bytes"] + output.logical_bytes
            ),
            "measured_total_pages_4k": (
                selected_coarse_traffic["pages_4k"] + output.pages_4k
            ),
            "hypothetical_fused_resident_total_logical_bytes": (
                int(selected_coarse_traffic["hypothetical_fused_resident_logical_bytes"])
                + output.logical_bytes
            ),
            "gate_traffic_contract": selected_coarse_traffic["gate_traffic_contract"],
            "activation_contract": "gate_up_derived_interval_not_exact_x",
            "endpoint_containment_failures": int(
                endpoint_audit["endpoint_containment_failures"]
            ),
            "maximum_endpoint_undercoverage": float(
                endpoint_audit["maximum_endpoint_undercoverage"]
            ),
            "containment_status": endpoint_audit["status"],
            "proof_decision_digest": proof_digest,
        }
        refinement_token_rows.append(row)
        refinement_soundness_rows.append(
            {
                **row,
                "competitor": "all_selected_survivors",
                "survivor_endpoint_rows_audited": len(endpoint_rows),
                "complete_vocabulary_tail_source": selected_hashes[token_index].hexdigest(),
            }
        )

    containment_failures = int(
        sum(
            np.sum(failures, dtype=np.int64)
            for failures in failures_by_mode.values()
        )
    ) + refinement_containment_failures
    token_rows: list[dict[str, object]] = []
    soundness_rows: list[dict[str, object]] = []
    for mode in MARGIN_BOUND_MODES:
        for column, (token_index, scope, method, grade) in enumerate(scenario_list):
            token = traces[token_index]
            candidate = int(candidates[column])
            failures = int(failures_by_mode[mode][column])
            traffic = low_memory_complete_scan_traffic(scope)
            exact_projection_names, exact_projection_bytes = exact_projection_q8_dependency(scope)
            budget = nonlinear_budget[(token_index, scope, method)]
            directional_status = (
                "complete_q_equals_Gd_minus_Gj_with_outward_subtraction_and_dot"
                if mode != "hidden_coordinate_rowwise_scores"
                else "comparison_reference_not_used"
            )
            row = {
                **_common(
                    token=token,
                    candidate=candidate,
                    scope=scope,
                    method=method,
                    grade=grade,
                ),
                "survivors": int(survivor_counts[mode][column]),
                "survivor_sha256": survivor_hashes[mode][column].hexdigest(),
                "certified": int(survivor_counts[mode][column]) == 0,
                "candidate_correct": bool(correct[column]),
                "candidate_source": "scenario_signed_center_argmax",
                "false_certificate": bool(
                    survivor_counts[mode][column] == 0 and not correct[column]
                ),
                "minimum_lower_margin": float(min_lower[mode][column]),
                **traffic,
                "folded_g_values_consumed_by_complete_interval_scan": V * D,
                "complete_margin_dot_macs": V * D,
                "complete_margin_radius_macs": V * D,
                "directional_q_subtractions": (
                    V * D
                    if mode != "hidden_coordinate_rowwise_scores"
                    else 0
                ),
                "directional_q_candidate_groups_in_comparison_run": len(
                    set(int(value) for value in candidates)
                ),
                "folded_g_f64_bytes_consumed_by_center_pass": FOLDED_G_F64_BYTES,
                "folded_g_f64_bytes_consumed_by_interval_proof_pass": FOLDED_G_F64_BYTES,
                "folded_g_f64_bytes_consumed_by_posthoc_audit_pass": FOLDED_G_F64_BYTES,
                "folded_g_f64_bytes_consumed_by_experimental_deployment_phase": 2
                * FOLDED_G_F64_BYTES,
                "folded_output_head_q8_0_bytes": FOLDED_G_Q8_0_BYTES,
                "output_head_traffic_contract": (
                    "gate charges one cache-cold binary64 folded-G interval pass; center pass "
                    "is the required shadow output; fused/resident is hypothetical only"
                ),
                "logical_proof_bytes_if_f64_folded_g_requires_separate_read": int(
                    traffic["logical_proof_bytes"]
                ),
                "logical_proof_bytes_hypothetical_fused_resident": int(
                    traffic["hypothetical_fused_resident_logical_bytes"]
                ),
                "fixed_exact_projection_Q8_dependencies": exact_projection_names,
                "fixed_exact_projection_Q8_bytes_not_counted_as_proof": exact_projection_bytes,
                "projection_mode": mode,
                "margin_bound_mode": mode,
                "directional_full_vocabulary_implementation": directional_status,
                "directional_contract_note": (
                    "direct final-head contraction of an already constructed hidden-coordinate "
                    "interval; not directional propagation through gate/up/SwiGLU/down"
                ),
                "affine_generator_directional_status": (
                    "unavailable_row_L2_metadata_does_not_encode_shared_generators"
                ),
                **budget,
                "endpoint_containment_failures": failures,
                "proof_decision_digest": proof_digest,
                "containment_status": "contained" if failures == 0 else "failure",
            }
            token_rows.append(row)
            soundness_rows.append(
                {
                    **row,
                    "competitor": "all_vocabulary",
                    "vocabulary_rows_audited": V,
                    "maximum_endpoint_undercoverage": float(
                        maximum_undercoverage[mode][column]
                    ),
                }
            )
    false_certificates = sum(bool(row["false_certificate"]) for row in token_rows if row["uncertainty_scope"] == "B5")
    false_certificates += refinement_false_certificates
    if containment_failures or false_certificates:
        raise FinalMoEError(
            f"final-MoE soundness failed: containment={containment_failures}, false={false_certificates}"
        )

    scope_rows: list[dict[str, object]] = []
    for scope, method, grade in scenario_keys:
        for mode in MARGIN_BOUND_MODES:
            rows = [
                row
                for row in token_rows
                if row["uncertainty_scope"] == scope
                and row["nonlinear_method"] == method
                and row["projection_mode"] == mode
            ]
            correct_rows = [row for row in rows if row["candidate_correct"]]
            scope_rows.append(
                {
                "run_id": RUN_ID,
                "source_commit": SOURCE_COMMIT,
                "model_sha": MODEL_SHA,
                "trace_sha": "four_authenticated_validation_sequences",
                "split": "validation",
                "sequence": "aggregate_4_sequences",
                "token_position": "aggregate_32_positions",
                "candidate": "runtime_shadow",
                "candidate_source": "scenario_signed_center_argmax",
                "competitor": "all_vocabulary",
                "evidence_grade": grade,
                "suffix_depth": 1,
                "uncertainty_scope": scope,
                "layer": 39,
                "projection": "gate+up+down" if scope == "B5" else scope,
                "expert": "selected_top8",
                "basis": "not_applicable",
                "rank": 0,
                "landmark_count": 0,
                "storage_budget": "final_layer_row_norm_metadata",
                "precision_stage": "coarse_interval",
                "nonlinear_method": method,
                "projection_mode": mode,
                "margin_bound_mode": mode,
                "directional_full_vocabulary_implementation": (
                    "complete_q_equals_Gd_minus_Gj_with_outward_subtraction_and_dot"
                    if mode != "hidden_coordinate_rowwise_scores"
                    else "comparison_reference_not_used"
                ),
                "directional_contract_note": (
                    "direct final-head contraction of an already constructed hidden-coordinate "
                    "interval; not directional propagation through gate/up/SwiGLU/down"
                ),
                "affine_generator_directional_status": (
                    "unavailable_row_L2_metadata_does_not_encode_shared_generators"
                ),
                "complete_vocabulary_status": "complete_0_through_248319_exactly_once",
                "containment_status": "contained",
                "test_opened_status": False,
                "positions": len(rows),
                "correct_candidates": len(correct_rows),
                "candidate_agreement": len(correct_rows) / len(rows),
                "certificates": sum(bool(row["certified"]) and bool(row["candidate_correct"]) for row in rows),
                "conditional_certification": (
                    sum(bool(row["certified"]) and bool(row["candidate_correct"]) for row in rows)
                    / len(correct_rows)
                    if correct_rows
                    else "unavailable_no_correct_candidates"
                ),
                "unconditional_certification": sum(
                    bool(row["certified"]) and bool(row["candidate_correct"]) for row in rows
                )
                / len(rows),
                "survivor_p50": float(np.quantile([row["survivors"] for row in rows], 0.50)),
                "survivor_p95": float(np.quantile([row["survivors"] for row in rows], 0.95)),
                "survivor_max": max(int(row["survivors"]) for row in rows),
                "median_logical_bytes": float(np.quantile([row["logical_proof_bytes"] for row in rows], 0.50)),
                "p95_logical_bytes": float(np.quantile([row["logical_proof_bytes"] for row in rows], 0.95)),
                "median_logical_bytes_if_f64_folded_g_requires_separate_read": float(
                    np.quantile(
                        [
                            row[
                                "logical_proof_bytes_if_f64_folded_g_requires_separate_read"
                            ]
                            for row in rows
                        ],
                        0.50,
                    )
                ),
                "p95_logical_bytes_if_f64_folded_g_requires_separate_read": float(
                    np.quantile(
                        [
                            row[
                                "logical_proof_bytes_if_f64_folded_g_requires_separate_read"
                            ]
                            for row in rows
                        ],
                        0.95,
                    )
                ),
                "output_head_traffic_contract": (
                    "gate uses one cache-cold binary64 folded-G interval pass; fused/resident "
                    "head traffic is a hypothetical projection only"
                ),
                "containment_failures": sum(
                    int(row["endpoint_containment_failures"]) for row in rows
                ),
                "false_certificates": sum(bool(row["false_certificate"]) for row in rows),
                }
            )
    selected_b5_coarse = next(
        row
        for row in scope_rows
        if row.get("uncertainty_scope") == "B5"
        and row.get("nonlinear_method") == selected_method
        and row.get("margin_bound_mode") == selected_mode
    )
    refinement_correct_rows = [row for row in refinement_token_rows if row["candidate_correct"]]
    total_bytes = [int(row["measured_total_logical_bytes"]) for row in refinement_token_rows]
    total_page_bytes = [
        int(row["measured_total_pages_4k"]) * PAGE for row in refinement_token_rows
    ]
    hypothetical_fused_bytes = [
        int(row["hypothetical_fused_resident_total_logical_bytes"])
        for row in refinement_token_rows
    ]
    selected_b5 = {
        **selected_b5_coarse,
        "precision_stage": "coarse_then_survivor_D4_D6_DEXACT",
        "selection_inputs": runtime_b5_selection["selection_inputs"],
        "positions": len(refinement_token_rows),
        "correct_candidates": len(refinement_correct_rows),
        "certificates": sum(
            bool(row["certified"]) and bool(row["candidate_correct"])
            for row in refinement_token_rows
        ),
        "conditional_certification": (
            sum(
                bool(row["certified"]) and bool(row["candidate_correct"])
                for row in refinement_token_rows
            )
            / len(refinement_correct_rows)
            if refinement_correct_rows
            else "unavailable_no_correct_candidates"
        ),
        "unconditional_certification": sum(
            bool(row["certified"]) and bool(row["candidate_correct"])
            for row in refinement_token_rows
        )
        / len(refinement_token_rows),
        "coarse_certificates": sum(
            int(row["coarse_survivors"]) == 0 and bool(row["candidate_correct"])
            for row in refinement_token_rows
        ),
        "first_certified_D4": sum(
            row["first_clear_stage"] == "D4" and bool(row["candidate_correct"])
            for row in refinement_token_rows
        ),
        "first_certified_D6": sum(
            row["first_clear_stage"] == "D6" and bool(row["candidate_correct"])
            for row in refinement_token_rows
        ),
        "first_certified_exact_D": sum(
            row["first_clear_stage"] == "DEXACT" and bool(row["candidate_correct"])
            for row in refinement_token_rows
        ),
        "refinement_not_executed_projected": sum(
            str(row["refinement_status"]).startswith("NOT_EXECUTED_PROJECTED")
            for row in refinement_token_rows
        ),
        "unresolved_after_exact_or_stop": sum(
            int(row["final_survivors"]) > 0 and bool(row["candidate_correct"])
            for row in refinement_token_rows
        ),
        "coarse_survivor_p50": float(
            np.quantile([row["coarse_survivors"] for row in refinement_token_rows], 0.50)
        ),
        "coarse_survivor_p95": float(
            np.quantile([row["coarse_survivors"] for row in refinement_token_rows], 0.95)
        ),
        "coarse_survivor_max": max(int(row["coarse_survivors"]) for row in refinement_token_rows),
        "survivor_p50": float(
            np.quantile([row["final_survivors"] for row in refinement_token_rows], 0.50)
        ),
        "survivor_p95": float(
            np.quantile([row["final_survivors"] for row in refinement_token_rows], 0.95)
        ),
        "survivor_max": max(int(row["final_survivors"]) for row in refinement_token_rows),
        "median_logical_bytes": float(np.quantile(total_bytes, 0.50)),
        "p95_logical_bytes": float(np.quantile(total_bytes, 0.95)),
        "median_page_bytes": float(np.quantile(total_page_bytes, 0.50)),
        "p95_page_bytes": float(np.quantile(total_page_bytes, 0.95)),
        "median_logical_bytes_hypothetical_fused_resident": float(
            np.quantile(hypothetical_fused_bytes, 0.50)
        ),
        "p95_logical_bytes_hypothetical_fused_resident": float(
            np.quantile(hypothetical_fused_bytes, 0.95)
        ),
        "gate_traffic_contract": "low_memory_actual_full_folded_G_interval_pass",
        "hypothetical_fused_resident_can_pass_gate": False,
        "containment_failures": refinement_containment_failures,
        "false_certificates": refinement_false_certificates,
        "activation_contract": "gate_up_derived_interval_not_exact_x",
    }
    six_bit_full_moe = 18_874_560
    gate_checks = {
        "low_memory_full_folded_G_interval_pass_included": (
            selected_b5.get("gate_traffic_contract")
            == "low_memory_actual_full_folded_G_interval_pass"
        ),
        "containment_failures_zero": containment_failures == 0,
        "false_certificates_zero": false_certificates == 0,
        "conditional_certification_at_least_0_90": isinstance(
            selected_b5["conditional_certification"], float
        )
        and float(selected_b5["conditional_certification"]) >= 0.90,
        "median_proof_ratio_at_most_0_60": float(selected_b5["median_logical_bytes"])
        / six_bit_full_moe
        <= 0.60,
        "p95_proof_at_most_full_six_bit": float(selected_b5["p95_logical_bytes"])
        <= six_bit_full_moe,
    }
    gate_passed = all(gate_checks.values())

    selected_b5["result_kind"] = "selected_survivor_direct_D_cascade"
    scope_rows.append(selected_b5)

    # B0/B4 are authenticated from Stage A rather than silently recomputed.
    # Execution order requires Stage A to be complete before this genuine
    # sweep; absence is a blocker, not a numeric zero or a pending row.
    stage_a_summary_path = work / "runs" / "float16_final_down" / "summary.json"
    if not stage_a_summary_path.is_file():
        raise FinalMoEError("complete Stage-A summary is required before Stage B")
    stage_a_reference = json.loads(stage_a_summary_path.read_text(encoding="utf-8"))
    scope_rows.extend(stage_a_scope_rows(stage_a_reference))
    scope_rows.sort(
        key=lambda row: (
            str(row["uncertainty_scope"]), str(row.get("nonlinear_method", ""))
        )
    )
    refinement_placeholder = {
        **_common(
            token=traces[0],
            candidate=int(candidates[selected_by_token[0]]),
            scope="B5",
            method=selected_method,
            grade=GRADE_B2,
        ),
        "margin_bound_mode": selected_mode,
        "status": "NOT_EXECUTED_OR_NOT_REQUIRED",
        "reason": (
            "no row of this artifact family was produced; per-token survivor results "
            "and projected-stop rows remain authoritative"
        ),
    }
    tables = {
        "final_moe_scope_sweep.csv": [
            *scope_rows,
            {
                **selected_b5,
                "result_role": "selected_complete_survivor_D_cascade",
            },
        ],
        "final_moe_interval_comparison.csv": scope_rows,
        "final_moe_token_results.csv": token_rows,
        "final_moe_nonlinear_bounds.csv": nonlinear_summary_rows(
            traces=traces, nonlinear_budget=nonlinear_budget
        ),
        "final_moe_traffic.csv": token_rows,
        "final_moe_static_metadata.csv": metadata_rows,
        "final_moe_soundness_audit.csv": soundness_rows,
        "final_moe_trace_access.csv": xgu_events,
        "final_moe_selected_survivors.csv": survivor_manifest_rows,
        "final_moe_survivor_direct_d_database.csv": refinement_route_rows
        or [{**refinement_placeholder, "artifact_family": "route_database"}],
        "final_moe_survivor_direct_d_stages.csv": refinement_stage_rows
        or [{**refinement_placeholder, "artifact_family": "stage_progression"}],
        "final_moe_survivor_direct_d_endpoints.csv": refinement_endpoint_rows
        or [{**refinement_placeholder, "artifact_family": "margin_endpoints"}],
        "final_moe_survivor_direct_d_results.csv": refinement_token_rows,
        "final_moe_survivor_direct_d_soundness.csv": refinement_soundness_rows,
    }
    table_hashes = {name: write_csv(run_dir / "tables" / name, rows) for name, rows in tables.items()}
    summary = {
        "schema": "rankbounds-multilayer-final-moe-scope-sweep-v1",
        "status": "complete",
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "folded_g_sha": G_SHA,
        "positions": 32,
        "sequences": 4,
        "scopes": scope_rows,
        "margin_bound_modes": list(MARGIN_BOUND_MODES),
        "directional_candidate_groups": len(set(int(value) for value in candidates)),
        "affine_generator_directional": {
            "status": "unavailable_not_executed",
            "reason": (
                "row-L2 residual metadata has no shared signed generator identity; "
                "the first-order-plus-remainder scenario is a coordinate-box method, "
                "not genuine affine-generator propagation"
            ),
        },
        "selected_B5": selected_b5,
        "selected_B5_coarse": selected_b5_coarse,
        "runtime_B5_selection": runtime_b5_selection,
        "survivor_direct_D": {
            "status": "complete_with_per_token_projected_stops",
            "activation_contract": "gate_up_derived_interval_not_exact_x",
            "candidate_major_scope": "selected_complete_scan_survivors_only",
            "selected_survivor_manifests": len(survivor_manifest_rows),
            "route_databases_built_or_reused": len(refinement_route_rows),
            "endpoint_rows": len(refinement_endpoint_rows),
            "refinement_containment_failures": refinement_containment_failures,
            "refinement_false_certificates": refinement_false_certificates,
            "stop_policy": {
                "max_survivors": refinement_policy.max_survivors,
                "page_budget_bytes": refinement_policy.page_budget_bytes,
                "comparison_Q8_bytes": refinement_policy.comparison_q8_bytes,
                "page_layout": "expert_specific_separate_endpoint_arrays",
                "stop_inputs": "survivor_count_and_projected_bytes_only",
            },
            "limitations": [
                "D refinement preserves gate/up-derived x uncertainty and therefore exact Rd coefficients need not certify",
                "D4/D6/DEXACT consume the persisted binary64 endpoint pairs; compact code-only records are not implemented or charged",
                "runtime endpoint pages conservatively charge two separately stored arrays with arbitrary page offsets",
                "base-down Wd0 and folded-G access are fixed-model dependencies and are disclosed separately from direct-D proof metadata",
                "tokens stopped by the traffic rule remain uncertified and later stages are reported NOT_EXECUTED_PROJECTED",
            ],
            "implemented_endpoint_payload_bytes_per_expert_stage": survivor_d.stage_payload_per_route(
                "D4"
            ),
            "implemented_endpoint_pages_per_expert_stage": survivor_d.stage_pages_per_route(
                "D4"
            ),
            "compact_D4_D6_runtime_record_status": "not_implemented_not_charged",
        },
        "stage_B_gate_checks": gate_checks,
        "stage_B_gate_passed": gate_passed,
        "containment_failures": containment_failures,
        "false_certificates": false_certificates,
        "stage_A_B0_B4_reference": stage_a_reference,
        "proof_decision_digest": proof_digest,
        "evidence_boundary_event": genuine.evidence_boundary_event,
        "table_hashes": table_hashes,
        "elapsed_seconds": time.perf_counter() - started,
        "test_opened": False,
    }
    summary_sha = write_json(run_dir / "summary.json", summary)
    write_json(
        run_dir / "provenance.json",
        {
            "source_commit": SOURCE_COMMIT,
            "model_sha": MODEL_SHA,
            "summary_sha256": summary_sha,
            "proof_decision_digest": proof_digest,
            "source_read_only": True,
            "test_opened": False,
        },
    )
    write_json(run_dir / "checkpoints" / "complete.json", {"status": "complete", "summary_sha256": summary_sha})
    (run_dir / "STATUS.md").write_text(
        f"# Final-MoE status\n\nComplete validation scope sweep. Stage-B gate: **{'PASS' if gate_passed else 'FAIL'}**.\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "# Complete final routed-MoE scope sweep\n\n"
        f"The best rigorous B5 interval certified {selected_b5['certificates']}/"
        f"{selected_b5['correct_candidates']} correct runtime candidates. "
        f"Its margin mode was `{selected_b5['margin_bound_mode']}` with "
        f"`{selected_b5['nonlinear_method']}` SwiGLU propagation. "
        f"The survivor-only uncertain-input D cascade certified {selected_b5['certificates']}/"
        f"{selected_b5['correct_candidates']} correct runtime candidates; "
        f"{selected_b5['refinement_not_executed_projected']} positions were explicitly "
        "stopped/projected by the predeclared page-traffic rule. "
        f"There were {containment_failures} containment failures and {false_certificates} false certificates. "
        "Affine-generator directional propagation is unavailable because the "
        "deployed row-L2 metadata has no shared signed generator identity. "
        "Direct-D refinement retains the gate/up-derived SwiGLU interval; it "
        "does not substitute the exact captured down input. D4, D6, and exact "
        "stages are charged as the binary64 lower/upper endpoint arrays actually "
        "consumed; no unimplemented compact-code traffic is claimed. The gate "
        "also includes one complete cache-cold binary64 folded-G interval pass. "
        f"Stage-B gate: **{'PASS' if gate_passed else 'FAIL'}**.\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--chunk-rows", type=int, default=4096)
    parser.add_argument("--directional-row-batch", type=int, default=512)
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.work_dir, args.chunk_rows, args.directional_row_batch),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
