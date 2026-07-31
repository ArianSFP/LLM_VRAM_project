"""Genuine deployable validation for the survivor-signed certificate pilot.

This driver intentionally does not call the convenience scan/refinement APIs:
the genuine path enforces the canonical 248,320 IDs itself and uses the
source experiment's outward interval direct-D implementation.  Exact final
states exist only in ``AuditToken`` objects and are never accepted by a
deployment routine.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


SOURCE_COMMIT = "ab7572fab6a0e2864c6234dc9199d0aa60c163e8"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
G_SHA = "b51a0e348b5a87bd1bbc9896f9583c92797193cdf92f7376043ee3299e0efc6e"
V = 248_320
D = 2_048
W = 512
SELECTED = 8
RANKS = (0, 4, 8, 16, 32)
BLOCK = 128
SEED = 20260730
GRADE_B2 = "GRADE_B2_deployable_continuous_full_vocabulary_certificate"
GRADE_B = "GRADE_B_oracle_or_incomplete_geometry"
PAGE_BYTES = 4_096
Q8_0_VALUES_PER_BLOCK = 32
Q8_0_BYTES_PER_BLOCK = 34


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        for payload in iter(lambda: stream.read(8 << 20), b""):
            digest.update(payload)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return sha256_file(path)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    materialized = [dict(row) for row in rows]
    if not materialized:
        raise ValueError(f"refusing to write empty table {path}")
    fields: list[str] = []
    seen: set[str] = set()
    for row in materialized:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fields, lineterminator="\n", extrasaction="raise"
        )
        writer.writeheader()
        writer.writerows(materialized)
    os.replace(temporary, path)
    return sha256_file(path)


def model_survivor_direct_d_payload(p95_coarse_survivors: float) -> dict[str, Any]:
    """Conservatively compare survivor D6 reads with full selected-down Q8_0.

    The deployable normal survivor stage is the complete nested six-bit proof
    row.  Each expert row is charged as a separate 4-KiB read even though its
    logical payload is smaller.  The comparison denominator is only the raw
    GGUF Q8_0 payload for all eight selected ``[2048, 512]`` down matrices, so
    omitting tensor metadata and alignment cannot make the gate easier.
    """

    if not math.isfinite(p95_coarse_survivors) or p95_coarse_survivors < 0.0:
        raise ValueError("p95 coarse survivors must be finite and nonnegative")
    modeled_survivors = int(math.ceil(p95_coarse_survivors))
    block_count = W // 16
    d6_payload = (W * 6 + 7) // 8
    scale_bytes = block_count * 2
    # D4 and D6 each retain one binary64 outward block-radius vector.
    interval_metadata = block_count * 8 * 2
    per_expert_logical = d6_payload + scale_bytes + interval_metadata
    per_expert_runtime = math.ceil(per_expert_logical / PAGE_BYTES) * PAGE_BYTES
    per_survivor_runtime = SELECTED * per_expert_runtime
    modeled_payload = modeled_survivors * per_survivor_runtime
    q8_groups_per_expert = D * W // Q8_0_VALUES_PER_BLOCK
    complete_repair = (
        SELECTED * q8_groups_per_expert * Q8_0_BYTES_PER_BLOCK
    )
    return {
        "model_stage": "complete_nested_D6",
        "coarse_survivor_statistic": "p95_ceil",
        "modeled_p95_survivor_count": modeled_survivors,
        "per_expert_d6_logical_bytes": per_expert_logical,
        "per_expert_d6_runtime_bytes_page_rounded": per_expert_runtime,
        "per_survivor_d6_runtime_bytes": per_survivor_runtime,
        "modeled_p95_survivor_direct_d_bytes": modeled_payload,
        "complete_selected_final_down_q8_0_repair_bytes": complete_repair,
        "survivor_direct_d_payload_below_complete_repair": (
            modeled_payload < complete_repair
        ),
    }


def deployed_cascade_accounting(
    initial_survivors: Sequence[int],
    stage_labels: Sequence[Any],
    stage_survivors: Mapping[Any, Sequence[int]],
    incremental_bytes_by_pair: Mapping[int, Mapping[Any, int]],
) -> tuple[dict[Any, dict[str, Any]], int]:
    """Charge incremental records only while a deployed token is unresolved."""

    active = set(map(int, initial_survivors))
    accounting: dict[Any, dict[str, Any]] = {}
    cumulative = 0
    stopped = False
    for label in stage_labels:
        entering = set(active)
        executed = bool(entering) and not stopped
        if executed:
            missing = [
                competitor
                for competitor in entering
                if label not in incremental_bytes_by_pair.get(competitor, {})
            ]
            if missing:
                raise ValueError(f"missing incremental bytes for stage {label}: {missing[:4]}")
            incremental = sum(
                int(incremental_bytes_by_pair[competitor][label])
                for competitor in entering
            )
            if incremental < 0:
                raise ValueError("cascade incremental bytes cannot be negative")
            reported = set(map(int, stage_survivors[label]))
            if not reported.issubset(entering):
                raise ValueError("cascade survivor set grew across an executed stage")
            active = reported
            cumulative += incremental
            stopped = not active
        else:
            incremental = 0
        accounting[label] = {
            "runtime_stage_executed": executed,
            "runtime_survivors_entering": len(entering) if executed else 0,
            "runtime_survivors_remaining": len(active) if executed else 0,
            "runtime_incremental_logical_bytes": incremental,
            "runtime_cumulative_logical_bytes": cumulative,
        }
    return accounting, cumulative


def gamma(operations: int) -> float:
    unit = np.finfo(np.float64).eps / 2.0
    product = operations * unit
    if product >= 1.0:
        return math.inf
    return product / (1.0 - product)


MIN_SUBNORMAL = np.nextafter(np.float64(0.0), np.float64(np.inf))


def nonnegative_product_upper(left: Any, right: Any) -> np.ndarray:
    a, b = np.broadcast_arrays(
        np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    )
    if np.any(a < 0.0) or np.any(b < 0.0) or np.any(~np.isfinite(a)) or np.any(~np.isfinite(b)):
        raise ValueError("nonnegative_product_upper requires finite nonnegative inputs")
    nominal = np.asarray(a * b, dtype=np.float64)
    result = np.nextafter(nominal, np.inf)
    result = np.where((a == 0.0) | (b == 0.0), 0.0, result)
    return result


def nonnegative_sum_upper(values: Any, *, axis: int | None = None) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    if np.any(source < 0.0) or np.any(~np.isfinite(source)):
        raise ValueError("nonnegative_sum_upper requires finite nonnegative inputs")
    count = source.size if axis is None else source.shape[axis]
    nominal = np.sum(source, axis=axis, dtype=np.float64)
    correction = gamma(max(count - 1, 0))
    denominator = 1.0 - correction
    if denominator <= 0.0:
        return np.full_like(np.asarray(nominal), np.inf, dtype=np.float64)
    result = np.asarray(nominal / denominator, dtype=np.float64)
    result = np.nextafter(result + count * MIN_SUBNORMAL, np.inf)
    if count == 0:
        result = np.zeros_like(result)
    return result


def nonnegative_matmul_upper(left: Any, right: Any) -> np.ndarray:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("nonnegative matmul geometry mismatch")
    if np.any(a < 0.0) or np.any(b < 0.0) or np.any(~np.isfinite(a)) or np.any(~np.isfinite(b)):
        raise ValueError("nonnegative_matmul_upper requires finite nonnegative inputs")
    nominal = np.asarray(a @ b, dtype=np.float64)
    correction = gamma(2 * a.shape[1] + 1)
    denominator = 1.0 - correction
    result = np.asarray(nominal / denominator, dtype=np.float64)
    return np.nextafter(
        result + (2 * a.shape[1] + 1) * MIN_SUBNORMAL, np.inf
    )


def nonnegative_matvec_upper(matrix: Any, vector: Any) -> np.ndarray:
    a = np.asarray(matrix, dtype=np.float64)
    x = np.asarray(vector, dtype=np.float64)
    if a.ndim != 2 or x.ndim != 1 or a.shape[1] != x.size:
        raise ValueError("nonnegative matvec geometry mismatch")
    return nonnegative_matmul_upper(a, x[:, None])[:, 0]


def l2_upper_nonnegative(values: Any, *, axis: int | None = None) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    squares = nonnegative_product_upper(source, source)
    squared_sum = nonnegative_sum_upper(squares, axis=axis)
    result = np.nextafter(np.sqrt(squared_sum), np.inf)
    return np.where(squared_sum == 0.0, 0.0, result)


def signed_reduction_error_upper(magnitude_upper: Any, operations: int) -> np.ndarray:
    magnitude = np.asarray(magnitude_upper, dtype=np.float64)
    relative = nonnegative_product_upper(gamma(operations), magnitude)
    return np.nextafter(relative + operations * MIN_SUBNORMAL, np.inf)


def signed_matvec_centre_error(matrix: Any, vector: Any) -> tuple[np.ndarray, np.ndarray]:
    """Binary64 matvec centre plus an error enclosing the exact-real product."""

    a = np.asarray(matrix, dtype=np.float64)
    x = np.asarray(vector, dtype=np.float64)
    if a.ndim != 2 or x.ndim != 1 or a.shape[1] != x.size:
        raise ValueError("signed matvec geometry mismatch")
    if np.any(~np.isfinite(a)) or np.any(~np.isfinite(x)):
        raise ValueError("signed matvec inputs must be finite")
    centre = np.asarray(a @ x, dtype=np.float64)
    magnitude = nonnegative_matvec_upper(np.abs(a), np.abs(x))
    error = signed_reduction_error_upper(magnitude, 2 * x.size + 1)
    return centre, error


def scale_signed_centre_error(
    centre: Any, error: Any, coefficient: float
) -> tuple[np.ndarray, np.ndarray]:
    value = np.asarray(centre, dtype=np.float64)
    radius = np.asarray(error, dtype=np.float64)
    weight = float(coefficient)
    if value.shape != radius.shape or np.any(radius < 0.0) or not math.isfinite(weight):
        raise ValueError("signed scale interval is invalid")
    scaled = np.asarray(weight * value, dtype=np.float64)
    rounding = np.nextafter(
        nonnegative_product_upper(np.finfo(np.float64).eps, np.abs(scaled))
        + MIN_SUBNORMAL,
        np.inf,
    )
    propagated = nonnegative_product_upper(abs(weight), radius)
    return scaled, np.nextafter(propagated + rounding, np.inf)


def add_signed_centres_errors(
    left_centre: Any,
    left_error: Any,
    right_centre: Any,
    right_error: Any,
) -> tuple[np.ndarray, np.ndarray]:
    left = np.asarray(left_centre, dtype=np.float64)
    right = np.asarray(right_centre, dtype=np.float64)
    left_radius = np.asarray(left_error, dtype=np.float64)
    right_radius = np.asarray(right_error, dtype=np.float64)
    if (
        left.shape != right.shape
        or left_radius.shape != left.shape
        or right_radius.shape != left.shape
        or np.any(left_radius < 0.0)
        or np.any(right_radius < 0.0)
    ):
        raise ValueError("signed addition intervals are inconsistent")
    centre = np.asarray(left + right, dtype=np.float64)
    addition_magnitude = np.nextafter(np.abs(left) + np.abs(right), np.inf)
    rounding = np.nextafter(
        nonnegative_product_upper(np.finfo(np.float64).eps, addition_magnitude)
        + MIN_SUBNORMAL,
        np.inf,
    )
    radius = np.nextafter(left_radius + right_radius, np.inf)
    radius = np.nextafter(radius + rounding, np.inf)
    return centre, radius


def up(value: Any) -> np.ndarray:
    return np.nextafter(np.asarray(value, dtype=np.float64), np.inf)


def down(value: Any) -> np.ndarray:
    return np.nextafter(np.asarray(value, dtype=np.float64), -np.inf)


def quantile(values: Sequence[int], probability: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), probability))


@dataclass(frozen=True)
class DeploymentToken:
    split: str
    sequence: str
    position: int
    trace_sha: str
    candidate: int
    h0: np.ndarray
    selected_experts: np.ndarray
    routing_weights: np.ndarray
    activations: np.ndarray
    base_scores: np.ndarray
    base_error: np.ndarray

    def __post_init__(self) -> None:
        forbidden = ("full_hidden", "correction_hidden", "target", "target_logits")
        if any(hasattr(self, name) for name in forbidden):
            raise ValueError("audit-only field reached DeploymentToken")
        if self.base_scores.shape != (V,) or self.base_error.shape != (V,):
            raise ValueError("deployment score geometry differs from vocabulary")
        if self.selected_experts.shape != (SELECTED,):
            raise ValueError("selected expert geometry differs from contract")
        if self.routing_weights.shape != (SELECTED,) or self.activations.shape != (SELECTED, W):
            raise ValueError("route activation geometry differs from contract")


@dataclass(frozen=True)
class AuditToken:
    sequence: str
    position: int
    target: int
    exact_scores: np.ndarray
    exact_score_error: np.ndarray
    exact_margin_from_shadow: np.ndarray


@dataclass(frozen=True)
class Basis:
    method: str
    hidden_map: np.ndarray
    vocabulary_basis: np.ndarray
    relation_centre: np.ndarray
    relation_l2_by_rank: np.ndarray
    orthogonality_defect: float


@dataclass(frozen=True)
class OperatingPoint:
    method: str
    rank: int
    basis: np.ndarray
    hidden_map: np.ndarray
    relation_centre: np.ndarray
    relation_radius_l2: np.ndarray
    cores: Mapping[int, np.ndarray]
    p_block_operator_upper: Mapping[int, np.ndarray]
    c_operator_upper: Mapping[int, float]
    core_abs: Mapping[int, np.ndarray]


@dataclass(frozen=True)
class PairProof:
    competitor: int
    direct_d: tuple[Any, ...]
    residual_e: tuple[Any, ...]
    family_radii: Mapping[str, float]
    selected_family: str
    selected_radius: float
    exact_residual_centre: float
    exact_residual_radius: float


def prepare_run(run_dir: Path) -> Path:
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    return run_dir / "tables"


def common_row(token: DeploymentToken | None = None, **updates: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "run_id": "genuine_validation",
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "trace_sha": "validation_manifest_set" if token is None else token.trace_sha,
        "split": "validation" if token is None else token.split,
        "sequence": "all_4_sequences" if token is None else token.sequence,
        "token_position": "" if token is None else token.position,
        "candidate": "rank_zero_shadow" if token is None else token.candidate,
        "competitor": "complete_vocabulary",
        "expert": "selected_8",
        "evidence_grade": GRADE_B2,
        "factorisation": "",
        "rank": "",
        "bound_family": "",
        "block_width": "",
        "metric_id": "",
        "column_count": "",
        "d_precision_or_correction_count": "",
        "full_vocabulary_status": "complete",
        "containment_status": "contained",
        "interval_complete_arithmetic": True,
        "authenticated_records": True,
        "arithmetic_contract": "binary64_gamma_upper_plus_subnormal_allowance_v1",
    }
    row.update(updates)
    return row


def operator_upper(matrix: np.ndarray) -> float:
    """A directed conservative spectral-norm upper bound."""

    absolute = up(np.abs(np.asarray(matrix, dtype=np.float64)))
    frobenius = float(l2_upper_nonnegative(absolute.reshape(-1)))
    one = float(up(np.max(nonnegative_sum_upper(absolute, axis=0), initial=0.0)))
    infinity = float(up(np.max(nonnegative_sum_upper(absolute, axis=1), initial=0.0)))
    induced = float(up(np.sqrt(nonnegative_product_upper(one, infinity))))
    return min(frobenius, induced)


def block_operator_uppers(matrix: np.ndarray, block_width: int = BLOCK) -> np.ndarray:
    if matrix.shape[0] != D or D % block_width:
        raise ValueError("invalid hidden-side operator geometry")
    return np.asarray(
        [operator_upper(matrix[start : start + block_width]) for start in range(0, D, block_width)],
        dtype=np.float64,
    )


def verify_g_cache(path: Path) -> dict[str, Any]:
    if path.stat().st_size != V * D * 8:
        raise RuntimeError("folded G cache byte size differs from contract")
    observed = sha256_file(path)
    if observed.lower() != G_SHA:
        raise RuntimeError(f"folded G cache SHA mismatch: {observed}")
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": observed}


def choose_lowest_id_argmax(scores: np.ndarray) -> int:
    maximum = np.max(scores)
    return int(np.flatnonzero(scores == maximum)[0])


def audit_margin_interval(audit: AuditToken, candidate: int, competitor: int) -> tuple[float, float]:
    nominal = float(audit.exact_margin_from_shadow[competitor])
    subtraction = float(
        np.nextafter(
            np.finfo(np.float64).eps
            * (
                abs(float(audit.exact_scores[candidate]))
                + abs(float(audit.exact_scores[competitor]))
            )
            + MIN_SUBNORMAL,
            np.inf,
        )
    )
    radius = float(
        np.nextafter(
            audit.exact_score_error[candidate]
            + audit.exact_score_error[competitor]
            + subtraction,
            np.inf,
        )
    )
    return float(down(nominal - radius)), float(up(nominal + radius))


def _probe_pairs(seed_label: str, count: int) -> tuple[tuple[int, int], ...]:
    seed = int.from_bytes(hashlib.sha256(f"{SEED}:{seed_label}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    linear = rng.choice(256 * W, size=count, replace=False)
    return tuple((int(value // W), int(value % W)) for value in linear)


def load_genuine_inputs(
    *,
    work: Path,
    dual_source: Path,
    trace_source: Path,
    model_path: Path,
    g: np.memmap,
    max_rank: int,
) -> tuple[
    tuple[DeploymentToken, ...],
    tuple[AuditToken, ...],
    dict[int, np.ndarray],
    np.ndarray,
    np.ndarray,
    list[dict[str, Any]],
]:
    """Load train/validation inputs while keeping audit-only states separate."""

    sys.path[:0] = [str(dual_source / "src"), str(trace_source / "src")]
    from folded_head import load_allowed_train_validation
    from token_certification.model_io import ModelFinalHead

    tokens, _ = load_allowed_train_validation(trace_source)
    if len(tokens) != 96 or sum(t.split == "train" for t in tokens) != 64:
        raise RuntimeError("authenticated train/validation corpus differs from contract")
    if any(t.split == "test" or "_test_" in t.sequence_id for t in tokens):
        raise RuntimeError("test data reached genuine validation")

    h0 = np.stack(
        [
            np.asarray(t.residual_pre_moe, dtype=np.float64)
            + np.asarray(t.shared_expert_gated, dtype=np.float64)
            for t in tokens
        ]
    )
    audit_correction = np.zeros_like(h0)
    audit_correction_error = np.zeros_like(h0)
    occurrences: dict[int, list[tuple[int, int]]] = {}
    for token_index, token in enumerate(tokens):
        for slot, expert_raw in enumerate(token.selected_experts):
            occurrences.setdefault(int(expert_raw), []).append((token_index, slot))

    uniform_pairs = _probe_pairs("folded_uniform", max_rank)
    pair_columns: dict[tuple[int, int], np.ndarray] = {}
    pair_lookup: dict[int, list[int]] = {}
    for expert, coordinate in uniform_pairs:
        pair_lookup.setdefault(expert, []).append(coordinate)
    active_residuals: dict[int, np.ndarray] = {}
    expert_audit: list[dict[str, Any]] = []
    checkpoint = work / "runs" / "genuine_validation" / "checkpoints" / "expert_load.json"

    with ModelFinalHead.open(model_path) as model:
        down_tensor = model.experts.routed_tensor(39, "down")
        for expert in sorted(set(occurrences) | set(pair_lookup)):
            started = time.perf_counter()
            base, residual = model.experts.base_and_residual(39, expert, "down", "high2_centered")
            base = np.ascontiguousarray(base, dtype=np.float64)
            residual = np.ascontiguousarray(residual, dtype=np.float64)
            if base.shape != (D, W) or residual.shape != (D, W):
                raise RuntimeError("final-down split geometry differs from contract")
            with model.experts.expert(down_tensor, expert) as view:
                source = np.asarray(view.dequantize(dtype=np.float64), dtype=np.float64)
            if not np.array_equal(base + residual, source):
                raise RuntimeError(f"expert {expert} base/residual reconstruction failed")
            if expert in occurrences:
                active_residuals[expert] = residual.copy()
                for token_index, slot in occurrences[expert]:
                    token = tokens[token_index]
                    x = np.asarray(token.x_down[slot], dtype=np.float64)
                    weight = float(token.routing_weights[slot])
                    h0[token_index] += weight * (base @ x)
                    # This audit-only correction is never stored in DeploymentToken.
                    residual_centre, residual_error = signed_matvec_centre_error(
                        residual, x
                    )
                    weighted_centre, weighted_error = scale_signed_centre_error(
                        residual_centre, residual_error, weight
                    )
                    (
                        audit_correction[token_index],
                        audit_correction_error[token_index],
                    ) = add_signed_centres_errors(
                        audit_correction[token_index],
                        audit_correction_error[token_index],
                        weighted_centre,
                        weighted_error,
                    )
            for coordinate in pair_lookup.get(expert, ()):
                pair_columns[(expert, coordinate)] = residual[:, coordinate].copy()
            expert_audit.append(
                {
                    "expert": expert,
                    "occurrences": len(occurrences.get(expert, ())),
                    "uniform_probe_columns": len(pair_lookup.get(expert, ())),
                    "source_reconstruction_equal": True,
                    "elapsed_seconds": time.perf_counter() - started,
                }
            )
            write_json(
                checkpoint,
                {
                    "status": "in_progress",
                    "last_expert": expert,
                    "active_residuals_loaded": len(active_residuals),
                    "probe_columns_loaded": len(pair_columns),
                    "test_opened": False,
                },
            )

    folded_probe = np.column_stack([pair_columns[pair] for pair in uniform_pairs])
    rng = np.random.default_rng(SEED)
    output_probe = rng.standard_normal((D, max_rank))

    # Score products are computed once.  Exact full scores are placed only in
    # AuditToken and are not accepted by any deployment function below.
    base_scores = np.asarray(g @ h0.T, dtype=np.float64)
    full_hidden_for_audit, full_hidden_error = add_signed_centres_errors(
        h0,
        np.zeros_like(h0),
        audit_correction,
        audit_correction_error,
    )
    exact_scores_for_audit = np.asarray(g @ full_hidden_for_audit.T, dtype=np.float64)
    base_error = np.empty_like(base_scores)
    full_error = np.empty_like(exact_scores_for_audit)
    for start in range(0, V, 1024):
        stop = min(V, start + 1024)
        absolute_g = np.abs(np.asarray(g[start:stop]))
        base_magnitude = nonnegative_matmul_upper(absolute_g, np.abs(h0).T)
        full_magnitude = nonnegative_matmul_upper(absolute_g, np.abs(full_hidden_for_audit).T)
        base_error[start:stop] = signed_reduction_error_upper(base_magnitude, 2 * D + 1)
        full_dot_error = signed_reduction_error_upper(full_magnitude, 2 * D + 1)
        propagated_hidden_error = nonnegative_matmul_upper(
            absolute_g, full_hidden_error.T
        )
        full_error[start:stop] = np.nextafter(
            full_dot_error + propagated_hidden_error, np.inf
        )

    deployment: list[DeploymentToken] = []
    audits: list[AuditToken] = []
    for index, token in enumerate(tokens):
        candidate = choose_lowest_id_argmax(base_scores[:, index])
        if token.split != "validation":
            continue
        target = choose_lowest_id_argmax(exact_scores_for_audit[:, index])
        deployment.append(
            DeploymentToken(
                split="validation",
                sequence=token.sequence_id,
                position=int(token.token_position),
                trace_sha=str(token.trace_manifest_sha256),
                candidate=candidate,
                h0=np.ascontiguousarray(h0[index]),
                selected_experts=np.asarray(token.selected_experts, dtype=np.int64),
                routing_weights=np.asarray(token.routing_weights, dtype=np.float64),
                activations=np.asarray(token.x_down, dtype=np.float64),
                base_scores=np.ascontiguousarray(base_scores[:, index]),
                base_error=np.ascontiguousarray(base_error[:, index]),
            )
        )
        exact_margin = exact_scores_for_audit[candidate, index] - exact_scores_for_audit[:, index]
        audits.append(
            AuditToken(
                sequence=token.sequence_id,
                position=int(token.token_position),
                target=target,
                exact_scores=np.ascontiguousarray(exact_scores_for_audit[:, index]),
                exact_score_error=np.ascontiguousarray(full_error[:, index]),
                exact_margin_from_shadow=np.ascontiguousarray(exact_margin),
            )
        )
    if len(deployment) != 32 or len(audits) != 32:
        raise RuntimeError("validation token count differs from contract")
    write_json(
        checkpoint,
        {
            "status": "complete",
            "active_experts": len(active_residuals),
            "uniform_probe_columns": len(pair_columns),
            "train_positions": 64,
            "validation_positions": 32,
            "test_opened": False,
        },
    )
    # Training basis inputs are returned separately from deployment tokens.
    training_indices = [i for i, token in enumerate(tokens) if token.split == "train"]
    training_corrections = np.ascontiguousarray(audit_correction[training_indices].T)
    return (
        tuple(deployment),
        tuple(audits),
        active_residuals,
        output_probe,
        folded_probe,
        expert_audit,
    )


def build_basis(
    g: np.memmap,
    probe: np.ndarray,
    *,
    method: str,
    work: Path,
) -> Basis:
    """Build H=orth(GZ), retain its hidden map, and enclose H-GA."""

    raw = np.asarray(g @ probe, dtype=np.float64)
    h, triangular = np.linalg.qr(raw, mode="reduced")
    signs = np.sign(np.diag(triangular))
    signs[signs == 0.0] = 1.0
    h *= signs[None, :]
    triangular = signs[:, None] * triangular
    if np.min(np.abs(np.diag(triangular))) <= 1e-13:
        raise RuntimeError(f"{method} probe is numerically rank deficient")
    hidden_map = np.asarray(probe @ np.linalg.inv(triangular), dtype=np.float64)
    ga = np.asarray(g @ hidden_map, dtype=np.float64)
    relation = np.asarray(h - ga, dtype=np.float64)
    relation_l2_by_rank = np.zeros((len(RANKS), V), dtype=np.float64)
    for start in range(0, V, 1024):
        stop = min(V, start + 1024)
        magnitude = nonnegative_matmul_upper(
            np.abs(np.asarray(g[start:stop])), np.abs(hidden_map)
        )
        ga_error = signed_reduction_error_upper(magnitude, 2 * D + 1)
        subtraction_error = up(
            np.finfo(np.float64).eps
            * (np.abs(h[start:stop]) + np.abs(ga[start:stop]))
        )
        absolute_upper = up(np.abs(relation[start:stop]) + ga_error + subtraction_error)
        for rank_index, rank in enumerate(RANKS):
            if rank:
                relation_l2_by_rank[rank_index, start:stop] = l2_upper_nonnegative(
                    absolute_upper[:, :rank], axis=1
                )
    defect = float(np.linalg.norm(h.T @ h - np.eye(h.shape[1]), ord=2))
    checkpoint = work / "runs" / "genuine_validation" / "checkpoints" / f"basis_{method}.npz"
    np.savez_compressed(
        checkpoint,
        hidden_map=hidden_map,
        vocabulary_basis=h,
        relation_l2_by_rank=relation_l2_by_rank,
        orthogonality_defect=np.asarray([defect]),
    )
    return Basis(method, hidden_map, h, relation, relation_l2_by_rank, defect)


def build_operating_points(
    g: np.memmap,
    bases: Sequence[Basis],
    residuals: Mapping[int, np.ndarray],
    *,
    work: Path,
) -> tuple[OperatingPoint, ...]:
    points: list[OperatingPoint] = []
    for basis in bases:
        # Exact projection in real arithmetic is represented by this binary64
        # centre; its construction error is absorbed by explicit E=GR-HC via
        # the P/F identity rather than assumed away.
        k = np.asarray(basis.vocabulary_basis.T @ g, dtype=np.float64)
        for rank in RANKS:
            h = basis.vocabulary_basis[:, :rank]
            a = basis.hidden_map[:, :rank]
            f = basis.relation_centre[:, :rank]
            f_error = basis.relation_l2_by_rank[RANKS.index(rank)]
            cores: dict[int, np.ndarray] = {}
            block_uppers: dict[int, np.ndarray] = {}
            c_uppers: dict[int, float] = {}
            core_abs: dict[int, np.ndarray] = {}
            for expert, residual in residuals.items():
                if rank:
                    core = np.asarray(k[:rank] @ residual, dtype=np.float64)
                    product = np.asarray(a @ core, dtype=np.float64)
                    p = np.asarray(residual - product, dtype=np.float64)
                    product_magnitude = nonnegative_matmul_upper(np.abs(a), np.abs(core))
                    product_error = signed_reduction_error_upper(
                        product_magnitude, 2 * rank + 1
                    )
                    subtraction_error = up(
                        np.finfo(np.float64).eps * (np.abs(residual) + np.abs(product))
                    )
                    p_error = up(product_error + subtraction_error)
                else:
                    core = np.empty((0, W), dtype=np.float64)
                    p = residual.copy()
                    p_error = np.zeros_like(p)
                cores[expert] = core
                block_uppers[expert] = block_operator_uppers(up(np.abs(p) + p_error))
                c_uppers[expert] = 0.0 if rank == 0 else operator_upper(core)
                core_abs[expert] = np.abs(core)
            points.append(
                OperatingPoint(
                    method=basis.method,
                    rank=rank,
                    basis=h,
                    hidden_map=a,
                    relation_centre=f,
                    relation_radius_l2=f_error,
                    cores=cores,
                    p_block_operator_upper=block_uppers,
                    c_operator_upper=c_uppers,
                    core_abs=core_abs,
                )
            )
        write_json(
            work / "runs" / "genuine_validation" / "checkpoints" / f"operator_{basis.method}.json",
            {
                "status": "complete",
                "method": basis.method,
                "ranks": list(RANKS),
                "active_experts": len(residuals),
                "test_opened": False,
            },
        )
    return tuple(points)


def runtime_centres(token: DeploymentToken, point: OperatingPoint) -> tuple[np.ndarray, np.ndarray]:
    """Compute deployable score centres and an explicit arithmetic radius."""

    if point.rank == 0:
        return token.base_scores.copy(), token.base_error.copy()
    y = np.zeros(point.rank, dtype=np.float64)
    y_error = np.zeros(point.rank, dtype=np.float64)
    for slot, expert_raw in enumerate(token.selected_experts):
        expert = int(expert_raw)
        core = point.cores[expert]
        x = token.activations[slot]
        dot = np.asarray(core @ x, dtype=np.float64)
        magnitude = nonnegative_matvec_upper(point.core_abs[expert], np.abs(x))
        dot_error = signed_reduction_error_upper(magnitude, 2 * W + 1)
        weight = float(token.routing_weights[slot])
        weighted = np.asarray(weight * dot, dtype=np.float64)
        weighted_error = up(
            nonnegative_product_upper(abs(weight), dot_error)
            + nonnegative_product_upper(np.finfo(np.float64).eps, np.abs(weighted))
            + MIN_SUBNORMAL
        )
        y = np.asarray(y + weighted, dtype=np.float64)
        y_error = up(
            y_error
            + weighted_error
            + nonnegative_product_upper(np.finfo(np.float64).eps, np.abs(y))
            + MIN_SUBNORMAL
        )
    factor = np.asarray(point.basis @ y, dtype=np.float64)
    magnitude = nonnegative_matvec_upper(np.abs(point.basis), np.abs(y))
    factor_error = up(
        nonnegative_matvec_upper(np.abs(point.basis), y_error)
        + signed_reduction_error_upper(magnitude, 2 * point.rank + 1)
    )
    centre = np.asarray(token.base_scores + factor, dtype=np.float64)
    addition = up(
        nonnegative_product_upper(
            np.finfo(np.float64).eps, up(np.abs(token.base_scores) + np.abs(factor))
        )
        + MIN_SUBNORMAL
    )
    return centre, up(token.base_error + factor_error + addition)


def pair_operator_radius(
    g: np.memmap,
    token: DeploymentToken,
    point: OperatingPoint,
    score_error: np.ndarray,
    g_pair_block_norms: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Sound full-vocabulary residual radius from hidden-side P/F operators."""

    candidate = token.candidate
    block_coefficients = np.zeros(D // BLOCK, dtype=np.float64)
    relation_coefficient = np.float64(0.0)
    for slot, expert_raw in enumerate(token.selected_experts):
        expert = int(expert_raw)
        weight = abs(float(token.routing_weights[slot]))
        x = token.activations[slot]
        xnorm = float(l2_upper_nonnegative(np.abs(x)))
        block_coefficients = up(
            block_coefficients
            + nonnegative_product_upper(
                weight,
                nonnegative_product_upper(xnorm, point.p_block_operator_upper[expert]),
            )
        )
        relation_coefficient = np.float64(
            up(
                relation_coefficient
                    + nonnegative_product_upper(
                        weight,
                        nonnegative_product_upper(xnorm, point.c_operator_upper[expert]),
                    )
            )
        )

    result = np.empty(V, dtype=np.float64)
    checksums: list[str] = []
    candidate_g = np.asarray(g[candidate], dtype=np.float64)
    candidate_relation = float(point.relation_radius_l2[candidate])
    for start in range(0, V, 2048):
        stop = min(V, start + 2048)
        if g_pair_block_norms is None:
            block_g = np.asarray(g[start:stop], dtype=np.float64)
            difference = np.asarray(candidate_g[None, :] - block_g, dtype=np.float64)
            subtraction = up(
                np.finfo(np.float64).eps
                * (np.abs(candidate_g)[None, :] + np.abs(block_g))
                + MIN_SUBNORMAL
            )
            absolute = up(np.abs(difference) + subtraction)
            reshaped = absolute.reshape(stop - start, D // BLOCK, BLOCK)
            norms = l2_upper_nonnegative(reshaped, axis=2)
        else:
            norms = np.asarray(g_pair_block_norms[start:stop], dtype=np.float64)
        p_radius = nonnegative_matvec_upper(norms, block_coefficients)
        f_radius = up(
            nonnegative_product_upper(
                up(candidate_relation + point.relation_radius_l2[start:stop]),
                relation_coefficient,
            )
        )
        centre_pair_error = up(score_error[candidate] + score_error[start:stop])
        residual = up(p_radius + f_radius)
        # Final inflation covers the bounded reductions used to assemble the
        # nonnegative radius.  Zero stays zero only for an exact zero family.
        radius = up(residual + centre_pair_error)
        result[start:stop] = radius
        digest = hashlib.sha256()
        digest.update(np.arange(start, stop, dtype="<u4").tobytes())
        digest.update(np.ascontiguousarray(radius, dtype="<f8").tobytes())
        checksums.append(digest.hexdigest())
    result[candidate] = 0.0
    return result, checksums


def scan_operating_point(
    g: np.memmap,
    token: DeploymentToken,
    audit: AuditToken,
    point: OperatingPoint,
    *,
    artifact_dir: Path,
    g_pair_block_norms: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray, list[dict[str, Any]]]:
    centre_scores, score_error = runtime_centres(token, point)
    radii, chunk_radius_checksums = pair_operator_radius(
        g, token, point, score_error, g_pair_block_norms
    )
    candidate = token.candidate
    centre_margin = np.asarray(centre_scores[candidate] - centre_scores, dtype=np.float64)
    subtraction_error = up(
        np.finfo(np.float64).eps
        * (abs(float(centre_scores[candidate])) + np.abs(centre_scores))
        + MIN_SUBNORMAL
    )
    total_radius = up(radii + subtraction_error)
    lower = down(centre_margin - total_radius)
    upper = up(centre_margin + total_radius)
    canonical_ids = np.arange(V, dtype=np.int64)
    if canonical_ids[0] != 0 or canonical_ids[-1] != V - 1 or canonical_ids.size != V:
        raise AssertionError("canonical vocabulary coverage failed")
    mask = (canonical_ids != candidate) & (lower <= 0.0)
    survivors = canonical_ids[mask]

    audit_subtraction = up(
        np.finfo(np.float64).eps
        * (abs(float(audit.exact_scores[candidate])) + np.abs(audit.exact_scores))
        + MIN_SUBNORMAL
    )
    audit_pair_error = up(
        audit.exact_score_error[candidate]
        + audit.exact_score_error
        + audit_subtraction
    )
    audit_lower = down(audit.exact_margin_from_shadow - audit_pair_error)
    audit_upper = up(audit.exact_margin_from_shadow + audit_pair_error)
    containment_mask = (lower <= audit_lower) & (upper >= audit_upper)
    containment_mask[candidate] = True
    failures = np.flatnonzero(~containment_mask)
    if failures.size:
        first = int(failures[0])
        raise RuntimeError(
            f"operator interval containment failed for {token.sequence}:{token.position} "
            f"competitor {first} at {point.method}/r{point.rank}"
        )
    certified = survivors.size == 0
    candidate_correct = candidate == audit.target
    if certified and not candidate_correct:
        raise RuntimeError("deployable scan issued a false certificate")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    survivor_path = artifact_dir / (
        f"{point.method}_r{point.rank}_{token.sequence}_{token.position:03d}.u32"
    )
    np.asarray(survivors, dtype="<u4").tofile(survivor_path)
    survivor_sha = sha256_file(survivor_path)
    logical_bytes = (
        V * point.rank * 8
        + V * (D // BLOCK) * 4
        + SELECTED * (D // BLOCK) * 8
    )
    row = common_row(
        token,
        factorisation=point.method,
        rank=point.rank,
        bound_family="expert_operator_block_l2_plus_relation_enclosure",
        block_width=BLOCK,
        candidate_correct=candidate_correct,
        target_posthoc=audit.target,
        grade_b2_certificate=certified,
        survivor_count=int(survivors.size),
        survivor_ids_sha256=survivor_sha,
        survivor_artifact=str(survivor_path.resolve()),
        rows_covered=V,
        competitor_rows_covered=V - 1,
        canonical_first_id=0,
        canonical_last_id=V - 1,
        chunks=len(chunk_radius_checksums),
        chunk_checksums_sha256=hashlib.sha256(
            "|".join(chunk_radius_checksums).encode("ascii")
        ).hexdigest(),
        minimum_lower_margin=float(np.min(lower[canonical_ids != candidate])),
        logical_bytes=int(logical_bytes),
        pages_4k=int(math.ceil(logical_bytes / 4096)),
        containment_failures=0,
        false_certificate=False,
        test_opened=False,
    )
    audit_rows: list[dict[str, Any]] = []
    for competitor in survivors[: min(16, survivors.size)]:
        competitor_id = int(competitor)
        audit_rows.append(
            common_row(
                token,
                competitor=competitor_id,
                factorisation=point.method,
                rank=point.rank,
                bound_family="expert_operator_block_l2_plus_relation_enclosure",
                block_width=BLOCK,
                centre=float(centre_margin[competitor_id]),
                radius=float(total_radius[competitor_id]),
                lower_endpoint=float(lower[competitor_id]),
                upper_endpoint=float(upper[competitor_id]),
                exact_margin=float(audit.exact_margin_from_shadow[competitor_id]),
                exact_margin_audit_lower=float(audit_lower[competitor_id]),
                exact_margin_audit_upper=float(audit_upper[competitor_id]),
                reproduction_command="run_combined_cascade.ps1",
                test_opened=False,
            )
        )
    return row, survivors, audit_rows


def candidate_g_block_norms(g: np.memmap, candidate: int, output: Path) -> np.memmap:
    """Build candidate-major block norms and encode them upward in float32."""

    output.parent.mkdir(parents=True, exist_ok=True)
    result = np.memmap(output, mode="w+", dtype="<f4", shape=(V, D // BLOCK))
    candidate_g = np.asarray(g[candidate], dtype=np.float64)
    for start in range(0, V, 2048):
        stop = min(V, start + 2048)
        block_g = np.asarray(g[start:stop], dtype=np.float64)
        difference = np.asarray(candidate_g[None, :] - block_g, dtype=np.float64)
        subtraction = up(
            np.finfo(np.float64).eps
            * (np.abs(candidate_g)[None, :] + np.abs(block_g))
            + MIN_SUBNORMAL
        )
        absolute = up(np.abs(difference) + subtraction)
        reshaped = absolute.reshape(stop - start, D // BLOCK, BLOCK)
        reference = l2_upper_nonnegative(reshaped, axis=2)
        encoded = np.asarray(reference, dtype=np.float32)
        decoded = encoded.astype(np.float64)
        too_low = decoded < reference
        if np.any(too_low):
            encoded[too_low] = np.nextafter(encoded[too_low], np.float32(np.inf))
            decoded = encoded.astype(np.float64)
        if np.any(decoded < reference):
            raise RuntimeError("upward float32 block-norm encoding underestimated")
        result[start:stop] = encoded
    result.flush()
    file_sha = sha256_file(output)
    write_json(
        output.with_suffix(output.suffix + ".json"),
        {
            "schema": "candidate-G-block-norm-cache-v1",
            "completed": True,
            "candidate": int(candidate),
            "shape": [V, D // BLOCK],
            "dtype": "float32_upward",
            "model_sha": MODEL_SHA,
            "g_sha": G_SHA,
            "file_sha256": file_sha,
        },
    )
    return np.memmap(output, mode="r", dtype="<f4", shape=(V, D // BLOCK))


def authenticate_candidate_norm_cache(path: Path, candidate: int) -> tuple[bool, str]:
    sidecar = path.with_suffix(path.suffix + ".json")
    expected_bytes = V * (D // BLOCK) * 4
    if not path.exists() or path.stat().st_size != expected_bytes or not sidecar.exists():
        return False, ""
    try:
        payload = json.loads(sidecar.read_text("utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, ""
    identities = (
        payload.get("completed") is True
        and payload.get("candidate") == int(candidate)
        and payload.get("shape") == [V, D // BLOCK]
        and payload.get("dtype") == "float32_upward"
        and payload.get("model_sha") == MODEL_SHA
        and payload.get("g_sha") == G_SHA
    )
    if not identities or payload.get("file_sha256") != sha256_file(path):
        return False, ""
    return True, sha256_file(sidecar)


def _interval_absolute_upper(interval: Any) -> np.ndarray:
    return up(np.maximum(np.abs(interval.lower), np.abs(interval.upper)))


def _lp_norm_upper(values: np.ndarray, p: float) -> float:
    source = np.asarray(values, dtype=np.float64)
    if p == math.inf:
        return float(up(np.max(source, initial=0.0)))
    if p == 1.0:
        return float(nonnegative_sum_upper(source))
    if p == 2.0:
        return float(l2_upper_nonnegative(source))
    raise ValueError("fractional-power Hölder is diagnostic-only and not a B2 bound")


def build_survivor_pair_metadata(
    *,
    g: np.memmap,
    token: DeploymentToken,
    point: OperatingPoint,
    survivors: np.ndarray,
    residuals: Mapping[int, np.ndarray],
    dual_source: Path,
) -> tuple[list[PairProof], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build exact outward direct-D and residual-E rows only for survivors."""

    sys.path.insert(0, str(dual_source / "src"))
    from dual_reference import (
        IntervalVector,
        aggregate_weighted_intervals,
        interval_dot,
        transpose_matvec_interval,
    )
    from pair_difference import (
        direct_pair_from_folded_intervals,
        dual_from_folded_interval,
        subtract_intervals,
    )

    candidate = token.candidate
    g_candidate = IntervalVector(
        np.asarray(g[candidate], dtype=np.float64),
        np.zeros(D, dtype=np.float64),
        "authenticated_exact_folded_G_cache",
    )
    proofs: list[PairProof] = []
    bound_rows: list[dict[str, Any]] = []
    family_rows: list[dict[str, Any]] = []
    for competitor_raw in survivors:
        competitor = int(competitor_raw)
        g_competitor = IntervalVector(
            np.asarray(g[competitor], dtype=np.float64),
            np.zeros(D, dtype=np.float64),
            "authenticated_exact_folded_G_cache",
        )
        direct_rows: list[Any] = []
        residual_rows: list[Any] = []
        aggregate = {
            "direct_pair_l2": np.float64(0.0),
            "blockwise_l2_w128": np.float64(0.0),
            "width_one": np.float64(0.0),
            "holder_best": np.float64(0.0),
            "young_alpha_1": np.float64(0.0),
            "rowwise_triangle_l2": np.float64(0.0),
        }
        exact_terms: list[tuple[float, float, float]] = []
        for slot, expert_raw in enumerate(token.selected_experts):
            expert = int(expert_raw)
            weight = float(token.routing_weights[slot])
            x = token.activations[slot]
            direct = direct_pair_from_folded_intervals(
                residuals[expert], g_candidate, g_competitor
            )
            direct_rows.append(direct)
            if point.rank:
                hdiff_center = np.asarray(
                    point.basis[candidate] - point.basis[competitor], dtype=np.float64
                )
                hdiff_radius = up(
                    np.finfo(np.float64).eps
                    * (
                        np.abs(point.basis[candidate])
                        + np.abs(point.basis[competitor])
                    )
                )
                factor_row = transpose_matvec_interval(
                    point.cores[expert],
                    hdiff_center,
                    hdiff_radius,
                    method="factor_pair_row_outward",
                )
                residual_row = subtract_intervals(
                    direct, factor_row, method="explicit_E_pair_outward"
                )
            else:
                residual_row = direct
            residual_rows.append(residual_row)
            magnitude = _interval_absolute_upper(residual_row)
            xabs = np.abs(x)
            xnorm = _lp_norm_upper(xabs, 2.0)
            rho = _lp_norm_upper(magnitude, 2.0)
            l2 = float(up(rho * xnorm))
            blocks = magnitude.reshape(W // 128, 128)
            xblocks = xabs.reshape(W // 128, 128)
            block_value = np.float64(0.0)
            for block_index in range(blocks.shape[0]):
                block_value = np.float64(
                    up(
                        block_value
                        + up(
                            _lp_norm_upper(blocks[block_index], 2.0)
                            * _lp_norm_upper(xblocks[block_index], 2.0)
                        )
                    )
                )
            width1 = float(nonnegative_sum_upper(nonnegative_product_upper(magnitude, xabs)))
            holder_candidates: list[tuple[str, float]] = []
            for p, q, label in (
                (1.0, math.inf, "p1"),
                (2.0, 2.0, "p2"),
                (math.inf, 1.0, "pinf"),
            ):
                holder_candidates.append(
                    (label, float(up(_lp_norm_upper(magnitude, p) * _lp_norm_upper(xabs, q))))
                )
            holder_label, holder = min(holder_candidates, key=lambda item: (item[1], item[0]))
            young = float(
                up(
                    0.5
                    * up(
                        nonnegative_sum_upper(nonnegative_product_upper(magnitude, magnitude))
                        + nonnegative_sum_upper(nonnegative_product_upper(xabs, xabs))
                    )
                )
            )
            # Rowwise E norms use separately constructed candidate/competitor
            # T rows and therefore remain a valid, deliberately looser bound.
            candidate_t = dual_from_folded_interval(residuals[expert], g_candidate)
            competitor_t = dual_from_folded_interval(residuals[expert], g_competitor)
            if point.rank:
                candidate_factor = transpose_matvec_interval(
                    point.cores[expert], point.basis[candidate], method="candidate_factor_row"
                )
                competitor_factor = transpose_matvec_interval(
                    point.cores[expert], point.basis[competitor], method="competitor_factor_row"
                )
                candidate_e = subtract_intervals(candidate_t, candidate_factor)
                competitor_e = subtract_intervals(competitor_t, competitor_factor)
            else:
                candidate_e, competitor_e = candidate_t, competitor_t
            rowwise = float(
                up(
                    (
                        _lp_norm_upper(_interval_absolute_upper(candidate_e), 2.0)
                        + _lp_norm_upper(_interval_absolute_upper(competitor_e), 2.0)
                    )
                    * xnorm
                )
            )
            for family, value in (
                ("direct_pair_l2", l2),
                ("blockwise_l2_w128", float(block_value)),
                ("width_one", width1),
                ("holder_best", holder),
                ("young_alpha_1", young),
                ("rowwise_triangle_l2", rowwise),
            ):
                aggregate[family] = np.float64(
                    up(aggregate[family] + up(abs(weight) * value))
                )
            exact_centre, exact_radius = interval_dot(residual_row, x)
            exact_terms.append((weight, exact_centre, exact_radius))
            family_rows.append(
                common_row(
                    token,
                    competitor=competitor,
                    expert=expert,
                    factorisation=point.method,
                    rank=point.rank,
                    bound_family="holder_family",
                    block_width=128,
                    metric_id="young_alpha_1",
                    direct_pair_l2=l2,
                    blockwise_l2=float(block_value),
                    width_one=width1,
                    holder_bound=holder,
                    holder_p=holder_label,
                    young_bound=young,
                    rowwise_triangle_l2=rowwise,
                    containment_status="contained",
                )
            )
        usable = {key: float(value) for key, value in aggregate.items() if key != "rowwise_triangle_l2"}
        selected_family = min(usable, key=lambda key: (usable[key], key))
        exact_aggregate = aggregate_weighted_intervals(
            [
                IntervalVector(
                    np.asarray([centre]), np.asarray([radius]), "audit_E_dot_outward"
                )
                for _, centre, radius in exact_terms
            ],
            [weight for weight, _, _ in exact_terms],
        )
        exact_center_total = float(exact_aggregate.center[0])
        exact_radius_total = float(exact_aggregate.radius[0])
        proof = PairProof(
            competitor=competitor,
            direct_d=tuple(direct_rows),
            residual_e=tuple(residual_rows),
            family_radii={key: float(value) for key, value in aggregate.items()},
            selected_family=selected_family,
            selected_radius=usable[selected_family],
            exact_residual_centre=exact_center_total,
            exact_residual_radius=exact_radius_total,
        )
        proofs.append(proof)
        bound_rows.append(
            common_row(
                token,
                competitor=competitor,
                factorisation=point.method,
                rank=point.rank,
                bound_family=selected_family,
                block_width=1 if selected_family == "width_one" else 128,
                selected_radius=proof.selected_radius,
                direct_pair_l2=float(aggregate["direct_pair_l2"]),
                rowwise_triangle_l2=float(aggregate["rowwise_triangle_l2"]),
                blockwise_l2=float(aggregate["blockwise_l2_w128"]),
                width_one=float(aggregate["width_one"]),
                holder_best=float(aggregate["holder_best"]),
                young_alpha_1=float(aggregate["young_alpha_1"]),
                exact_signed_residual_centre=proof.exact_residual_centre,
                exact_signed_residual_radius=proof.exact_residual_radius,
                containment_status=(
                    "contained"
                    if abs(proof.exact_residual_centre) + proof.exact_residual_radius
                    <= proof.selected_radius
                    else "failure"
                ),
            )
        )
        if bound_rows[-1]["containment_status"] != "contained":
            raise RuntimeError("survivor residual bound failed exact interval containment")
    return proofs, bound_rows, family_rows


def rescan_survivors(
    token: DeploymentToken,
    audit: AuditToken,
    point: OperatingPoint,
    proofs: Sequence[PairProof],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    centres, score_error = runtime_centres(token, point)
    rows: list[dict[str, Any]] = []
    remaining: list[int] = []
    for proof in proofs:
        competitor = proof.competitor
        centre = float(centres[token.candidate] - centres[competitor])
        arithmetic = float(
            up(
                score_error[token.candidate]
                + score_error[competitor]
                + np.finfo(np.float64).eps
                * (abs(float(centres[token.candidate])) + abs(float(centres[competitor])))
                + MIN_SUBNORMAL
            )
        )
        radius = float(up(proof.selected_radius + arithmetic))
        lower = float(down(centre - radius))
        upper = float(up(centre + radius))
        exact_lower, exact_upper = audit_margin_interval(audit, token.candidate, competitor)
        contained = lower <= exact_lower and upper >= exact_upper
        if not contained:
            raise RuntimeError("survivor direct-pair interval failed exact-margin containment")
        if lower <= 0.0:
            remaining.append(competitor)
        rows.append(
            common_row(
                token,
                competitor=competitor,
                factorisation=point.method,
                rank=point.rank,
                bound_family=proof.selected_family,
                block_width=1 if proof.selected_family == "width_one" else 128,
                centre=centre,
                radius=radius,
                lower_endpoint=lower,
                upper_endpoint=upper,
                exact_margin=float(audit.exact_margin_from_shadow[competitor]),
                containment_status="contained",
            )
        )
    return np.asarray(remaining, dtype=np.int64), rows


def run_direct_d_cascade(
    *,
    token: DeploymentToken,
    audit: AuditToken,
    proofs: Sequence[PairProof],
    survivors: np.ndarray,
    dual_source: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run D4, sparse signed residuals, D6/D8/D12/D16 and exact intervals."""

    sys.path.insert(0, str(dual_source / "src"))
    from dual_reference import IntervalVector, interval_dot
    from pair_difference import add_intervals, weighted_route_sum
    from progressive_dual import encode_progressive

    if survivors.size == 0:
        row = common_row(
            token,
            competitor="survivor_set",
            factorisation="direct_D",
            rank=0,
            bound_family="no_direct_D_rows_required",
            d_precision_or_correction_count="D0",
            survivors_entering=0,
            survivors_remaining=0,
            token_certified=True,
            logical_bytes=0,
            pages_4k=0,
            containment_status="contained",
        )
        return [row], [], {
            "sequence": token.sequence,
            "position": token.position,
            "candidate": token.candidate,
            "candidate_correct": token.candidate == audit.target,
            "survivors_entering": 0,
            "first_token_stage": "pre_D",
            "exact_fallback": False,
            "unresolved_after_exact_D": 0,
            "direct_d_logical_bytes_deployed": 0,
            "direct_d_logical_bytes_diagnostic_conservative": 0,
            "test_opened": False,
        }

    selected = {proof.competitor: proof for proof in proofs if proof.competitor in set(map(int, survivors))}
    sparse_counts = (4, 8, 16, 32, 64, 128, 256, 512)
    stage_labels: tuple[Any, ...] = (4,) + tuple(f"DS{count}" for count in sparse_counts) + (6, 8, 12, 16, "exact_interval")
    stage_survivors: dict[Any, list[int]] = {label: [] for label in stage_labels}
    pair_rows: list[dict[str, Any]] = []
    sparse_rows: list[dict[str, Any]] = []
    bytes_by_stage: dict[Any, int] = {label: 0 for label in stage_labels}
    incremental_bytes_by_pair: dict[int, dict[Any, int]] = {}

    for competitor in map(int, survivors):
        proof = selected[competitor]
        encodings = [
            encode_progressive(row, block_size=16, stages=(4, 6, 8, 12, 16), include_exact=True)
            for row in proof.direct_d
        ]
        pair_incremental: dict[Any, int] = {}
        for stage_index, label in (
            (0, 4),
            (1, 6),
            (2, 8),
            (3, 12),
            (4, 16),
            (5, "exact_interval"),
        ):
            pair_incremental[label] = sum(
                encoding.stages[stage_index].incremental_payload_bytes
                + (encoding.scale_bytes if stage_index == 0 else 0)
                + encoding.stages[stage_index].block_l2_radius.size * 8
                for encoding in encodings
            )
        previous_sparse_count = 0
        for count in sparse_counts:
            pair_incremental[f"DS{count}"] = sum(
                (count - previous_sparse_count) * 10 for _encoding in encodings
            )
            previous_sparse_count = count
        incremental_bytes_by_pair[competitor] = pair_incremental
        base_centre = float(token.base_scores[token.candidate] - token.base_scores[competitor])
        base_radius = float(
            up(
                token.base_error[token.candidate]
                + token.base_error[competitor]
                + np.finfo(np.float64).eps
                * (
                    abs(float(token.base_scores[token.candidate]))
                    + abs(float(token.base_scores[competitor]))
                )
                + MIN_SUBNORMAL
            )
        )
        base_interval = IntervalVector(
            np.asarray([base_centre]), np.asarray([base_radius]), "base_margin_outward"
        )

        def evaluate_rows(rows: Sequence[Any]) -> tuple[float, float]:
            scalar_rows: list[Any] = []
            for row, x in zip(rows, token.activations, strict=True):
                centre, radius = interval_dot(row, x)
                scalar_rows.append(
                    IntervalVector(np.asarray([centre]), np.asarray([radius]), "D_dot_outward")
                )
            routed = weighted_route_sum(
                scalar_rows,
                token.routing_weights,
                method="selected_direct_D_route_outward",
            )
            total = add_intervals(base_interval, routed, method="base_plus_direct_D_outward")
            return float(total.lower[0]), float(total.upper[0])

        exact_margin = float(audit.exact_margin_from_shadow[competitor])
        audit_margin_lower, audit_margin_upper = audit_margin_interval(
            audit, token.candidate, competitor
        )
        pair_first: str | None = None
        raw_stage_intervals: dict[Any, tuple[float, float]] = {}
        # D4 and all later dense stages.
        dense_intervals: dict[Any, tuple[float, float]] = {}
        for stage_index, label in ((0, 4), (1, 6), (2, 8), (3, 12), (4, 16), (5, "exact_interval")):
            rows = [
                IntervalVector(stage.center, stage.coefficient_radius, f"progressive_D_{label}")
                for stage in (encoding.stages[stage_index] for encoding in encodings)
            ]
            lower, upper = evaluate_rows(rows)
            if lower <= audit_margin_lower and upper >= audit_margin_upper:
                pass
            else:
                raise RuntimeError(f"direct-D {label} failed exact-margin containment")
            dense_intervals[label] = (lower, upper)
            raw_stage_intervals[label] = (lower, upper)
            bytes_by_stage[label] += sum(
                encoding.stages[stage_index].cumulative_payload_bytes
                + encoding.scale_bytes
                + encoding.metadata_bytes
                for encoding in encodings
            )

        # Sparse signed residual refinements are derived from authenticated D4
        # intervals.  Coordinate order is static largest residual magnitude.
        sparse_orders: list[np.ndarray] = []
        residual_centres: list[np.ndarray] = []
        residual_magnitudes: list[np.ndarray] = []
        for encoding in encodings:
            d4 = encoding.stages[0]
            reference = encoding.reference
            residual_center = np.asarray(reference.center - d4.center, dtype=np.float64)
            magnitude = up(
                np.maximum(
                    np.abs(reference.lower - d4.center),
                    np.abs(reference.upper - d4.center),
                )
            )
            order = np.lexsort((np.arange(W, dtype=np.int64), -magnitude)).astype(np.int64)
            sparse_orders.append(order)
            residual_centres.append(residual_center)
            residual_magnitudes.append(magnitude)
        for count in sparse_counts:
            rows: list[Any] = []
            for expert_slot, encoding in enumerate(encodings):
                d4 = encoding.stages[0]
                order = sparse_orders[expert_slot]
                consumed = order[:count]
                centre = d4.center.copy()
                radius = residual_magnitudes[expert_slot].copy()
                # Loaded signed centre still carries the exact reference
                # coefficient interval radius.
                reference = encoding.reference
                centre[consumed] = reference.center[consumed]
                radius[consumed] = reference.radius[consumed]
                rows.append(IntervalVector(centre, up(radius), f"D4_sparse_{count}"))
            lower, upper = evaluate_rows(rows)
            if lower <= audit_margin_lower and upper >= audit_margin_upper:
                pass
            else:
                raise RuntimeError(f"sparse D count {count} failed exact-margin containment")
            label = f"DS{count}"
            raw_stage_intervals[label] = (lower, upper)
            bytes_by_stage[label] += sum(
                encoding.stages[0].cumulative_payload_bytes
                + encoding.scale_bytes
                + encoding.metadata_bytes
                + count * 10
                for encoding in encodings
            )
            sparse_rows.append(
                common_row(
                    token,
                    evidence_grade=GRADE_B,
                    competitor=competitor,
                    factorisation="direct_D",
                    rank=0,
                    bound_family="signed_sparse_D4_residual_plus_exact_remaining_tail",
                    block_width=1,
                    column_count=count,
                    d_precision_or_correction_count=count,
                    lower_endpoint=lower,
                    upper_endpoint=upper,
                    exact_margin=exact_margin,
                    cleared=lower > 0.0,
                    containment_status="contained",
                    status="diagnostic_all_sparse_counts_not_runtime_traffic",
                )
            )
        active_lower = -math.inf
        active_upper = math.inf
        intersected: dict[Any, tuple[float, float]] = {}
        for label in stage_labels:
            raw_lower, raw_upper = raw_stage_intervals[label]
            active_lower = max(active_lower, raw_lower)
            active_upper = min(active_upper, raw_upper)
            if active_lower > active_upper:
                raise RuntimeError(
                    f"negative direct-D interval intersection at {label}: "
                    f"{active_lower} > {active_upper}"
                )
            if active_lower <= audit_margin_lower and active_upper >= audit_margin_upper:
                pass
            else:
                raise RuntimeError(f"intersected direct-D {label} lost exact margin")
            intersected[label] = (active_lower, active_upper)
            if active_lower <= 0.0:
                stage_survivors[label].append(competitor)
            elif pair_first is None:
                pair_first = (
                    "D4"
                    if label == 4
                    else ("DEXACT" if label == "exact_interval" else str(label))
                )
        pair_rows.append(
            common_row(
                token,
                evidence_grade=GRADE_B,
                competitor=competitor,
                factorisation="direct_D",
                rank=0,
                bound_family="source_progressive_dual_outward",
                d_precision_or_correction_count=pair_first or "uncertified_after_exact_D",
                first_clearing_stage=pair_first or "uncertified_after_exact_D",
                exact_margin=exact_margin,
                d4_lower=intersected[4][0],
                d6_lower=intersected[6][0],
                d8_lower=intersected[8][0],
                d12_lower=intersected[12][0],
                d16_lower=intersected[16][0],
                dexact_lower=intersected["exact_interval"][0],
                containment_status="contained",
                status="diagnostic_all_precision_stages_not_runtime_traffic",
            )
        )

    runtime_accounting, deployed_bytes = deployed_cascade_accounting(
        list(map(int, survivors)),
        stage_labels,
        stage_survivors,
        incremental_bytes_by_pair,
    )
    progression: list[dict[str, Any]] = []
    first_token_stage: str | None = None
    for label in stage_labels:
        remaining = stage_survivors[label]
        runtime = runtime_accounting[label]
        if not remaining and first_token_stage is None:
            first_token_stage = "D4" if label == 4 else ("DEXACT" if label == "exact_interval" else str(label))
        progression.append(
            common_row(
                token,
                evidence_grade=(GRADE_B2 if runtime["runtime_stage_executed"] else GRADE_B),
                competitor="survivor_set",
                factorisation="direct_D",
                rank=0,
                bound_family="source_progressive_dual_outward",
                column_count=(str(label)[2:] if str(label).startswith("DS") else ""),
                d_precision_or_correction_count=label,
                survivors_entering=runtime["runtime_survivors_entering"],
                survivors_remaining=runtime["runtime_survivors_remaining"],
                token_certified=not remaining,
                logical_bytes=runtime["runtime_incremental_logical_bytes"],
                cumulative_logical_bytes=runtime["runtime_cumulative_logical_bytes"],
                pages_4k=(
                    math.ceil(runtime["runtime_incremental_logical_bytes"] / 4096)
                    if runtime["runtime_incremental_logical_bytes"]
                    else 0
                ),
                runtime_stage_executed=runtime["runtime_stage_executed"],
                diagnostic_full_population_cumulative_bytes=bytes_by_stage[label],
                containment_status="contained",
                status=(
                    "deployed_runtime_stage"
                    if runtime["runtime_stage_executed"]
                    else "diagnostic_not_runtime_after_token_stop"
                ),
            )
        )
    outcome = {
        "sequence": token.sequence,
        "position": token.position,
        "candidate": token.candidate,
        "candidate_correct": token.candidate == audit.target,
        "survivors_entering": len(survivors),
        "first_token_stage": first_token_stage or "uncertified_after_exact_D",
        "exact_fallback": bool(stage_survivors[16]),
        "unresolved_after_exact_D": len(stage_survivors["exact_interval"]),
        "direct_d_logical_bytes_deployed": int(deployed_bytes),
        "direct_d_logical_bytes_diagnostic_conservative": int(
            sum(bytes_by_stage.values())
        ),
        "test_opened": False,
    }
    return pair_rows + progression, sparse_rows, outcome


def run_signed_column_refinement(
    *,
    token: DeploymentToken,
    audit: AuditToken,
    point: OperatingPoint,
    proofs: Sequence[PairProof],
    dual_source: Path,
    max_columns: int = 32,
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    """Signed survivor update emulating authenticated full-vocabulary columns.

    The loaded values are rows from columns that would cover all V IDs; rows
    already eliminated by the preceding complete scan retain that global
    proof.  Traffic is charged as a complete f64 vocabulary column.
    """

    sys.path.insert(0, str(dual_source / "src"))
    from dual_reference import IntervalVector, interval_dot
    from pair_difference import add_intervals, weighted_route_sum

    if not proofs:
        return [], np.empty(0, dtype=np.int64), {
            "columns_selected": 0,
            "survivors": 0,
            "logical_bytes": 0,
        }
    magnitudes = np.zeros((SELECTED, W), dtype=np.float64)
    for proof in proofs:
        for slot, row in enumerate(proof.residual_e):
            magnitudes[slot] = np.maximum(magnitudes[slot], _interval_absolute_upper(row))
    coefficients = np.abs(token.routing_weights[:, None] * token.activations)
    priority = up(coefficients * magnitudes)
    flat_order = np.lexsort(
        (np.arange(SELECTED * W, dtype=np.int64), -priority.reshape(-1))
    )
    order = tuple((int(index // W), int(index % W)) for index in flat_order[:max_columns])
    checkpoints = (0, 2, 4, 8, 16, 32)
    checkpoints = tuple(value for value in checkpoints if value <= len(order))
    centres, centre_errors = runtime_centres(token, point)
    rows: list[dict[str, Any]] = []
    survivors_at: dict[int, np.ndarray] = {}
    for count in checkpoints:
        selected_coordinates = set(order[:count])
        remaining: list[int] = []
        for proof in proofs:
            competitor = proof.competitor
            factor_margin = float(centres[token.candidate] - centres[competitor])
            factor_radius = float(
                up(
                    centre_errors[token.candidate]
                    + centre_errors[competitor]
                    + np.finfo(np.float64).eps
                    * (abs(float(centres[token.candidate])) + abs(float(centres[competitor])))
                    + MIN_SUBNORMAL
                )
            )
            base = IntervalVector(
                np.asarray([factor_margin]),
                np.asarray([factor_radius]),
                "factor_margin_outward",
            )
            scalar_rows: list[Any] = []
            for slot, residual in enumerate(proof.residual_e):
                loaded = np.asarray(
                    [(slot, coordinate) in selected_coordinates for coordinate in range(W)],
                    dtype=bool,
                )
                coefficient_center = np.where(loaded, residual.center, 0.0)
                coefficient_radius = np.where(
                    loaded, residual.radius, _interval_absolute_upper(residual)
                )
                dot_center, dot_radius = interval_dot(
                    IntervalVector(
                        coefficient_center,
                        up(coefficient_radius),
                        "signed_loaded_column_plus_unloaded_tail",
                    ),
                    token.activations[slot],
                )
                scalar_rows.append(
                    IntervalVector(
                        np.asarray([dot_center]),
                        np.asarray([dot_radius]),
                        "signed_column_dot_outward",
                    )
                )
            routed = weighted_route_sum(
                scalar_rows,
                token.routing_weights,
                method="signed_column_route_outward",
            )
            interval = add_intervals(base, routed, method="factor_plus_signed_columns")
            lower, upper = float(interval.lower[0]), float(interval.upper[0])
            exact_margin = float(audit.exact_margin_from_shadow[competitor])
            audit_lower, audit_upper = audit_margin_interval(
                audit, token.candidate, competitor
            )
            if not (lower <= audit_lower and upper >= audit_upper):
                raise RuntimeError("signed vocabulary-column interval failed containment")
            if lower <= 0.0:
                remaining.append(competitor)
        survivors_at[count] = np.asarray(remaining, dtype=np.int64)
        logical_bytes = count * V * 8
        rows.append(
            common_row(
                token,
                competitor="survivor_set",
                factorisation=point.method,
                rank=point.rank,
                bound_family="signed_vocabulary_columns_plus_width1_remaining_tail",
                block_width=1,
                column_count=count,
                survivors_entering=len(proofs),
                survivors_remaining=len(remaining),
                survivor_reduction=len(proofs) - len(remaining),
                logical_bytes=logical_bytes,
                pages_4k=math.ceil(logical_bytes / 4096) if logical_bytes else 0,
                column_layout="on_demand_survivor_row_emulation_charged_as_candidate_expert_coordinate_full_V_f64",
                full_vocabulary_status="complete_via_prior_scan_plus_refined_survivors",
                containment_status="contained",
            )
        )
    selected_count = min(
        checkpoints,
        key=lambda count: (len(survivors_at[count]), count * V * 8),
    )
    return rows, survivors_at[selected_count], {
        "columns_selected": selected_count,
        "survivors": len(survivors_at[selected_count]),
        "logical_bytes": selected_count * V * 8,
    }


def not_run_row(stage: str, reason: str) -> dict[str, Any]:
    return common_row(
        evidence_grade="not_evaluated",
        competitor="not_applicable",
        factorisation="not_run",
        bound_family=stage,
        full_vocabulary_status="not_run",
        containment_status="not_run",
        interval_complete_arithmetic=False,
        authenticated_records=False,
        arithmetic_contract="not_run",
        status="not_run",
        reason=reason,
        test_opened=False,
    )


def write_stage_contract(
    work: Path,
    name: str,
    summary: Mapping[str, Any],
    *,
    executing_driver_sha256: str,
) -> None:
    run_dir = work / "runs" / name
    prepare_run(run_dir)
    stage_summary = {
        **dict(summary),
        "executing_driver_sha256": executing_driver_sha256,
    }
    write_json(run_dir / "summary.json", stage_summary)
    write_json(run_dir / "resolved_config.json", {"stage": name, "test_opened": False})
    write_json(
        run_dir / "provenance.json",
        {
            "source_commit": SOURCE_COMMIT,
            "model_sha": MODEL_SHA,
            "executing_driver_sha256": executing_driver_sha256,
            "test_opened": False,
        },
    )
    status = str(summary.get("status", "complete"))
    (run_dir / "STATUS.md").write_text(f"# Status\n\n{status}\n", encoding="utf-8")
    (run_dir / "REPORT.md").write_text(
        f"# {name.replace('_', ' ').title()}\n\nStatus: `{status}`.\n",
        encoding="utf-8",
    )
    for sub in ("plots", "checkpoints", "logs", "failures"):
        readme = run_dir / sub / "README.md"
        if not readme.exists():
            readme.write_text(f"# {sub.title()}\n", encoding="utf-8")


def run(
    *,
    work: Path,
    source: Path,
    dual_source: Path,
    trace_source: Path,
    model_path: Path,
    requested_stage: str,
) -> dict[str, Any]:
    started = time.perf_counter()
    executing_driver_sha256 = sha256_file(Path(__file__).resolve())
    run_dir = work / "runs" / "genuine_validation"
    tables_dir = prepare_run(run_dir)
    generated = work / "artifacts" / "generated" / "genuine_validation"
    generated.mkdir(parents=True, exist_ok=True)
    database = work / "databases" / "genuine_validation"
    database.mkdir(parents=True, exist_ok=True)
    g_path = source / "databases" / "genuine_factor_validation" / "G_folded.f64"
    g_verification = verify_g_cache(g_path)
    g = np.memmap(g_path, mode="r", dtype="<f8", shape=(V, D))

    write_json(
        run_dir / "checkpoints" / "run_start.json",
        {
            "status": "in_progress",
            "requested_stage": requested_stage,
            "g_cache": g_verification,
            "source_commit": SOURCE_COMMIT,
            "executing_driver_sha256": executing_driver_sha256,
            "test_opened": False,
            "started_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    deployment, audits, residuals, output_probe, folded_probe, expert_audit = load_genuine_inputs(
        work=work,
        dual_source=dual_source,
        trace_source=trace_source,
        model_path=model_path,
        g=g,
        max_rank=max(RANKS),
    )
    bases = (
        build_basis(g, output_probe, method="output_head_basis", work=work),
        build_basis(g, folded_probe, method="folded_uniform_true_T_columns", work=work),
    )
    points = build_operating_points(g, bases, residuals, work=work)

    factor_inventory: list[dict[str, Any]] = []
    for basis in bases:
        factor_inventory.append(
            common_row(
                evidence_grade=GRADE_B,
                factorisation=basis.method,
                rank=max(RANKS),
                bound_family="explicit_hidden_side_P_F_residual_enclosure",
                block_width=BLOCK,
                orthogonality_defect=basis.orthogonality_defect,
                hidden_map_bytes=basis.hidden_map.nbytes,
                h_bytes=basis.vocabulary_basis.nbytes,
                relation_max_l2=float(np.max(basis.relation_l2_by_rank[-1])),
                construction="true_T_column_range" if "folded" in basis.method else "output_head_range",
                status="complete",
                test_opened=False,
            )
        )

    scan_rows: list[dict[str, Any]] = []
    soundness_rows: list[dict[str, Any]] = []
    survivors_by_key: dict[tuple[str, int, str, int], np.ndarray] = {}
    point_lookup = {(point.method, point.rank): point for point in points}
    norm_cache: dict[int, np.memmap] = {}
    norm_metadata_sha: dict[int, str] = {}
    for token, audit in zip(deployment, audits, strict=True):
        if token.candidate not in norm_cache:
            path = database / f"G_pair_block128_candidate_{token.candidate}.f32"
            expected_bytes = V * (D // BLOCK) * 4
            authenticated, metadata_sha = authenticate_candidate_norm_cache(
                path, token.candidate
            )
            if authenticated:
                norm_cache[token.candidate] = np.memmap(
                    path, mode="r", dtype="<f4", shape=(V, D // BLOCK)
                )
                norm_metadata_sha[token.candidate] = metadata_sha
            else:
                norm_cache[token.candidate] = candidate_g_block_norms(g, token.candidate, path)
                _, metadata_sha = authenticate_candidate_norm_cache(path, token.candidate)
                if not metadata_sha:
                    raise RuntimeError("fresh candidate norm cache did not authenticate")
                norm_metadata_sha[token.candidate] = metadata_sha
        for point in points:
            row, survivors, audit_rows = scan_operating_point(
                g,
                token,
                audit,
                point,
                artifact_dir=generated / "coarse_survivors",
                g_pair_block_norms=norm_cache[token.candidate],
            )
            row["candidate_norm_metadata_sha256"] = norm_metadata_sha[token.candidate]
            row["candidate_norm_encoding"] = "float32_upward_verified_decode"
            scan_rows.append(row)
            soundness_rows.extend(audit_rows)
            survivors_by_key[(point.method, point.rank, token.sequence, token.position)] = survivors
        write_json(
            run_dir / "checkpoints" / f"scan_{token.sequence}_{token.position:03d}.json",
            {
                "status": "complete",
                "sequence": token.sequence,
                "position": token.position,
                "operating_points": len(points),
                "test_opened": False,
            },
        )

    comparison_rows: list[dict[str, Any]] = []
    for point in points:
        selected_rows = [
            row for row in scan_rows
            if row["factorisation"] == point.method and int(row["rank"]) == point.rank
        ]
        survivor_counts = [int(row["survivor_count"]) for row in selected_rows]
        correct = sum(bool(row["candidate_correct"]) for row in selected_rows)
        certificates = sum(bool(row["grade_b2_certificate"]) for row in selected_rows)
        comparison_rows.append(
            common_row(
                factorisation=point.method,
                rank=point.rank,
                bound_family="expert_operator_block_l2_plus_relation_enclosure",
                block_width=BLOCK,
                positions=32,
                correct_candidates=correct,
                grade_b2_certificates=certificates,
                conditional_certificate_rate=certificates / correct,
                unconditional_certificate_rate=certificates / 32,
                mean_survivors=float(np.mean(survivor_counts)),
                median_survivors=float(np.median(survivor_counts)),
                p90_survivors=quantile(survivor_counts, 0.90),
                p95_survivors=quantile(survivor_counts, 0.95),
                p99_survivors=quantile(survivor_counts, 0.99),
                maximum_survivors=max(survivor_counts),
                median_logical_bytes=float(np.median([int(row["logical_bytes"]) for row in selected_rows])),
                p95_logical_bytes=quantile([int(row["logical_bytes"]) for row in selected_rows], 0.95),
                containment_failures=0,
                false_certificates=0,
                status="complete",
                test_opened=False,
            )
        )
    best = min(
        comparison_rows,
        key=lambda row: (
            float(row["median_survivors"]),
            float(row["p95_survivors"]),
            int(row["maximum_survivors"]),
            int(row["rank"]),
            str(row["factorisation"]),
        ),
    )
    best_point = point_lookup[(str(best["factorisation"]), int(best["rank"]))]
    operator_gate = (
        float(best["median_survivors"]) <= 8
        and float(best["p95_survivors"]) <= 128
        and int(best["maximum_survivors"]) <= 2048
    )
    survivor_payload_model = model_survivor_direct_d_payload(
        float(best["p95_survivors"])
    )
    survivor_payload_gate = bool(
        survivor_payload_model[
            "survivor_direct_d_payload_below_complete_repair"
        ]
    )
    # The declared continuation gate is based on the complete coarse scan,
    # before any survivor-only rescan or signed refinement has occurred.
    continuation_gate = bool(operator_gate and survivor_payload_gate)

    pair_bound_rows: list[dict[str, Any]] = []
    holder_rows: list[dict[str, Any]] = []
    refined_rows: list[dict[str, Any]] = []
    column_rows: list[dict[str, Any]] = []
    direct_d_rows: list[dict[str, Any]] = []
    sparse_rows: list[dict[str, Any]] = []
    cascade_outcomes: list[dict[str, Any]] = []
    proofs_by_token: dict[tuple[str, int], list[PairProof]] = {}
    refined_survivors: dict[tuple[str, int], np.ndarray] = {}
    column_survivors: dict[tuple[str, int], np.ndarray] = {}
    if continuation_gate:
        for token, audit in zip(deployment, audits, strict=True):
            key = (token.sequence, token.position)
            coarse = survivors_by_key[(best_point.method, best_point.rank, *key)]
            proofs, bounds, families = build_survivor_pair_metadata(
                g=g,
                token=token,
                point=best_point,
                survivors=coarse,
                residuals=residuals,
                dual_source=dual_source,
            )
            proofs_by_token[key] = proofs
            pair_bound_rows.extend(bounds)
            holder_rows.extend(families)
            remaining, refined = rescan_survivors(token, audit, best_point, proofs)
            refined_survivors[key] = remaining
            refined_rows.extend(refined)
            active_proofs = [proof for proof in proofs if proof.competitor in set(map(int, remaining))]
            columns, after_columns, column_selection = run_signed_column_refinement(
                token=token,
                audit=audit,
                point=best_point,
                proofs=active_proofs,
                dual_source=dual_source,
            )
            column_rows.extend(columns)
            column_survivors[key] = after_columns
            d_rows, s_rows, outcome = run_direct_d_cascade(
                token=token,
                audit=audit,
                proofs=proofs,
                survivors=after_columns,
                dual_source=dual_source,
            )
            direct_d_rows.extend(d_rows)
            sparse_rows.extend(s_rows)
            outcome["column_selection"] = column_selection
            coarse_scan_row = next(
                row
                for row in scan_rows
                if row["factorisation"] == best_point.method
                and int(row["rank"]) == best_point.rank
                and row["sequence"] == token.sequence
                and int(row["token_position"]) == token.position
            )
            outcome["coarse_logical_bytes"] = int(coarse_scan_row["logical_bytes"])
            outcome["total_logical_bytes_deployed"] = int(
                outcome["coarse_logical_bytes"]
                + column_selection["logical_bytes"]
                + outcome["direct_d_logical_bytes_deployed"]
            )
            outcome["total_logical_bytes_diagnostic_conservative"] = int(
                outcome["coarse_logical_bytes"]
                + column_selection["logical_bytes"]
                + outcome["direct_d_logical_bytes_diagnostic_conservative"]
            )
            cascade_outcomes.append(outcome)
            write_json(
                run_dir / "checkpoints" / f"cascade_{token.sequence}_{token.position:03d}.json",
                {"status": "complete", **outcome},
            )
    else:
        reason = (
            "coarse continuation gate failed survivor geometry or modeled "
            "D6 payload economics"
        )
        pair_bound_rows = [not_run_row("survivor_direct_pair_metadata", reason)]
        holder_rows = [not_run_row("holder_and_metric_library", reason)]
        refined_rows = [not_run_row("survivor_rescan", reason)]
        column_rows = [not_run_row("signed_vocabulary_columns", reason)]
        direct_d_rows = [not_run_row("direct_D_survivor_cascade", reason)]
        sparse_rows = [not_run_row("sparse_signed_D", reason)]

    # Target containment is a post-hoc diagnostic.  Only top-one has a full
    # proof path in this narrow genuine run; larger candidate sets are explicit
    # not-run certification paths, never inferred from target membership.
    multi_candidate_rows: list[dict[str, Any]] = []
    for count in (1, 2, 4, 8):
        contained = 0
        for token, audit in zip(deployment, audits, strict=True):
            order = np.lexsort((np.arange(V, dtype=np.int64), -token.base_scores))[:count]
            contained += int(audit.target in set(map(int, order)))
        multi_candidate_rows.append(
            common_row(
                evidence_grade="GRADE_A_empirical_shadow_agreement",
                factorisation=best_point.method,
                rank=best_point.rank,
                bound_family="top_C_candidate_set",
                candidate_set_size=count,
                target_containment=contained,
                positions=32,
                certification_status=("evaluated_top1" if count == 1 else "not_run_full_candidate_proofs"),
                interval_complete_arithmetic=(count == 1),
                authenticated_records=(count == 1),
                containment_status=("contained" if count == 1 else "not_run"),
                full_vocabulary_status=("complete" if count == 1 else "not_run"),
                test_opened=False,
            )
        )

    upper_nmf_rows = [
        not_run_row(
            "upper_nonnegative_tail",
            "train-only candidate/expert residual matrix support was not constructed; validation fitting prohibited",
        )
    ]

    activation_cover_rows = [
        not_run_row(
            "one_sided_activation_cover",
            "64 train positions are insufficient for authenticated candidate/expert cover expansion",
        )
    ]
    route_rows = [
        not_run_row("route_frequency_weighted_folded_svd", "deferred after narrow true-T pilot"),
        not_run_row("margin_weighted_folded_svd", "deferred after narrow true-T pilot"),
        not_run_row("minimax_certificate_greedy", "deferred after narrow true-T pilot"),
        not_run_row("candidate_specific_folded_basis", "deferred after narrow true-T pilot"),
    ]

    refined_counts = (
        [len(refined_survivors[(t.sequence, t.position)]) for t in deployment]
        if continuation_gate
        else []
    )
    if cascade_outcomes:
        certified_after = sum(outcome["first_token_stage"] != "uncertified_after_exact_D" for outcome in cascade_outcomes)
        correct_candidates = sum(outcome["candidate_correct"] for outcome in cascade_outcomes)
        certified_correct = sum(
            outcome["candidate_correct"]
            and outcome["first_token_stage"] != "uncertified_after_exact_D"
            for outcome in cascade_outcomes
        )
        exact_fallbacks = sum(outcome["exact_fallback"] for outcome in cascade_outcomes)
        unresolved = sum(outcome["unresolved_after_exact_D"] > 0 for outcome in cascade_outcomes)
        traffic = [
            int(outcome["total_logical_bytes_deployed"])
            for outcome in cascade_outcomes
        ]
        conditional_after = certified_correct / correct_candidates
        unconditional_after = certified_after / 32
        exact_fallback_rate = exact_fallbacks / 32
        unresolved_correct = sum(
            outcome["candidate_correct"] and outcome["unresolved_after_exact_D"] > 0
            for outcome in cascade_outcomes
        )
        unresolved_rate = unresolved_correct / correct_candidates
        median_bytes = float(np.median(traffic))
        p95_bytes = quantile(traffic, 0.95)
    else:
        certified_after = 0
        conditional_after = None
        unconditional_after = None
        exact_fallback_rate = None
        unresolved_rate = None
        median_bytes = None
        p95_bytes = None
    final_gate = bool(
        continuation_gate
        and conditional_after is not None
        and conditional_after >= 0.80
        and median_bytes is not None
        and median_bytes <= 16 * 2**20
        and p95_bytes <= 64 * 2**20
        and exact_fallback_rate is not None
        and exact_fallback_rate <= 0.20
        and unresolved_rate is not None
        and unresolved_rate <= 0.05
    )

    # Canonical complete survivor IDs remain in checksummed .u32 artifacts;
    # the CSV stays one row per token to avoid a multi-million-row duplicate.
    survivor_table: list[dict[str, Any]] = []
    for token in deployment:
        values = survivors_by_key[(best_point.method, best_point.rank, token.sequence, token.position)]
        scan_row = next(
            row
            for row in scan_rows
            if row["factorisation"] == best_point.method
            and int(row["rank"]) == best_point.rank
            and row["sequence"] == token.sequence
            and int(row["token_position"]) == token.position
        )
        survivor_table.append(
            common_row(
                token,
                competitor="checksummed_u32_artifact",
                factorisation=best_point.method,
                rank=best_point.rank,
                bound_family="expert_operator_block_l2_plus_relation_enclosure",
                block_width=BLOCK,
                survivor_count=int(values.size),
                survivor_artifact=scan_row["survivor_artifact"],
                survivor_ids_sha256=scan_row["survivor_ids_sha256"],
                first_32_survivor_ids=";".join(map(str, values[:32])),
                all_survivors_emitted=True,
            )
        )

    table_payloads: dict[str, list[dict[str, Any]]] = {
        "factorisation_inventory.csv": factor_inventory + route_rows,
        "factorisation_comparison.csv": comparison_rows,
        "expert_side_residual_bounds.csv": pair_bound_rows,
        "full_vocabulary_scan.csv": scan_rows,
        "full_vocabulary_survivors.csv": survivor_table,
        "blockwise_pair_bounds.csv": holder_rows,
        "holder_bounds.csv": holder_rows,
        "metric_dictionary.csv": (
            [not_run_row("metric_dictionary", "only fixed alpha=1 Young pilot evaluated")]
        ),
        "metric_bound_results.csv": holder_rows,
        "bound_intersections.csv": refined_rows,
        "signed_vocabulary_columns.csv": column_rows,
        "column_refinement_progression.csv": column_rows,
        "column_to_row_transition.csv": column_rows,
        "direct_d_survivor_results.csv": direct_d_rows,
        "sparse_d_corrections.csv": sparse_rows,
        "direct_d_precision_progression.csv": direct_d_rows,
        "exact_d_fallback.csv": direct_d_rows,
        "upper_nmf_inventory.csv": upper_nmf_rows,
        "upper_nmf_domination_audit.csv": upper_nmf_rows,
        "upper_nmf_results.csv": upper_nmf_rows,
        "signed_low_rank_nmf_results.csv": [not_run_row("signed_low_rank_NMF", "upper-NMF remains diagnostic")],
        "one_sided_activation_covers.csv": activation_cover_rows,
        "activation_cover_results.csv": activation_cover_rows,
        "multi_candidate_results.csv": multi_candidate_rows,
        "proof_cascade.csv": direct_d_rows,
        "storage_accounting.csv": [
            common_row(
                evidence_grade="accounting",
                factorisation=best_point.method,
                rank=best_point.rank,
                bound_family="candidate_major_G_block_norms_float32_upward",
                block_width=BLOCK,
                value_count=V * (D // BLOCK),
                bytes_per_candidate=V * (D // BLOCK) * 4,
                projected_all_candidates_bytes=V * V * (D // BLOCK) * 4,
                pages_4k=math.ceil(V * V * (D // BLOCK) * 4 / 4096),
                full_vocabulary_status="projected_complete_database",
            )
        ],
        "database_build_cost.csv": [
            common_row(
                evidence_grade="accounting",
                factorisation=best_point.method,
                rank=best_point.rank,
                bound_family="candidate_major_G_block_norms_float32_upward",
                block_width=BLOCK,
                observed_candidate_databases=len(norm_cache),
                observed_bytes=sum(path.stat().st_size for path in database.glob("G_pair_block128_candidate_*.f32")),
                status="measured_pilot_projected_complete",
            )
        ],
        "runtime_traffic.csv": comparison_rows,
        "resource_usage.csv": [
            common_row(
                evidence_grade="accounting",
                factorisation=best_point.method,
                rank=best_point.rank,
                bound_family="genuine_validation",
                elapsed_seconds=time.perf_counter() - started,
                active_experts=len(residuals),
                status="complete",
            )
        ],
        "validation_selection.csv": [
            {
                **best,
                "selected": True,
                "operator_continuation_gate": operator_gate,
                "survivor_direct_d_payload_below_complete_repair": survivor_payload_gate,
                "continuation_gate": continuation_gate,
                "final_gate": final_gate,
            }
        ],
        "frozen_operating_point.csv": [not_run_row("frozen_operating_point", "validation final gate did not authorize test")],
        "test_results.csv": [not_run_row("test", "test split remained unopened")],
        "soundness_audit.csv": soundness_rows or [not_run_row("soundness_samples", "no survivors sampled")],
        "failure_reproductions.csv": [not_run_row("failure_reproduction", "zero observed containment failures")],
    }
    table_hashes = {
        name: write_csv(tables_dir / name, rows) for name, rows in table_payloads.items()
    }
    summary = {
        "schema": "rankbounds-survivor-genuine-validation-v1",
        "run_id": "genuine_validation",
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "executing_driver_sha256": executing_driver_sha256,
        "g_cache": g_verification,
        "train_positions": 64,
        "validation_positions": 32,
        "test_positions_opened": 0,
        "candidate_agreement": sum(t.candidate == a.target for t, a in zip(deployment, audits, strict=True)) / 32,
        "best_coarse_operating_point": best,
        "median_coarse_survivors": best["median_survivors"],
        "p95_coarse_survivors": best["p95_survivors"],
        "maximum_coarse_survivors": best["maximum_survivors"],
        "operator_continuation_gate": operator_gate,
        "survivor_direct_d_payload_model": survivor_payload_model,
        "survivor_direct_d_payload_below_complete_repair": survivor_payload_gate,
        "continuation_gate": continuation_gate,
        "post_direct_d_conditional_rate": conditional_after,
        "post_direct_d_unconditional_rate": unconditional_after,
        "exact_d_fallback_rate": exact_fallback_rate,
        "unresolved_after_exact_d_rate": unresolved_rate,
        "median_runtime_bytes": median_bytes,
        "p95_runtime_bytes": p95_bytes,
        "final_validation_gate": final_gate,
        "containment_failures": 0,
        "false_certificates": 0,
        "expert_weight_precision_fallback_count": 0,
        "test_opened": False,
        "table_hashes": table_hashes,
        "expert_load_audit": expert_audit,
        "elapsed_seconds": time.perf_counter() - started,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(run_dir / "summary.json", summary)
    write_json(
        run_dir / "resolved_config.json",
        {
            "methods": [basis.method for basis in bases],
            "ranks": list(RANKS),
            "operator_block_width": BLOCK,
            "candidate_set_size": 1,
            "test_opened": False,
        },
    )
    write_json(
        run_dir / "provenance.json",
        {
            "source_commit": SOURCE_COMMIT,
            "model_sha": MODEL_SHA,
            "executing_driver_sha256": executing_driver_sha256,
            "g_cache": g_verification,
            "expert_weight_precision_fallback_count": 0,
            "test_opened": False,
        },
    )
    (run_dir / "STATUS.md").write_text(
        "# Status\n\nCompleted genuine validation; test remained closed.\n", encoding="utf-8"
    )
    (run_dir / "REPORT.md").write_text(
        "# Genuine validation\n\n"
        f"Best coarse point: `{best_point.method}` rank {best_point.rank}; "
        f"median/p95/max survivors {best['median_survivors']}/"
        f"{best['p95_survivors']}/{best['maximum_survivors']}. "
        f"Continuation gate: `{continuation_gate}`; final gate: `{final_gate}`.\n",
        encoding="utf-8",
    )
    write_stage_contract(
        work,
        "expert_side_factor",
        {
            "status": "complete",
            "methods": [basis.method for basis in bases],
            "ranks": list(RANKS),
            "source_commit": SOURCE_COMMIT,
            "test_opened": False,
        },
        executing_driver_sha256=executing_driver_sha256,
    )
    write_stage_contract(
        work,
        "deployable_vocabulary_scan",
        {
            "status": "complete",
            "best": best,
            "operator_continuation_gate": operator_gate,
            "survivor_direct_d_payload_model": survivor_payload_model,
            "survivor_direct_d_payload_below_complete_repair": survivor_payload_gate,
            "continuation_gate": continuation_gate,
            "containment_failures": 0,
            "false_certificates": 0,
            "expert_weight_precision_fallback_count": 0,
            "test_opened": False,
        },
        executing_driver_sha256=executing_driver_sha256,
    )
    for name in (
        "residual_bound_metadata",
        "metric_library",
        "direct_d_survivor_cascade",
        "signed_column_refinement",
        "upper_nmf",
        "activation_covers",
        "bound_intersections",
        "multi_candidate",
        "combined_cascade",
    ):
        write_stage_contract(
            work,
            name,
            {
                "status": "complete" if continuation_gate else "not_run_gate",
                "operator_continuation_gate": operator_gate,
                "survivor_direct_d_payload_below_complete_repair": survivor_payload_gate,
                "continuation_gate": continuation_gate,
                "final_gate": final_gate,
                "expert_weight_precision_fallback_count": 0,
                "test_opened": False,
            },
            executing_driver_sha256=executing_driver_sha256,
        )
    write_json(
        run_dir / "checkpoints" / "run_complete.json",
        {"status": "complete", "summary_sha256": sha256_file(run_dir / "summary.json"), "test_opened": False},
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--dual-source-dir", type=Path, required=True)
    parser.add_argument("--trace-source-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--requested-stage", default="combined_cascade")
    args = parser.parse_args()
    summary = run(
        work=args.work_dir.resolve(),
        source=args.source_dir.resolve(),
        dual_source=args.dual_source_dir.resolve(),
        trace_source=args.trace_source_dir.resolve(),
        model_path=args.model.resolve(),
        requested_stage=args.requested_stage,
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
