"""Sound one-sided factors for candidate-major nonnegative norm matrices.

Direction finding is heuristic NMF.  Soundness does *not* depend on that fit:
we compute a lower enclosure of ``P @ Q``, form the positive violation against
the authenticated norm matrix, and encode that violation with sparse positive
entries plus an upper row-remainder maximum.  The deployed result is therefore
an upper bound even when NMF is poor.
"""

from __future__ import annotations

from dataclasses import dataclass
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np


class UpperFactorError(ValueError):
    pass


def _nonnegative_matrix(value: Any, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or result.size == 0:
        raise UpperFactorError(f"{name} must be a nonempty matrix")
    if np.any(~np.isfinite(result)) or np.any(result < 0.0):
        raise UpperFactorError(f"{name} must be finite and nonnegative")
    return result


def _gamma(terms: int) -> float:
    eps = np.finfo(np.float64).eps
    if terms * eps >= 1.0:
        raise UpperFactorError("dot product too long for binary64 gamma bound")
    return (terms * eps) / (1.0 - terms * eps)


def _dot_error_upper(centre: np.ndarray, terms: int) -> np.ndarray:
    """Conservative binary64 dot error including gradual underflow."""

    eta = float(np.nextafter(np.float64(0.0), np.float64(math.inf)))
    # One absolute guard for each product and accumulation rounding, plus a
    # final guard.  This supplements the usual gamma bound, which assumes no
    # underflow.
    underflow = float((2 * int(terms) + 1) * eta)
    return np.nextafter(_gamma(terms) * centre + underflow, math.inf)


def _nonnegative_sum_upper(*values: np.ndarray) -> np.ndarray:
    if not values:
        raise UpperFactorError("nonnegative sum requires at least one value")
    arrays = tuple(np.asarray(value, dtype=np.float64) for value in values)
    if any(value.shape != arrays[0].shape for value in arrays):
        raise UpperFactorError("nonnegative sum geometry mismatch")
    if any(np.any(~np.isfinite(value)) or np.any(value < 0.0) for value in arrays):
        raise UpperFactorError("nonnegative sum received invalid values")
    centre = np.sum(np.stack(arrays, axis=0), axis=0, dtype=np.float64)
    if np.any(~np.isfinite(centre)):
        raise UpperFactorError("nonnegative sum overflow")
    return np.nextafter(centre + _dot_error_upper(centre, len(arrays)), math.inf)


def nonnegative_matmul_interval(
    left: Any, right: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Binary64 centre/lower/upper for a nonnegative matrix product."""

    a = _nonnegative_matrix(left, "left")
    b = _nonnegative_matrix(right, "right")
    if a.shape[1] != b.shape[0]:
        raise UpperFactorError("matrix product geometry mismatch")
    centre = np.asarray(a @ b, dtype=np.float64)
    if np.any(~np.isfinite(centre)):
        raise UpperFactorError("factor product overflow")
    error = _dot_error_upper(centre, a.shape[1])
    lower = np.maximum(0.0, np.nextafter(centre - error, -math.inf))
    upper = np.nextafter(centre + error, math.inf)
    return centre, lower, upper


def nonnegative_matvec_upper(matrix: Any, vector: Any) -> np.ndarray:
    m = _nonnegative_matrix(matrix, "matrix")
    v = np.asarray(vector, dtype=np.float64)
    if v.shape != (m.shape[1],) or np.any(~np.isfinite(v)) or np.any(v < 0.0):
        raise UpperFactorError("query must be finite, nonnegative, and geometry-matched")
    centre = np.asarray(m @ v, dtype=np.float64)
    if np.any(~np.isfinite(centre)):
        raise UpperFactorError("factor query overflow")
    return np.nextafter(centre + _dot_error_upper(centre, m.shape[1]), math.inf)


@dataclass(frozen=True)
class NonnegativeCore:
    p: np.ndarray
    q: np.ndarray
    product_lower: np.ndarray
    product_upper: np.ndarray
    violation_upper: np.ndarray
    method: str
    iterations: int
    seed: int


@dataclass(frozen=True)
class UpperNormFactor:
    core: NonnegativeCore
    sparse_indices: np.ndarray
    sparse_values: np.ndarray
    row_remainder_max: np.ndarray
    reference_shape: tuple[int, int]


@dataclass(frozen=True)
class CompositeUpperNormFactor:
    first_core: NonnegativeCore
    residual_factor: UpperNormFactor
    reference_shape: tuple[int, int]


@dataclass(frozen=True)
class UpperFactorEvaluation:
    upper_radius: np.ndarray
    exact_reference_radius: np.ndarray
    inflation_ratio: np.ndarray
    containment_failures: int


def fit_nonnegative_directions(
    matrix: Any,
    rank: int,
    *,
    iterations: int = 40,
    seed: int = 20260730,
    row_weights: Any | None = None,
    method: str = "multiplicative_nmf",
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic nonnegative direction finding; not a proof by itself."""

    n = _nonnegative_matrix(matrix, "matrix")
    if isinstance(rank, bool) or int(rank) != rank or rank <= 0:
        raise UpperFactorError("rank must be a positive integer")
    rank = int(rank)
    if rank > min(n.shape):
        raise UpperFactorError("rank exceeds the smaller matrix dimension")
    if iterations < 0:
        raise UpperFactorError("iterations must be nonnegative")
    if method not in {"multiplicative_nmf", "rank_one", "identity"}:
        raise UpperFactorError("unknown factor direction method")
    if method == "identity":
        if rank != n.shape[1]:
            raise UpperFactorError("identity factor rank must equal feature count")
        return np.array(n, copy=True), np.eye(rank, dtype=np.float64)
    if method == "rank_one":
        if rank != 1:
            raise UpperFactorError("rank_one method requires rank one")
        q = np.maximum(np.mean(n, axis=0, keepdims=True), np.finfo(np.float64).tiny)
        denominator = float((q @ q.T).item())
        p = np.maximum((n @ q.T) / denominator, 0.0)
        return p, q

    if row_weights is None:
        weights = np.ones(n.shape[0], dtype=np.float64)
    else:
        weights = np.asarray(row_weights, dtype=np.float64)
        if weights.shape != (n.shape[0],) or np.any(~np.isfinite(weights)) or np.any(weights <= 0):
            raise UpperFactorError("row weights must be finite and strictly positive")
    root_weight = np.sqrt(weights)[:, None]
    target = n * root_weight
    rng = np.random.default_rng(int(seed))
    q = rng.random((rank, n.shape[1]), dtype=np.float64) + 0.1
    p = np.maximum(target @ q.T, 0.0)
    normalizer = np.sum(q * q, axis=1)
    p /= np.maximum(normalizer[None, :], np.finfo(np.float64).tiny)
    tiny = np.finfo(np.float64).tiny
    for _ in range(int(iterations)):
        numerator_p = target @ q.T
        denominator_p = p @ (q @ q.T)
        p *= numerator_p / np.maximum(denominator_p, tiny)
        numerator_q = p.T @ target
        denominator_q = (p.T @ p) @ q
        q *= numerator_q / np.maximum(denominator_q, tiny)
        # Fix scale deterministically to avoid drift/overflow.
        scale = np.maximum(np.linalg.norm(q, axis=1), tiny)
        q /= scale[:, None]
        p *= scale[None, :]
    p /= root_weight
    if np.any(~np.isfinite(p)) or np.any(~np.isfinite(q)):
        raise UpperFactorError("NMF direction finding produced non-finite factors")
    return np.maximum(p, 0.0), np.maximum(q, 0.0)


def fit_nonnegative_core(
    matrix: Any,
    rank: int,
    *,
    iterations: int = 40,
    seed: int = 20260730,
    row_weights: Any | None = None,
    method: str = "multiplicative_nmf",
) -> NonnegativeCore:
    reference = _nonnegative_matrix(matrix, "matrix")
    p, q = fit_nonnegative_directions(
        reference,
        rank,
        iterations=iterations,
        seed=seed,
        row_weights=row_weights,
        method=method,
    )
    _, product_lower, product_upper = nonnegative_matmul_interval(p, q)
    raw_violation = np.maximum(reference - product_lower, 0.0)
    violation = np.where(raw_violation > 0.0, np.nextafter(raw_violation, math.inf), 0.0)
    if np.any(product_lower + violation < reference):
        raise UpperFactorError("positive violation failed to repair lower factor product")
    return NonnegativeCore(
        p=p,
        q=q,
        product_lower=product_lower,
        product_upper=product_upper,
        violation_upper=violation,
        method=method,
        iterations=int(iterations),
        seed=int(seed),
    )


def _correction_envelope(
    violation: np.ndarray, sparse_corrections: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows, features = violation.shape
    if isinstance(sparse_corrections, bool) or int(sparse_corrections) != sparse_corrections:
        raise UpperFactorError("sparse correction count must be an integer")
    count = int(sparse_corrections)
    if count < 0 or count > features:
        raise UpperFactorError("sparse correction count outside feature range")
    if count == 0:
        indices = np.empty((rows, 0), dtype=np.int32)
        values = np.empty((rows, 0), dtype=np.float64)
        remainder = np.max(violation, axis=1)
        envelope = np.repeat(remainder[:, None], features, axis=1)
        return indices, values, remainder, envelope
    # Stable descending value, then ascending feature ID.
    order = np.argsort(-violation, axis=1, kind="stable")[:, :count]
    values = np.take_along_axis(violation, order, axis=1)
    selected = np.zeros_like(violation, dtype=np.bool_)
    np.put_along_axis(selected, order, True, axis=1)
    unselected = np.where(selected, 0.0, violation)
    remainder = np.max(unselected, axis=1) if count < features else np.zeros(rows)
    envelope = np.repeat(remainder[:, None], features, axis=1)
    np.put_along_axis(envelope, order, values, axis=1)
    return order.astype(np.int32), values, remainder, envelope


def complete_upper_factor(
    reference: Any, core: NonnegativeCore, *, sparse_corrections: int = 0
) -> UpperNormFactor:
    n = _nonnegative_matrix(reference, "reference")
    if core.product_lower.shape != n.shape or core.violation_upper.shape != n.shape:
        raise UpperFactorError("core/reference geometry mismatch")
    indices, values, remainder, envelope = _correction_envelope(
        core.violation_upper, sparse_corrections
    )
    if np.any(core.product_lower + envelope < n):
        raise UpperFactorError("sparse/remainder representation does not dominate reference")
    factor = UpperNormFactor(core, indices, values, remainder, n.shape)
    verify_elementwise_domination(n, factor)
    return factor


def build_upper_factor(
    matrix: Any,
    rank: int,
    *,
    sparse_corrections: int = 0,
    iterations: int = 40,
    seed: int = 20260730,
    row_weights: Any | None = None,
    method: str = "multiplicative_nmf",
) -> UpperNormFactor:
    reference = _nonnegative_matrix(matrix, "matrix")
    core = fit_nonnegative_core(
        reference,
        rank,
        iterations=iterations,
        seed=seed,
        row_weights=row_weights,
        method=method,
    )
    return complete_upper_factor(reference, core, sparse_corrections=sparse_corrections)


def correction_envelope(factor: UpperNormFactor) -> np.ndarray:
    rows, features = factor.reference_shape
    envelope = np.repeat(factor.row_remainder_max[:, None], features, axis=1)
    if factor.sparse_indices.shape[0] != rows:
        raise UpperFactorError("sparse correction row geometry mismatch")
    if factor.sparse_indices.shape != factor.sparse_values.shape:
        raise UpperFactorError("sparse correction payload geometry mismatch")
    if factor.sparse_indices.size:
        if np.any(factor.sparse_indices < 0) or np.any(factor.sparse_indices >= features):
            raise UpperFactorError("sparse feature index outside matrix")
        np.put_along_axis(envelope, factor.sparse_indices, factor.sparse_values, axis=1)
    return envelope


def verify_elementwise_domination(reference: Any, factor: UpperNormFactor) -> float:
    n = _nonnegative_matrix(reference, "reference")
    if n.shape != factor.reference_shape:
        raise UpperFactorError("factor/reference geometry mismatch")
    envelope = correction_envelope(factor)
    dominated = factor.core.product_lower + envelope
    deficit = n - dominated
    failures = int(np.count_nonzero(deficit > 0.0))
    if failures:
        index = tuple(int(i) for i in np.argwhere(deficit > 0.0)[0])
        raise UpperFactorError(f"elementwise domination failed at {index}")
    return float(np.max(dominated - n))


def upper_factor_radius(factor: UpperNormFactor, query: Any) -> np.ndarray:
    c = np.asarray(query, dtype=np.float64)
    rows, features = factor.reference_shape
    if c.shape != (features,) or np.any(~np.isfinite(c)) or np.any(c < 0.0):
        raise UpperFactorError("query geometry/value mismatch")
    qc = nonnegative_matvec_upper(factor.core.q, c)
    factor_part = nonnegative_matvec_upper(factor.core.p, qc)
    selected_part = np.zeros(rows, dtype=np.float64)
    selected_mask = np.zeros((rows, features), dtype=np.bool_)
    if factor.sparse_indices.size:
        selected_c = c[factor.sparse_indices]
        selected_centre = np.sum(factor.sparse_values * selected_c, axis=1)
        selected_part = np.nextafter(
            selected_centre
            + _dot_error_upper(selected_centre, factor.sparse_indices.shape[1]),
            math.inf,
        )
        np.put_along_axis(selected_mask, factor.sparse_indices, True, axis=1)
    unselected = (~selected_mask).astype(np.float64)
    remainder_centre = unselected @ c
    remainder_query = np.nextafter(
        remainder_centre
        + _dot_error_upper(remainder_centre, features),
        math.inf,
    )
    remainder_part = np.nextafter(factor.row_remainder_max * remainder_query, math.inf)
    return _nonnegative_sum_upper(factor_part, selected_part, remainder_part)


def evaluate_upper_factor(
    reference: Any, factor: UpperNormFactor, query: Any
) -> UpperFactorEvaluation:
    n = _nonnegative_matrix(reference, "reference")
    c = np.asarray(query, dtype=np.float64)
    exact_upper = nonnegative_matvec_upper(n, c)
    bound = upper_factor_radius(factor, c)
    failures = int(np.count_nonzero(bound < exact_upper))
    ratio = np.divide(
        bound,
        exact_upper,
        out=np.ones_like(bound),
        where=exact_upper > 0.0,
    )
    return UpperFactorEvaluation(bound, exact_upper, ratio, failures)


def factor_positive_residual_again(
    reference: Any,
    first_core: NonnegativeCore,
    second_rank: int,
    *,
    sparse_corrections: int = 0,
    iterations: int = 40,
    seed: int = 20260731,
) -> CompositeUpperNormFactor:
    """Fit a second sound upper factor to the first core's positive violation."""

    n = _nonnegative_matrix(reference, "reference")
    if first_core.product_lower.shape != n.shape:
        raise UpperFactorError("first core/reference geometry mismatch")
    residual = first_core.violation_upper
    second = build_upper_factor(
        residual,
        second_rank,
        sparse_corrections=sparse_corrections,
        iterations=iterations,
        seed=seed,
    )
    # The second factor dominates N - lower(first); hence their sum dominates N.
    second_envelope = correction_envelope(second)
    if np.any(first_core.product_lower + second.core.product_lower + second_envelope < n):
        raise UpperFactorError("second upper factor failed composite domination")
    return CompositeUpperNormFactor(first_core, second, n.shape)


def composite_upper_radius(factor: CompositeUpperNormFactor, query: Any) -> np.ndarray:
    c = np.asarray(query, dtype=np.float64)
    first_q = nonnegative_matvec_upper(factor.first_core.q, c)
    first = nonnegative_matvec_upper(factor.first_core.p, first_q)
    second = upper_factor_radius(factor.residual_factor, c)
    return _nonnegative_sum_upper(first, second)


def upper_factor_storage_bytes(factor: UpperNormFactor) -> int:
    return int(
        factor.core.p.nbytes
        + factor.core.q.nbytes
        + factor.sparse_indices.nbytes
        + factor.sparse_values.nbytes
        + factor.row_remainder_max.nbytes
    )


__all__ = [
    "CompositeUpperNormFactor",
    "NonnegativeCore",
    "UpperFactorError",
    "UpperFactorEvaluation",
    "UpperNormFactor",
    "build_upper_factor",
    "complete_upper_factor",
    "composite_upper_radius",
    "correction_envelope",
    "evaluate_upper_factor",
    "factor_positive_residual_again",
    "fit_nonnegative_core",
    "fit_nonnegative_directions",
    "nonnegative_matmul_interval",
    "nonnegative_matvec_upper",
    "upper_factor_radius",
    "upper_factor_storage_bytes",
    "verify_elementwise_domination",
]


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise UpperFactorError(f"refusing to write empty table {path.name}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_genuine_upper_factor_pilot(work_dir: Path, source_dir: Path) -> dict[str, object]:
    """Run a full-vocabulary static width-512 factor pilot for one candidate.

    This evaluates all 248,320 rows and eight selected-expert features from the
    authenticated Pilot-A FLOAT32_UPWARD norm streams.  In addition to a unit
    query diagnostic, the pilot reconstructs the runtime-positive query and
    base-margin interval from deployable values.  No target or test data is
    read.
    """

    started = time.perf_counter()
    source_database = source_dir / "databases" / "pilot_a"
    files = sorted(source_database.glob("candidate_*_expert_*_block_512.f32"))
    if len(files) != 8:
        raise UpperFactorError(f"expected eight width-512 streams, found {len(files)}")
    arrays = [np.memmap(path, dtype=np.float32, mode="r") for path in files]
    if any(array.shape != (248_320,) for array in arrays):
        raise UpperFactorError("source norm stream geometry mismatch")
    reference = np.column_stack(arrays).astype(np.float64, copy=False)
    if np.any(reference < 0.0) or np.any(~np.isfinite(reference)):
        raise UpperFactorError("source norm matrix is invalid")
    candidate = int(files[0].stem.split("_")[1])
    experts = [int(path.stem.split("_")[3]) for path in files]
    source_hashes = {str(path): _sha256(path) for path in files}
    run_dir = work_dir / "runs" / "upper_factor_pilot"
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)

    # Reconstruct the deployable Pilot-A query.  The loader returns deployment
    # and audit objects separately; the latter is deliberately discarded
    # without dereferencing any field.
    repo = work_dir.parents[1]
    source_src = str(source_dir / "src")
    if source_src not in sys.path:
        sys.path.insert(0, source_src)
    from blockwise_bounds import activation_block_l2_norms_upper
    from candidate_major_builder import nonnegative_product_upper
    from genuine_inputs import load_genuine_inputs
    from interval_dual_cache import open_folded_g
    from vocabulary_scan import base_margin_interval, scan_chunk

    g_path = (
        repo
        / "experiments"
        / "rankbounds_folded_mips_certificate_v1"
        / "databases"
        / "genuine_factor_validation"
        / "G_folded.f64"
    )
    g, g_auth = open_folded_g(g_path, verify_hash=False)
    if g_auth.sha256 != "b51a0e348b5a87bd1bbc9896f9583c92797193cdf92f7376043ee3299e0efc6e":
        raise UpperFactorError("folded G authentication differs")
    genuine = load_genuine_inputs(
        g=g,
        model_path=repo / "Qwen3.6-35B-A3B-Q8_0.gguf",
        trace_source=repo / "experiments" / "rankbounds_token_certification_v1",
        dual_source=repo / "experiments" / "rankbounds_signed_dual_atlas_v1",
        selection=(("instruction_val_01", 0),),
    )
    if len(genuine.deployment) != 1 or genuine.test_positions_opened != 0:
        raise UpperFactorError("deployment-only Pilot-A selection differs")
    deployment_tokens = tuple(genuine.deployment)
    del genuine
    token = deployment_tokens[0]
    if int(token.candidate) != candidate:
        raise UpperFactorError("runtime candidate differs from norm database")
    coefficient_by_expert: dict[int, float] = {}
    for slot, expert_raw in enumerate(token.selected_experts):
        expert = int(expert_raw)
        x_norm = activation_block_l2_norms_upper(
            token.activations[slot], 512, dtype=np.float64
        )[0]
        coefficient_by_expert[expert] = nonnegative_product_upper(
            abs(float(token.routing_weights[slot])), float(x_norm)
        )
    if set(coefficient_by_expert) != set(experts):
        raise UpperFactorError("runtime selected experts differ from norm matrix")
    deployment_query = np.asarray(
        [coefficient_by_expert[expert] for expert in experts], dtype=np.float64
    )
    base_centre, base_radius = base_margin_interval(
        token.base_scores, token.base_error, token.candidate
    )
    ids = np.arange(248_320, dtype=np.int64)
    raw_radius = nonnegative_matvec_upper(reference, deployment_query)
    raw_scan = scan_chunk(
        candidate=token.candidate,
        ids=ids,
        centre_margin=base_centre,
        base_radius=base_radius,
        correction_radius=raw_radius,
    )
    raw_survivors = set(map(int, raw_scan.survivor_ids))

    inventory_rows: list[dict[str, object]] = []
    domination_rows: list[dict[str, object]] = []
    result_rows: list[dict[str, object]] = []
    correction_rows: list[dict[str, object]] = []
    specifications = [
        (1, "rank_one", 0),
        (2, "multiplicative_nmf", 12),
        (4, "multiplicative_nmf", 12),
        (8, "identity", 0),
    ]
    unit_query = np.ones(8, dtype=np.float64)
    for rank, method, iterations in specifications:
        fit_started = time.perf_counter()
        core = fit_nonnegative_core(
            reference,
            rank,
            iterations=iterations,
            seed=20260730,
            method=method,
        )
        fit_seconds = time.perf_counter() - fit_started
        inventory_rows.append(
            {
                "run_id": "genuine_upper_factor_pilot",
                "source_commit": "2258680e8fe888429012ff5741b54bef45ef2144",
                "source_result_commit": "013917e61d733e1a2dbfd2603b1314a10a47d8a0",
                "model_sha": "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59",
                "trace_sha": "4062eeaad80eba104cb8c8482d194fd78de7237e28c616be9b6526cee8910844",
                "split": "validation_static_metadata",
                "sequence": "instruction_val_01",
                "token_position": 0,
                "candidate": candidate,
                "expert": "8_selected_features",
                "starting_width": 512,
                "current_width": 512,
                "action_path": "conditional_upper_factor_pilot",
                "norm_encoding": "source_FLOAT32_UPWARD_factor_FLOAT64",
                "page_layout": "candidate_route_factor_projection",
                "D_stage": "D0",
                "upper_factor_rank": rank,
                "evidence_grade": "GRADE_B_oracle_or_incomplete_geometry",
                "complete_vocabulary_status": "all_248320_rows",
                "containment_status": "pending_positive_correction",
                "test_opened_status": False,
                "direction_method": method,
                "iterations": iterations,
                "fit_seconds": fit_seconds,
                "p_shape": str(list(core.p.shape)),
                "q_shape": str(list(core.q.shape)),
                "positive_violation_entries": int(np.count_nonzero(core.violation_upper)),
                "positive_violation_max": float(np.max(core.violation_upper)),
            }
        )
        for sparse in (0, 2, 4, 8):
            factor = complete_upper_factor(reference, core, sparse_corrections=sparse)
            slack = verify_elementwise_domination(reference, factor)
            evaluation = evaluate_upper_factor(reference, factor, unit_query)
            deployment_evaluation = evaluate_upper_factor(
                reference, factor, deployment_query
            )
            if evaluation.containment_failures or deployment_evaluation.containment_failures:
                raise UpperFactorError("unit-query upper factor containment failed")
            factor_scan = scan_chunk(
                candidate=token.candidate,
                ids=ids,
                centre_margin=base_centre,
                base_radius=base_radius,
                correction_radius=deployment_evaluation.upper_radius,
            )
            factor_survivors = set(map(int, factor_scan.survivor_ids))
            missed_raw = raw_survivors - factor_survivors
            if missed_raw:
                raise UpperFactorError(
                    f"upper factor omitted {len(missed_raw)} raw-radius survivors"
                )
            in_memory_bytes = upper_factor_storage_bytes(factor)
            # Packed projection: FLOAT64 P/Q/remainder/values and one byte per
            # feature index (eight features fit in uint8).
            packed_bytes = int(
                core.p.nbytes
                + core.q.nbytes
                + factor.row_remainder_max.nbytes
                + factor.sparse_values.nbytes
                + factor.sparse_indices.size
            )
            factor_scan_bytes = int(
                core.p.nbytes
                + factor.row_remainder_max.nbytes
                + factor.sparse_values.nbytes
                + factor.sparse_indices.size
                + core.q.nbytes
            )
            ratio = evaluation.inflation_ratio
            common = {
                "run_id": "genuine_upper_factor_pilot",
                "source_commit": "2258680e8fe888429012ff5741b54bef45ef2144",
                "source_result_commit": "013917e61d733e1a2dbfd2603b1314a10a47d8a0",
                "model_sha": "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59",
                "trace_sha": "4062eeaad80eba104cb8c8482d194fd78de7237e28c616be9b6526cee8910844",
                "split": "validation",
                "sequence": "instruction_val_01",
                "token_position": 0,
                "candidate": candidate,
                "expert": "8_selected_features",
                "starting_width": 512,
                "current_width": 512,
                "action_path": "upper_factor_then_positive_correction",
                "norm_encoding": "source_FLOAT32_UPWARD_factor_FLOAT64",
                "page_layout": "candidate_route_factor_projection",
                "D_stage": "D0",
                "upper_factor_rank": rank,
                "evidence_grade": "GRADE_B2_deployable_continuous_full_vocabulary_certificate",
                "complete_vocabulary_status": "all_248320_rows",
                "containment_status": "contained",
                "test_opened_status": False,
                "direction_method": method,
                "sparse_corrections_per_row": sparse,
            }
            domination_rows.append(
                {
                    **common,
                    "elementwise_values_audited": int(reference.size),
                    "elementwise_domination_failures": 0,
                    "maximum_domination_slack": slack,
                    "unit_query_containment_failures": evaluation.containment_failures,
                    "deployment_query_containment_failures": deployment_evaluation.containment_failures,
                    "source_matrix_hashes": json.dumps(source_hashes, sort_keys=True),
                }
            )
            result_rows.append(
                {
                    **common,
                    "bound_inflation_p50_unit_query": float(np.quantile(ratio, 0.50)),
                    "bound_inflation_p95_unit_query": float(np.quantile(ratio, 0.95)),
                    "bound_inflation_p99_unit_query": float(np.quantile(ratio, 0.99)),
                    "bound_inflation_max_unit_query": float(np.max(ratio)),
                    "bound_inflation_p50_deployment_query": float(
                        np.quantile(deployment_evaluation.inflation_ratio, 0.50)
                    ),
                    "bound_inflation_p95_deployment_query": float(
                        np.quantile(deployment_evaluation.inflation_ratio, 0.95)
                    ),
                    "bound_inflation_p99_deployment_query": float(
                        np.quantile(deployment_evaluation.inflation_ratio, 0.99)
                    ),
                    "bound_inflation_max_deployment_query": float(
                        np.max(deployment_evaluation.inflation_ratio)
                    ),
                    "factor_scan_bytes_float64": factor_scan_bytes,
                    "packed_static_bytes_float64": packed_bytes,
                    "observed_in_memory_bytes": in_memory_bytes,
                    "raw_FLOAT32_UPWARD_matrix_bytes": int(reference.nbytes // 2),
                    "raw_compact_uint16_matrix_bytes": int(reference.size * 2),
                    "raw_norm_survivors": len(raw_survivors),
                    "survivors": len(factor_survivors),
                    "survivor_increase": len(factor_survivors) - len(raw_survivors),
                    "missed_raw_norm_survivors": 0,
                    "certificate_status": (
                        "coarse_certificate" if not factor_survivors else "sound_survivor_screen"
                    ),
                }
            )
            correction_rows.append(
                {
                    **common,
                    "sparse_index_values": int(factor.sparse_indices.size),
                    "sparse_value_bytes": int(factor.sparse_values.nbytes),
                    "packed_sparse_index_bytes": int(factor.sparse_indices.size),
                    "row_remainder_values": int(factor.row_remainder_max.size),
                    "row_remainder_max_p50": float(np.quantile(factor.row_remainder_max, 0.50)),
                    "row_remainder_max_p95": float(np.quantile(factor.row_remainder_max, 0.95)),
                    "row_remainder_max_max": float(np.max(factor.row_remainder_max)),
                }
            )

    # Explicitly record predeclared ranks that are not meaningful in this
    # eight-feature route-specific pilot; they remain candidates for a complete
    # 256-expert feature database.
    for rank in (16, 32, 64):
        inventory_rows.append(
            {
                "run_id": "genuine_upper_factor_pilot",
                "source_commit": "2258680e8fe888429012ff5741b54bef45ef2144",
                "source_result_commit": "013917e61d733e1a2dbfd2603b1314a10a47d8a0",
                "model_sha": "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59",
                "trace_sha": "4062eeaad80eba104cb8c8482d194fd78de7237e28c616be9b6526cee8910844",
                "split": "validation",
                "sequence": "instruction_val_01",
                "token_position": 0,
                "candidate": candidate,
                "expert": "8_selected_features",
                "starting_width": 512,
                "current_width": 512,
                "action_path": "conditional_upper_factor_pilot",
                "norm_encoding": "not_run",
                "page_layout": "candidate_route_factor_projection",
                "D_stage": "D0",
                "upper_factor_rank": rank,
                "evidence_grade": "GRADE_B_oracle_or_incomplete_geometry",
                "complete_vocabulary_status": "not_run_rank_exceeds_route_feature_dimension",
                "containment_status": "not_applicable",
                "test_opened_status": False,
                "direction_method": "not_run",
                "iterations": 0,
                "fit_seconds": 0,
            }
        )
    _write_csv(run_dir / "tables" / "upper_factor_inventory.csv", inventory_rows)
    _write_csv(run_dir / "tables" / "upper_factor_domination_audit.csv", domination_rows)
    _write_csv(run_dir / "tables" / "upper_factor_results.csv", result_rows)
    _write_csv(run_dir / "tables" / "upper_factor_corrections.csv", correction_rows)
    best = min(result_rows, key=lambda row: int(row["factor_scan_bytes_float64"]))
    summary: dict[str, object] = {
        "schema": "rankbounds-adaptive-genuine-upper-factor-pilot-v1",
        "status": "complete_deployable_one_token_pilot",
        "source_commit": "2258680e8fe888429012ff5741b54bef45ef2144",
        "source_result_commit": "013917e61d733e1a2dbfd2603b1314a10a47d8a0",
        "model_sha": "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59",
        "candidate": candidate,
        "experts": experts,
        "vocabulary_rows": 248_320,
        "features": 8,
        "trace_sha": token.trace_sha,
        "raw_norm_survivors": len(raw_survivors),
        "elementwise_values_audited": int(reference.size) * len(result_rows),
        "elementwise_domination_failures": 0,
        "best_by_float64_factor_scan_bytes": best,
        "raw_compact_uint16_matrix_bytes": int(reference.size * 2),
        "scientific_limitation": (
            "one genuine validation token only; no full-validation operating-point claim"
        ),
        "test_opened": False,
        "elapsed_seconds": time.perf_counter() - started,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_dir / "resolved_config.json").write_text(
        json.dumps(
            {
                "source_commit": "2258680e8fe888429012ff5741b54bef45ef2144",
                "source_result_commit": "013917e61d733e1a2dbfd2603b1314a10a47d8a0",
                "ranks": [1, 2, 4, 8],
                "sparse": [0, 2, 4, 8],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "provenance.json").write_text(
        json.dumps(
            {
                "source_commit": "2258680e8fe888429012ff5741b54bef45ef2144",
                "source_result_commit": "013917e61d733e1a2dbfd2603b1314a10a47d8a0",
                "source_hashes": source_hashes,
                "test_opened": False,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    status = (
        "Complete deployable one-token pilot: zero elementwise domination failures; "
        "full-validation selection is not claimed."
    )
    (run_dir / "STATUS.md").write_text(status + "\n", encoding="utf-8")
    (run_dir / "REPORT.md").write_text(
        "# One-sided upper-factor pilot\n\n"
        + status
        + " The available route-specific matrix has eight features; ranks above eight were not fabricated.\n",
        encoding="utf-8",
    )
    (run_dir / "checkpoints" / "complete.json").write_text(
        json.dumps({"status": "complete_deployable_one_token_pilot", "test_opened": False}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    return summary


def _main() -> int:
    parser = argparse.ArgumentParser(description="Run sound upper norm factor pilot")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run_genuine_upper_factor_pilot(args.work_dir.resolve(), args.source_dir.resolve()),
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
