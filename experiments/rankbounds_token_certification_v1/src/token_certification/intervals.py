"""Outward-rounded Level-3 RMSNorm and whole-vocabulary certificate helpers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol

import numpy as np

from rankbounds_nvme.bounds import (
    FLOAT64_EPS,
    gamma as fp_gamma,
    nonnegative_matvec_upper,
    nonnegative_product_upper,
    nonnegative_sum_upper,
    row_norm_upper,
    vector_norm_upper,
)


def _down(value: np.ndarray | float) -> np.ndarray:
    return np.nextafter(np.asarray(value, dtype=np.float64), -np.inf)


def _up(value: np.ndarray | float) -> np.ndarray:
    return np.nextafter(np.asarray(value, dtype=np.float64), np.inf)


def _positive_up(value: np.ndarray | float) -> np.ndarray:
    a = np.asarray(value, dtype=np.float64)
    if np.any(a < 0) or np.any(np.isnan(a)):
        raise ValueError("a nonnegative finite-or-infinite value is required")
    return np.where(a == 0.0, 0.0, _up(a))


def _sum_lower_nonnegative(values: np.ndarray) -> float:
    """A conservative lower bound for a nonnegative float64 reduction.

    The normal-number part follows the standard ``gamma_n`` model.  An
    absolute subnormal allowance is subtracted as well.  Returning zero is
    always permitted and is used when the computed reduction is too small.
    """

    a = np.asarray(values, dtype=np.float64).reshape(-1)
    if np.any(a < 0) or not np.all(np.isfinite(a)):
        raise ValueError("lower-bound reduction inputs must be finite/nonnegative")
    if a.size == 0 or np.all(a == 0):
        return 0.0
    computed = float(np.sum(a, dtype=np.float64))
    allowance = float(a.size + 1) * float(np.nextafter(0.0, 1.0))
    denominator = float(_up(1.0 + fp_gamma(a.size + 1)))
    lower = max((computed - allowance) / denominator, 0.0)
    return float(max(_down(lower), 0.0))


def vector_norm_lower(vector: np.ndarray) -> float:
    """Lower-bound the exact Euclidean norm of stored float64 coordinates."""

    x = np.asarray(vector, dtype=np.float64)
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("vector_norm_lower expects one finite vector")
    if x.size == 0 or np.all(x == 0):
        return 0.0
    # Scale first to avoid overflow.  Division and squaring are covered by a
    # deliberately generous gamma factor below.
    scale = float(np.max(np.abs(x)))
    normalized = x / scale
    computed = float(np.dot(normalized, normalized))
    operations = 3 * x.size + 4
    denominator = float(_up(1.0 + fp_gamma(operations)))
    allowance = float(operations) * float(np.nextafter(0.0, 1.0))
    square_lower = max((computed - allowance) / denominator, 0.0)
    root_lower = float(max(_down(math.sqrt(square_lower)), 0.0))
    return float(max(_down(root_lower * scale), 0.0))


@dataclass(frozen=True)
class CoordinateInterval:
    lower: np.ndarray
    upper: np.ndarray

    def __post_init__(self) -> None:
        lower = np.asarray(self.lower, dtype=np.float64)
        upper = np.asarray(self.upper, dtype=np.float64)
        if lower.shape != upper.shape:
            raise ValueError("interval endpoint shapes differ")
        if np.any(np.isnan(lower)) or np.any(np.isnan(upper)):
            raise ValueError("interval endpoints may not be NaN")
        if np.any(lower > upper):
            raise ValueError("interval lower endpoint exceeds upper endpoint")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    @classmethod
    def symmetric(
        cls, centre: np.ndarray, radius: np.ndarray | float
    ) -> "CoordinateInterval":
        c = np.asarray(centre, dtype=np.float64)
        r = np.broadcast_to(np.asarray(radius, dtype=np.float64), c.shape)
        if np.any(r < 0) or not np.all(np.isfinite(c)) or not np.all(np.isfinite(r)):
            raise ValueError("centre/radius must be finite and radius nonnegative")
        lower = np.where(r == 0, c, _down(c - r))
        upper = np.where(r == 0, c, _up(c + r))
        return cls(lower, upper)

    def contains(self, value: np.ndarray) -> bool:
        x = np.asarray(value, dtype=np.float64)
        return x.shape == self.lower.shape and bool(
            np.all((x >= self.lower) & (x <= self.upper))
        )

    def radius_about(self, centre: np.ndarray) -> np.ndarray:
        c = np.asarray(centre, dtype=np.float64)
        if c.shape != self.lower.shape:
            raise ValueError("centre has incompatible shape")
        if np.any(c < self.lower) or np.any(c > self.upper):
            raise ValueError("centre is outside interval")
        return _positive_up(np.maximum(c - self.lower, self.upper - c))


@dataclass(frozen=True)
class RMSNormL2Result:
    centre: np.ndarray
    radius: float
    denominator_centre: float
    denominator_lower: float
    lipschitz_upper: float
    input_radius: float
    arithmetic_radius: float
    backend_radius: float


def rmsnorm(
    hidden: np.ndarray, gamma: np.ndarray, epsilon: float
) -> np.ndarray:
    h = np.asarray(hidden, dtype=np.float64)
    g = np.asarray(gamma, dtype=np.float64)
    if h.ndim != 1 or g.shape != h.shape:
        raise ValueError("hidden and gamma must be equal-shaped vectors")
    if epsilon <= 0 or not math.isfinite(epsilon):
        raise ValueError("RMSNorm epsilon must be finite and positive")
    denominator = math.sqrt(float(np.dot(h, h)) / h.size + epsilon)
    return g * h / denominator


def rmsnorm_l2_bound(
    hidden_centre: np.ndarray,
    hidden_radius: float,
    gamma: np.ndarray,
    epsilon: float,
    *,
    arithmetic_radius: float = 0.0,
    backend_radius: float = 0.0,
) -> RMSNormL2Result:
    """Propagate an L2 ball through ``gamma*h/rms(h)``.

    For ``s(h)=sqrt(||h||^2/d+epsilon)``, the unweighted Jacobian has
    tangential eigenvalue ``1/s`` and radial eigenvalue ``epsilon/s^3``.
    The latter is no larger than ``1/s``.  Every point in the input ball has
    ``||h|| >= max(||h_hat||-E, 0)``, hence the stated Lipschitz bound is valid
    on the complete ball, not merely at the nominal trajectory.
    """

    h = np.asarray(hidden_centre, dtype=np.float64)
    g = np.asarray(gamma, dtype=np.float64)
    if h.ndim != 1 or g.shape != h.shape or h.size == 0:
        raise ValueError("hidden/gamma must be nonempty equal-shaped vectors")
    if not np.all(np.isfinite(h)) or not np.all(np.isfinite(g)):
        raise ValueError("hidden/gamma must be finite")
    values = (hidden_radius, arithmetic_radius, backend_radius)
    if any(value < 0 or not math.isfinite(value) for value in values):
        raise ValueError("RMSNorm radii must be finite and nonnegative")
    if epsilon <= 0 or not math.isfinite(epsilon):
        raise ValueError("RMSNorm epsilon must be finite and positive")

    norm_lower = vector_norm_lower(h)
    radial_lower = float(max(_down(norm_lower - hidden_radius), 0.0))
    radial_square_lower = float(max(_down(radial_lower * radial_lower), 0.0))
    mean_square_lower = float(max(_down(radial_square_lower / h.size), 0.0))
    denominator_square_lower = float(
        max(_down(mean_square_lower + epsilon), 0.0)
    )
    denominator_lower = float(
        max(_down(math.sqrt(denominator_square_lower)), 0.0)
    )
    if denominator_lower <= 0:
        # epsilon > 0 makes this mathematically unreachable unless float64
        # cannot represent the configured epsilon.
        raise ValueError("RMSNorm denominator lower bound is not positive")

    gamma_inf = float(np.max(np.abs(g)))
    lipschitz = (
        0.0
        if gamma_inf == 0
        else float(_up(gamma_inf / denominator_lower))
    )
    propagated = float(
        nonnegative_product_upper(lipschitz, hidden_radius)
    )
    total = float(
        nonnegative_sum_upper(propagated, arithmetic_radius, backend_radius)
    )
    denominator_centre = math.sqrt(float(np.dot(h, h)) / h.size + epsilon)
    centre = g * h / denominator_centre
    return RMSNormL2Result(
        centre=centre,
        radius=total,
        denominator_centre=denominator_centre,
        denominator_lower=denominator_lower,
        lipschitz_upper=lipschitz,
        input_radius=float(hidden_radius),
        arithmetic_radius=float(arithmetic_radius),
        backend_radius=float(backend_radius),
    )


def _interval_product(
    a_lower: np.ndarray,
    a_upper: np.ndarray,
    b_lower: np.ndarray,
    b_upper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    products = np.stack(
        (
            a_lower * b_lower,
            a_lower * b_upper,
            a_upper * b_lower,
            a_upper * b_upper,
        ),
        axis=0,
    )
    return _down(np.min(products, axis=0)), _up(np.max(products, axis=0))


def rmsnorm_coordinate_interval(
    hidden: CoordinateInterval,
    gamma: np.ndarray,
    epsilon: float,
    *,
    arithmetic_radius: np.ndarray | float = 0.0,
    backend_radius: np.ndarray | float = 0.0,
) -> CoordinateInterval:
    """Sound box propagation through the actual multiplicative RMSNorm form."""

    lower = hidden.lower
    upper = hidden.upper
    g = np.asarray(gamma, dtype=np.float64)
    if lower.ndim != 1 or g.shape != lower.shape:
        raise ValueError("hidden/gamma must be equal-shaped vectors")
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
        raise ValueError("RMSNorm interval must be finite")
    if not np.all(np.isfinite(g)):
        raise ValueError("RMSNorm gamma must be finite")
    if epsilon <= 0 or not math.isfinite(epsilon):
        raise ValueError("RMSNorm epsilon must be finite and positive")

    crosses_zero = (lower <= 0) & (upper >= 0)
    minimum_abs = np.where(
        crosses_zero, 0.0, np.minimum(np.abs(lower), np.abs(upper))
    )
    maximum_abs = np.maximum(np.abs(lower), np.abs(upper))
    minimum_squares = np.where(
        minimum_abs == 0, 0.0, np.maximum(_down(minimum_abs**2), 0.0)
    )
    maximum_squares = _positive_up(maximum_abs**2)
    sum_min = _sum_lower_nonnegative(minimum_squares)
    sum_max = float(
        nonnegative_sum_upper(
            *[float(value) for value in maximum_squares]
        )
    )
    mean_min = float(max(_down(sum_min / lower.size), 0.0))
    mean_max = float(_up(sum_max / lower.size))
    denominator_min = float(
        max(_down(math.sqrt(max(_down(mean_min + epsilon), 0.0))), 0.0)
    )
    denominator_max = float(
        _up(math.sqrt(float(_up(mean_max + epsilon))))
    )
    if denominator_min <= 0:
        raise ValueError("RMSNorm denominator lower bound is not positive")

    inverse_lower = float(max(_down(1.0 / denominator_max), 0.0))
    inverse_upper = float(_up(1.0 / denominator_min))
    ratio_lower, ratio_upper = _interval_product(
        lower,
        upper,
        np.full(lower.shape, inverse_lower),
        np.full(lower.shape, inverse_upper),
    )
    result_lower, result_upper = _interval_product(
        ratio_lower, ratio_upper, g, g
    )
    arithmetic = np.broadcast_to(
        np.asarray(arithmetic_radius, dtype=np.float64), lower.shape
    )
    backend = np.broadcast_to(
        np.asarray(backend_radius, dtype=np.float64), lower.shape
    )
    if (
        np.any(arithmetic < 0)
        or np.any(backend < 0)
        or not np.all(np.isfinite(arithmetic))
        or not np.all(np.isfinite(backend))
    ):
        raise ValueError("coordinate arithmetic/backend radii are invalid")
    total = nonnegative_sum_upper(arithmetic, backend)
    return CoordinateInterval(
        np.where(total == 0, result_lower, _down(result_lower - total)),
        np.where(total == 0, result_upper, _up(result_upper + total)),
    )


class RowMatrix(Protocol):
    @property
    def shape(self) -> tuple[int, int]: ...

    def rows(self, start: int, stop: int) -> np.ndarray: ...


class ArrayRows:
    def __init__(self, matrix: np.ndarray):
        value = np.asarray(matrix)
        if value.ndim != 2:
            raise ValueError("row matrix must be two-dimensional")
        self._matrix = value

    @property
    def shape(self) -> tuple[int, int]:
        return self._matrix.shape

    def rows(self, start: int, stop: int) -> np.ndarray:
        return np.asarray(self._matrix[start:stop], dtype=np.float64)


def as_row_matrix(value: RowMatrix | np.ndarray) -> RowMatrix:
    return ArrayRows(value) if isinstance(value, np.ndarray) else value


def streamed_matvec(
    matrix: RowMatrix | np.ndarray,
    vector: np.ndarray,
    *,
    chunk_rows: int = 4096,
) -> np.ndarray:
    rows = as_row_matrix(matrix)
    x = np.asarray(vector, dtype=np.float64)
    if rows.shape[1] != x.size:
        raise ValueError("matrix/vector dimensions differ")
    specialized = getattr(rows, "matvec", None)
    if specialized is not None:
        return np.asarray(
            specialized(x, chunk_rows=chunk_rows), dtype=np.float64
        )
    result = np.empty(rows.shape[0], dtype=np.float64)
    for start in range(0, rows.shape[0], chunk_rows):
        stop = min(start + chunk_rows, rows.shape[0])
        result[start:stop] = rows.rows(start, stop) @ x
    return result


def streamed_row_norms(
    matrix: RowMatrix | np.ndarray, *, chunk_rows: int = 4096
) -> np.ndarray:
    rows = as_row_matrix(matrix)
    specialized = getattr(rows, "row_norms", None)
    if specialized is not None:
        return np.asarray(
            specialized(chunk_rows=chunk_rows), dtype=np.float64
        )
    result = np.empty(rows.shape[0], dtype=np.float64)
    for start in range(0, rows.shape[0], chunk_rows):
        stop = min(start + chunk_rows, rows.shape[0])
        chunk = rows.rows(start, stop)
        result[start:stop] = row_norm_upper(chunk)
    return result


def greedy_argmax(logits: np.ndarray) -> int:
    values = np.asarray(logits)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("logits must be one nonempty vector")
    if not np.all(np.isfinite(values)):
        raise ValueError("greedy logits must be finite")
    # np.argmax returns the first (lowest token id) exact maximum, matching the
    # documented stable first-index tie convention used by this experiment.
    return int(np.argmax(values))


def _top_competitors(logits: np.ndarray, candidate: int, count: int) -> np.ndarray:
    ids = np.arange(logits.size, dtype=np.int64)
    order = np.lexsort((ids, -np.asarray(logits, dtype=np.float64)))
    competitors = order[order != candidate]
    return competitors[: min(count, competitors.size)]


def _contiguous_runs(indices: np.ndarray, maximum: int) -> list[np.ndarray]:
    ids = np.asarray(indices, dtype=np.int64)
    if ids.size == 0:
        return []
    runs: list[np.ndarray] = []
    start = 0
    for position in range(1, ids.size + 1):
        boundary = (
            position == ids.size
            or ids[position] != ids[position - 1] + 1
            or position - start >= maximum
        )
        if boundary:
            runs.append(ids[start:position])
            start = position
    return runs


@dataclass(frozen=True)
class VocabularyCertificate:
    candidate: int
    certified: bool
    certificate_slack: float
    worst_competitor: int
    worst_bound: float
    worst_shadow_margin: float
    competitor_k: int
    initial_tight_count: int
    expanded_tight_count: int
    coarse_tail_blocked_initially: bool
    final_worst_in_initial_tight_set: bool
    pairwise_bounds: np.ndarray
    shadow_margins: np.ndarray


def _certificate_result(
    *,
    candidate: int,
    logits: np.ndarray,
    bounds: np.ndarray,
    initial_tight: np.ndarray,
    expanded_count: int,
    coarse_blocked: bool,
    competitor_k: int,
) -> VocabularyCertificate:
    margins = np.asarray(logits[candidate] - logits, dtype=np.float64)
    lower = _down(margins - bounds)
    lower[candidate] = np.inf
    worst = int(np.argmin(lower))
    slack = float(lower[worst])
    initial_set = set(map(int, initial_tight))
    return VocabularyCertificate(
        candidate=candidate,
        certified=bool(slack > 0.0),
        certificate_slack=slack,
        worst_competitor=worst,
        worst_bound=float(bounds[worst]),
        worst_shadow_margin=float(margins[worst]),
        competitor_k=int(competitor_k),
        initial_tight_count=int(initial_tight.size),
        expanded_tight_count=int(expanded_count),
        coarse_tail_blocked_initially=bool(coarse_blocked),
        final_worst_in_initial_tight_set=worst in initial_set,
        pairwise_bounds=bounds,
        shadow_margins=margins,
    )


def certify_vocabulary_l2(
    shadow_logits: np.ndarray,
    unembedding: RowMatrix | np.ndarray,
    normalized_radius: float,
    *,
    competitor_k: int,
    row_norms: np.ndarray | None = None,
    margin_arithmetic_envelope: np.ndarray | float = 0.0,
    chunk_rows: int = 4096,
) -> VocabularyCertificate:
    """Cover every vocabulary row with tight pairwise or coarse L2 bounds."""

    logits = np.asarray(shadow_logits, dtype=np.float64)
    rows = as_row_matrix(unembedding)
    if logits.shape != (rows.shape[0],):
        raise ValueError("logits/vocabulary size mismatch")
    if normalized_radius < 0 or not math.isfinite(normalized_radius):
        raise ValueError("normalized radius must be finite/nonnegative")
    if competitor_k < 0:
        raise ValueError("competitor K must be nonnegative")
    candidate = greedy_argmax(logits)
    tight = _top_competitors(logits, candidate, competitor_k)
    norms = (
        streamed_row_norms(rows, chunk_rows=chunk_rows)
        if row_norms is None
        else np.asarray(row_norms, dtype=np.float64)
    )
    if norms.shape != (rows.shape[0],) or np.any(norms < 0):
        raise ValueError("unembedding row norms are invalid")
    candidate_row = rows.rows(candidate, candidate + 1)[0]
    candidate_norm = float(norms[candidate])
    coarse = nonnegative_product_upper(
        nonnegative_sum_upper(candidate_norm, norms), normalized_radius
    )
    envelope = np.broadcast_to(
        np.asarray(margin_arithmetic_envelope, dtype=np.float64), logits.shape
    )
    if np.any(envelope < 0) or not np.all(np.isfinite(envelope)):
        raise ValueError("margin arithmetic envelope is invalid")
    bounds = nonnegative_sum_upper(coarse, envelope)
    margins = logits[candidate] - logits
    initial_mask = np.zeros(logits.size, dtype=bool)
    initial_mask[tight] = True
    tail_mask = ~initial_mask
    tail_mask[candidate] = False
    coarse_blockers = np.flatnonzero(
        tail_mask & (_down(margins - bounds) <= 0.0)
    )
    pairwise_indices = np.unique(np.concatenate((tight, coarse_blockers)))
    for ids in _contiguous_runs(pairwise_indices, chunk_rows):
        difference = candidate_row[np.newaxis, :] - rows.rows(
            int(ids[0]), int(ids[-1]) + 1
        )
        pair_norm = row_norm_upper(difference)
        bounds[ids] = nonnegative_sum_upper(
            nonnegative_product_upper(pair_norm, normalized_radius),
            envelope[ids],
        )
    bounds[candidate] = 0.0
    return _certificate_result(
        candidate=candidate,
        logits=logits,
        bounds=np.asarray(bounds, dtype=np.float64),
        initial_tight=tight,
        expanded_count=int(max(pairwise_indices.size - tight.size, 0)),
        coarse_blocked=bool(coarse_blockers.size),
        competitor_k=competitor_k,
    )


def certify_vocabulary_coordinate(
    normalized_centre: np.ndarray,
    normalized_interval: CoordinateInterval,
    unembedding: RowMatrix | np.ndarray,
    *,
    competitor_k: int,
    shadow_logits: np.ndarray | None = None,
    row_norms: np.ndarray | None = None,
    margin_arithmetic_envelope: np.ndarray | float = 0.0,
    chunk_rows: int = 4096,
) -> VocabularyCertificate:
    """Whole-vocabulary certificate with tight box bounds and an L2 tail."""

    centre = np.asarray(normalized_centre, dtype=np.float64)
    rows = as_row_matrix(unembedding)
    if centre.shape != (rows.shape[1],):
        raise ValueError("normalized centre has incompatible width")
    if not normalized_interval.contains(centre):
        raise ValueError("normalized centre is outside propagated interval")
    logits = (
        streamed_matvec(rows, centre, chunk_rows=chunk_rows)
        if shadow_logits is None
        else np.asarray(shadow_logits, dtype=np.float64)
    )
    if logits.shape != (rows.shape[0],):
        raise ValueError("shadow logits have incompatible vocabulary size")
    candidate = greedy_argmax(logits)
    tight = _top_competitors(logits, candidate, competitor_k)
    coordinate_radius = normalized_interval.radius_about(centre)
    l2_radius = vector_norm_upper(coordinate_radius)
    norms = (
        streamed_row_norms(rows, chunk_rows=chunk_rows)
        if row_norms is None
        else np.asarray(row_norms, dtype=np.float64)
    )
    if norms.shape != (rows.shape[0],):
        raise ValueError("unembedding row norms have incompatible size")
    candidate_row = rows.rows(candidate, candidate + 1)[0]
    coarse = nonnegative_product_upper(
        nonnegative_sum_upper(float(norms[candidate]), norms), l2_radius
    )
    envelope = np.broadcast_to(
        np.asarray(margin_arithmetic_envelope, dtype=np.float64), logits.shape
    )
    if np.any(envelope < 0) or not np.all(np.isfinite(envelope)):
        raise ValueError("margin arithmetic envelope is invalid")
    bounds = nonnegative_sum_upper(coarse, envelope)
    margins = logits[candidate] - logits
    initial_mask = np.zeros(logits.size, dtype=bool)
    initial_mask[tight] = True
    tail_mask = ~initial_mask
    tail_mask[candidate] = False
    coarse_blockers = np.flatnonzero(
        tail_mask & (_down(margins - bounds) <= 0.0)
    )
    pairwise_indices = np.unique(np.concatenate((tight, coarse_blockers)))
    for ids in _contiguous_runs(pairwise_indices, chunk_rows):
        difference = (
            candidate_row[np.newaxis, :]
            - rows.rows(int(ids[0]), int(ids[-1]) + 1)
        )
        # A box error delta_i in [-r_i,+r_i] gives the exact support-function
        # bound sum_i |difference_i| r_i.
        pair_bounds = nonnegative_matvec_upper(
            np.abs(difference), coordinate_radius
        )
        bounds[ids] = nonnegative_sum_upper(
            pair_bounds, envelope[ids]
        )
    bounds[candidate] = 0.0
    return _certificate_result(
        candidate=candidate,
        logits=logits,
        bounds=np.asarray(bounds, dtype=np.float64),
        initial_tight=tight,
        expanded_count=int(max(pairwise_indices.size - tight.size, 0)),
        coarse_blocked=bool(coarse_blockers.size),
        competitor_k=competitor_k,
    )
