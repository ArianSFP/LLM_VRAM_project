"""Signed low-rank centre plus an elementwise upper-factored absolute tail."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from upper_nonnegative_factor import (
    UpperNonnegativeFactor,
    audit_domination,
    build_upper_nonnegative_factor,
    evaluate_upper_factor,
)


def _matrix(value: object, *, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite matrix")
    return np.ascontiguousarray(array)


def _vector(value: object, *, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite vector")
    return np.ascontiguousarray(array)


def _up(value: object) -> np.ndarray:
    return np.nextafter(np.asarray(value, dtype=np.float64), np.inf)


def _down(value: object) -> np.ndarray:
    return np.nextafter(np.asarray(value, dtype=np.float64), -np.inf)


def _signed_matmul_interval(
    left: np.ndarray, right: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if left.shape[1] != right.shape[0]:
        raise ValueError("signed matrix product dimensions differ")
    lower = np.zeros((left.shape[0], right.shape[1]), dtype=np.float64)
    upper = np.zeros_like(lower)
    exact_zero = np.ones_like(lower, dtype=bool)
    for coordinate in range(left.shape[1]):
        left_column = left[:, coordinate, None]
        right_row = right[coordinate, None, :]
        product = left_column * right_row
        product_lower = _down(product)
        product_upper = _up(product)
        zero = (left_column == 0.0) | (right_row == 0.0)
        product_lower[zero] = 0.0
        product_upper[zero] = 0.0
        lower = _down(lower + product_lower)
        upper = _up(upper + product_upper)
        exact_zero &= zero
        lower[exact_zero] = 0.0
        upper[exact_zero] = 0.0
    return lower, upper


def _absolute_residual_upper(
    direct_rows: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
) -> np.ndarray:
    approximation_lower, approximation_upper = _signed_matmul_interval(left, right)
    lower_residual = _down(direct_rows - approximation_upper)
    upper_residual = _up(direct_rows - approximation_lower)
    return _up(np.maximum(np.abs(lower_residual), np.abs(upper_residual)))


@dataclass(frozen=True)
class SignedLowRankNonnegativeTail:
    direct_rows: np.ndarray
    left: np.ndarray
    right: np.ndarray
    absolute_residual_upper: np.ndarray
    tail_factor: UpperNonnegativeFactor

    def __post_init__(self) -> None:
        direct = _matrix(self.direct_rows, name="direct_rows")
        left = _matrix(self.left, name="left")
        right = _matrix(self.right, name="right")
        residual = _matrix(
            self.absolute_residual_upper, name="absolute_residual_upper"
        )
        if left.shape[1] != right.shape[0] or (left.shape[0], right.shape[1]) != direct.shape:
            raise ValueError("signed low-rank factors do not match direct rows")
        if residual.shape != direct.shape or np.any(residual < 0.0):
            raise ValueError("absolute signed-tail metadata is invalid")
        if self.tail_factor.target_shape != direct.shape:
            raise ValueError("upper-tail factor has the wrong shape")
        audit_domination(self.tail_factor, residual)
        object.__setattr__(self, "direct_rows", direct)
        object.__setattr__(self, "left", left)
        object.__setattr__(self, "right", right)
        object.__setattr__(self, "absolute_residual_upper", residual)


def build_signed_low_rank_tail(
    direct_rows: object,
    left: object,
    right: object,
    tail_p: object,
    tail_q: object,
    *,
    correction_mode: str = "sparse",
) -> SignedLowRankNonnegativeTail:
    direct = _matrix(direct_rows, name="direct_rows")
    signed_left = _matrix(left, name="left")
    signed_right = _matrix(right, name="right")
    if signed_left.shape[1] != signed_right.shape[0] or (
        signed_left.shape[0], signed_right.shape[1]
    ) != direct.shape:
        raise ValueError("signed low-rank factors do not match direct rows")
    residual_upper = _absolute_residual_upper(direct, signed_left, signed_right)
    tail = build_upper_nonnegative_factor(
        residual_upper, tail_p, tail_q, correction_mode=correction_mode
    )
    return SignedLowRankNonnegativeTail(
        direct, signed_left, signed_right, residual_upper, tail
    )


def _factor_centre_interval(
    left: np.ndarray,
    right: np.ndarray,
    activation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Outward evaluation of ``left @ (right @ activation)``."""

    # First-stage intervals, one dot per latent coordinate.
    z_lower = np.empty(right.shape[0], dtype=np.float64)
    z_upper = np.empty_like(z_lower)
    for latent in range(right.shape[0]):
        lo = np.float64(0.0)
        hi = np.float64(0.0)
        exact_zero_sum = True
        for coordinate in range(right.shape[1]):
            product = right[latent, coordinate] * activation[coordinate]
            exact_zero = right[latent, coordinate] == 0.0 or activation[coordinate] == 0.0
            product_lo = 0.0 if exact_zero else float(_down(product))
            product_hi = 0.0 if exact_zero else float(_up(product))
            lo = _down(lo + product_lo)
            hi = _up(hi + product_hi)
            exact_zero_sum &= exact_zero
            if exact_zero_sum:
                lo = np.float64(0.0)
                hi = np.float64(0.0)
        z_lower[latent] = lo
        z_upper[latent] = hi
    lower = np.zeros(left.shape[0], dtype=np.float64)
    upper = np.zeros_like(lower)
    for latent in range(left.shape[1]):
        coefficient = left[:, latent]
        term_lower = np.where(
            coefficient >= 0.0,
            coefficient * z_lower[latent],
            coefficient * z_upper[latent],
        )
        term_upper = np.where(
            coefficient >= 0.0,
            coefficient * z_upper[latent],
            coefficient * z_lower[latent],
        )
        term_lower = _down(term_lower)
        term_upper = _up(term_upper)
        zero = coefficient == 0.0
        term_lower[zero] = 0.0
        term_upper[zero] = 0.0
        lower = _down(lower + term_lower)
        upper = _up(upper + term_upper)
    centre = left @ (right @ activation)
    return centre, lower, upper


@dataclass(frozen=True)
class SignedTailInterval:
    centre: np.ndarray
    radius: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    def contains(self, exact: object) -> np.ndarray:
        value = np.asarray(exact, dtype=np.float64)
        if value.shape != self.lower.shape:
            raise ValueError("exact values have the wrong shape")
        return (self.lower <= value) & (value <= self.upper)


def evaluate_signed_low_rank_tail(
    model: SignedLowRankNonnegativeTail,
    activation: object,
    *,
    base_margin: object | None = None,
) -> SignedTailInterval:
    x = _vector(activation, name="activation")
    if x.size != model.direct_rows.shape[1]:
        raise ValueError("signed-tail activation has the wrong width")
    if base_margin is None:
        base = np.zeros(model.direct_rows.shape[0], dtype=np.float64)
    else:
        base = _vector(base_margin, name="base_margin")
        if base.size != model.direct_rows.shape[0]:
            raise ValueError("base margin has the wrong row count")
    centre, centre_lower, centre_upper = _factor_centre_interval(
        model.left, model.right, x
    )
    tail = evaluate_upper_factor(
        model.tail_factor,
        np.abs(x),
        expected_target_sha256=model.tail_factor.target_sha256,
    )
    lower = _down(_down(base + centre_lower) - tail)
    upper = _up(_up(base + centre_upper) + tail)
    reported_centre = base + centre
    radius = _up(np.maximum(reported_centre - lower, upper - reported_centre))
    return SignedTailInterval(reported_centre, radius, lower, upper)


__all__ = [
    "SignedLowRankNonnegativeTail",
    "SignedTailInterval",
    "build_signed_low_rank_tail",
    "evaluate_signed_low_rank_tail",
]
