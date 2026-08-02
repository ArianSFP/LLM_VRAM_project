"""Sound RMSNorm bounds for boxes and Euclidean balls."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hybrid_uncertainty import HybridUncertainty, upward


@dataclass(frozen=True)
class RMSNormDenominator:
    lower: float
    upper: float


def exact_rmsnorm(x: np.ndarray, gamma: np.ndarray, epsilon: float) -> np.ndarray:
    values = np.asarray(x, dtype=np.float64)
    weights = np.asarray(gamma, dtype=np.float64)
    if values.ndim != 1 or weights.shape != values.shape or epsilon <= 0.0:
        raise ValueError("invalid RMSNorm inputs")
    denominator = np.sqrt(np.mean(values * values) + epsilon)
    return weights * values / denominator


def denominator_interval(
    lower: np.ndarray, upper: np.ndarray, epsilon: float
) -> RMSNormDenominator:
    low = np.asarray(lower, dtype=np.float64)
    high = np.asarray(upper, dtype=np.float64)
    if low.ndim != 1 or low.shape != high.shape or np.any(low > high) or epsilon <= 0.0:
        raise ValueError("invalid RMSNorm interval")
    minimum_square = np.where(
        (low <= 0.0) & (high >= 0.0), 0.0, np.minimum(low * low, high * high)
    )
    maximum_square = np.maximum(low * low, high * high)
    denominator_low = float(
        np.nextafter(np.sqrt(np.sum(minimum_square) / low.size + epsilon), -np.inf)
    )
    denominator_high = float(
        np.nextafter(np.sqrt(np.sum(maximum_square) / low.size + epsilon), np.inf)
    )
    if denominator_low <= 0.0:
        # epsilon > 0 makes this impossible unless arithmetic is non-finite.
        raise ArithmeticError("RMSNorm denominator enclosure is not positive")
    return RMSNormDenominator(denominator_low, denominator_high)


def rmsnorm_box_interval(
    lower: np.ndarray, upper: np.ndarray, gamma: np.ndarray, epsilon: float
) -> tuple[np.ndarray, np.ndarray, RMSNormDenominator]:
    low = np.asarray(lower, dtype=np.float64)
    high = np.asarray(upper, dtype=np.float64)
    weights = np.asarray(gamma, dtype=np.float64)
    if weights.shape != low.shape:
        raise ValueError("gamma shape mismatch")
    denominator = denominator_interval(low, high, epsilon)
    numerator_candidates = np.stack((weights * low, weights * high), axis=0)
    numerator_low = np.min(numerator_candidates, axis=0)
    numerator_high = np.max(numerator_candidates, axis=0)
    candidates = np.stack(
        (
            numerator_low / denominator.lower,
            numerator_low / denominator.upper,
            numerator_high / denominator.lower,
            numerator_high / denominator.upper,
        ),
        axis=0,
    )
    return (
        np.nextafter(np.min(candidates, axis=0), -np.inf),
        np.nextafter(np.max(candidates, axis=0), np.inf),
        denominator,
    )


def rmsnorm_ball_bound(
    uncertainty: HybridUncertainty, gamma: np.ndarray, epsilon: float
) -> HybridUncertainty:
    """Mean-value L2 enclosure around the exact centre evaluation.

    The unweighted RMS normalization Jacobian has spectral norm no larger
    than ``1 / denominator``.  Along the input ball the Euclidean norm is at
    least ``max(||centre||-radius, 0)``.
    """

    weights = np.asarray(gamma, dtype=np.float64)
    if weights.ndim != 1 or weights.size != uncertainty.dimension or epsilon <= 0.0:
        raise ValueError("invalid RMSNorm ball inputs")
    input_radius = uncertainty.l2_radius()
    minimum_norm = max(float(np.linalg.norm(uncertainty.centre)) - input_radius, 0.0)
    denominator_low = float(
        np.nextafter(
            np.sqrt(minimum_norm * minimum_norm / uncertainty.dimension + epsilon),
            -np.inf,
        )
    )
    if denominator_low <= 0.0:
        raise ArithmeticError("nonpositive RMSNorm denominator bound")
    lipschitz = upward(float(np.max(np.abs(weights))) / denominator_low)
    output_radius = upward(lipschitz * input_radius)
    centre = exact_rmsnorm(uncertainty.centre, weights, epsilon)
    # The nonlinear image is enclosed as a pure L2 tail around f(centre).
    return HybridUncertainty(centre, np.empty((0, centre.size)), output_radius)

