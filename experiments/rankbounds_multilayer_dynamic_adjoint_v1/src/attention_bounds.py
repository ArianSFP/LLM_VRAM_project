"""Sound controlled attention bounds and explicit GDN capability blockers."""

from __future__ import annotations

import numpy as np

from .backward_affine import UnsupportedRigorousOperation


def softmax_box_interval(
    logits_lower: np.ndarray, logits_upper: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Coordinatewise softmax enclosure for an independent logit box."""

    low = np.asarray(logits_lower, dtype=np.float64)
    high = np.asarray(logits_upper, dtype=np.float64)
    if low.ndim != 1 or low.shape != high.shape or np.any(low > high):
        raise ValueError("invalid logit box")
    lower_probability = np.empty_like(low)
    upper_probability = np.empty_like(high)
    def reciprocal_exp_sum(differences: np.ndarray) -> float:
        maximum = max(0.0, float(np.max(differences)) if differences.size else 0.0)
        scaled = np.exp(-maximum) + float(np.sum(np.exp(differences - maximum)))
        log_denominator = maximum + float(np.log(scaled))
        return float(np.exp(-log_denominator))
    for index in range(low.size):
        # Express denominators as 1 + sum exp(other-self), avoiding overflow.
        lower_differences = np.delete(high, index) - low[index]
        upper_differences = np.delete(low, index) - high[index]
        lower_probability[index] = reciprocal_exp_sum(lower_differences)
        upper_probability[index] = reciprocal_exp_sum(upper_differences)
    return np.nextafter(lower_probability, -np.inf), np.nextafter(
        upper_probability, np.inf
    )


def interval_product(
    a_lower: np.ndarray,
    a_upper: np.ndarray,
    b_lower: np.ndarray,
    b_upper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.stack(
        (
            np.asarray(a_lower) * np.asarray(b_lower),
            np.asarray(a_lower) * np.asarray(b_upper),
            np.asarray(a_upper) * np.asarray(b_lower),
            np.asarray(a_upper) * np.asarray(b_upper),
        )
    ).astype(np.float64)
    return np.nextafter(np.min(values, axis=0), -np.inf), np.nextafter(
        np.max(values, axis=0), np.inf
    )


def attention_value_box(
    probability_lower: np.ndarray,
    probability_upper: np.ndarray,
    value_lower: np.ndarray,
    value_upper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Enclose ``sum_t p_t V_t`` without assuming probability independence."""

    p_low = np.asarray(probability_lower, dtype=np.float64)
    p_high = np.asarray(probability_upper, dtype=np.float64)
    v_low = np.asarray(value_lower, dtype=np.float64)
    v_high = np.asarray(value_upper, dtype=np.float64)
    if p_low.ndim != 1 or p_low.shape != p_high.shape:
        raise ValueError("invalid probability intervals")
    if v_low.ndim != 2 or v_low.shape != v_high.shape or v_low.shape[0] != p_low.size:
        raise ValueError("invalid value intervals")
    products_low = []
    products_high = []
    for token in range(p_low.size):
        low, high = interval_product(
            np.full(v_low.shape[1], p_low[token]),
            np.full(v_low.shape[1], p_high[token]),
            v_low[token],
            v_high[token],
        )
        products_low.append(low)
        products_high.append(high)
    return np.nextafter(np.sum(products_low, axis=0), -np.inf), np.nextafter(
        np.sum(products_high, axis=0), np.inf
    )


def require_captured_attention_graph(
    *, internal_qkv_captured: bool, operation_graph_authenticated: bool, gdn: bool
) -> None:
    """Fail closed when genuine suffix attention/GDN internals are absent."""

    if not internal_qkv_captured:
        raise UnsupportedRigorousOperation(
            "attention/GDN internal normalized input and Q/K/V states are not captured"
        )
    if not operation_graph_authenticated:
        raise UnsupportedRigorousOperation(
            "attention/GDN backend operation graph is not authenticated"
        )
    if gdn:
        raise UnsupportedRigorousOperation(
            "no certified GDN recurrence transformer is implemented"
        )
