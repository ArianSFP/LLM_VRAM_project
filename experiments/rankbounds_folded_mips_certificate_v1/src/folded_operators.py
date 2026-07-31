"""Exact algebra for shared vocabulary-side folded factorisations.

This module is deliberately independent of the GGUF reader.  Its functions
operate on decoded real matrices and are used by both controlled tests and the
genuine out-of-core driver.  A factorisation never becomes sound because it was
constructed by SVD: soundness comes from explicitly bounding the residual of
the deployed ``H`` and cores.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


def _finite(name: str, value: np.ndarray, ndim: int | None = None) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must have ndim={ndim}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def lowest_id_argmax(scores: np.ndarray) -> int:
    """Return the first maximum, preserving the lowest-token-ID tie rule."""

    values = _finite("scores", scores, 1)
    if values.size == 0:
        raise ValueError("scores must be nonempty")
    return int(np.argmax(values))


def strict_margin_certifies(lower_margins: np.ndarray, candidate: int) -> bool:
    """A candidate certifies iff every other row has a strictly positive lower."""

    lower = _finite("lower_margins", lower_margins, 1)
    if not 0 <= int(candidate) < lower.size:
        raise IndexError("candidate outside vocabulary")
    mask = np.ones(lower.size, dtype=bool)
    mask[int(candidate)] = False
    return bool(np.all(lower[mask] > 0.0))


def exact_correction_scores(
    g: np.ndarray,
    residuals: Sequence[np.ndarray],
    routing_weights: np.ndarray,
    activations: np.ndarray,
) -> np.ndarray:
    """Return ``sum_e w_e G R_e x_e`` without materialising any ``T_e``."""

    head = _finite("g", g, 2)
    weights = _finite("routing_weights", routing_weights, 1)
    x = _finite("activations", activations, 2)
    if len(residuals) != weights.size or x.shape[0] != weights.size:
        raise ValueError("expert counts differ")
    if head.shape[1] == 0 or x.shape[1] == 0:
        raise ValueError("empty operator dimension")
    hidden = np.zeros(head.shape[1], dtype=np.float64)
    for slot, residual in enumerate(residuals):
        matrix = _finite(f"residuals[{slot}]", residual, 2)
        if matrix.shape != (head.shape[1], x.shape[1]):
            raise ValueError("residual shape differs from G/x")
        hidden += weights[slot] * (matrix @ x[slot])
    return np.asarray(head @ hidden, dtype=np.float64)


def correction_only_scores(
    g: np.ndarray,
    h0: np.ndarray,
    h: np.ndarray,
    cores: Sequence[np.ndarray],
    routing_weights: np.ndarray,
    activations: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact-base approximate scores and the explicit score residual."""

    head = _finite("g", g, 2)
    base_hidden = _finite("h0", h0, 1)
    basis = _finite("h", h, 2)
    weights = _finite("routing_weights", routing_weights, 1)
    x = _finite("activations", activations, 2)
    if head.shape[0] != basis.shape[0] or head.shape[1] != base_hidden.size:
        raise ValueError("G/H/h0 dimensions differ")
    if len(cores) != weights.size or x.shape[0] != weights.size:
        raise ValueError("expert counts differ")
    y = np.zeros(basis.shape[1], dtype=np.float64)
    for slot, core in enumerate(cores):
        c = _finite(f"cores[{slot}]", core, 2)
        if c.shape != (basis.shape[1], x.shape[1]):
            raise ValueError("core shape differs from H/x")
        y += weights[slot] * (c @ x[slot])
    centre = np.asarray(head @ base_hidden + basis @ y, dtype=np.float64)
    return centre, y


def joint_scores(h: np.ndarray, y_full: np.ndarray) -> np.ndarray:
    basis = _finite("h", h, 2)
    query = _finite("y_full", y_full, 1)
    if basis.shape[1] != query.size:
        raise ValueError("H/query dimensions differ")
    return np.asarray(basis @ query, dtype=np.float64)


def pair_margins(scores: np.ndarray, candidate: int) -> np.ndarray:
    values = _finite("scores", scores, 1)
    if not 0 <= int(candidate) < values.size:
        raise IndexError("candidate outside vocabulary")
    return np.asarray(values[int(candidate)] - values, dtype=np.float64)


@dataclass(frozen=True)
class SharedFactorisation:
    """Deployed shared vocabulary basis and operator cores."""

    name: str
    h: np.ndarray
    cores: tuple[np.ndarray, ...]

    def __post_init__(self) -> None:
        basis = _finite("h", self.h, 2)
        if basis.shape[1] == 0:
            raise ValueError("factor rank must be positive")
        for index, core in enumerate(self.cores):
            c = _finite(f"cores[{index}]", core, 2)
            if c.shape[0] != basis.shape[1]:
                raise ValueError("core rank differs from H")

    @property
    def rank(self) -> int:
        return int(np.asarray(self.h).shape[1])

    def orthogonality_defect(self) -> float:
        basis = np.asarray(self.h, dtype=np.float64)
        eye = np.eye(basis.shape[1], dtype=np.float64)
        return float(np.linalg.norm(basis.T @ basis - eye, ord=2))


def explicit_residual(operator: np.ndarray, h: np.ndarray, core: np.ndarray) -> np.ndarray:
    a = _finite("operator", operator, 2)
    basis = _finite("h", h, 2)
    c = _finite("core", core, 2)
    if a.shape != (basis.shape[0], c.shape[1]) or basis.shape[1] != c.shape[0]:
        raise ValueError("operator/H/core dimensions differ")
    return np.asarray(a - basis @ c, dtype=np.float64)


def factor_operator(operator: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project an operator onto an orthonormal ``H`` and recompute residual."""

    a = _finite("operator", operator, 2)
    basis = _finite("h", h, 2)
    if a.shape[0] != basis.shape[0]:
        raise ValueError("operator/H vocabulary dimensions differ")
    core = np.asarray(basis.T @ a, dtype=np.float64)
    return core, explicit_residual(a, basis, core)


def folded_family(g: np.ndarray, residuals: Iterable[np.ndarray]) -> tuple[np.ndarray, ...]:
    head = _finite("g", g, 2)
    family: list[np.ndarray] = []
    for index, residual in enumerate(residuals):
        r = _finite(f"residual[{index}]", residual, 2)
        if r.shape[0] != head.shape[1]:
            raise ValueError("G/R dimensions differ")
        family.append(np.asarray(head @ r, dtype=np.float64))
    return tuple(family)

