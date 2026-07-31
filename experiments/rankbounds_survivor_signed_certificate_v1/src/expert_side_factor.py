"""True expert-side folded vocabulary factorisation.

The deployed path in this module accepts only the quantities available before
the final selected-expert down correction has been evaluated: ``G``, ``h0``,
the selected expert cores, routing weights, and captured down inputs.  In
particular, an exact aggregate hidden correction is never an input to a
deployed function.

For each selected expert the exact decoded-real operator is ``T_e = G R_e``.
Given an orthonormal vocabulary basis ``H`` we explicitly construct

``C_e = H.T T_e`` and ``E_e = T_e - H C_e``.

The SVD or basis construction is not a proof.  A proof is obtained only by
bounding the explicitly recomputed ``E_e`` rows.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Mapping, Sequence

import numpy as np


class DeploymentInputError(ValueError):
    """Raised when an unavailable oracle quantity reaches a deployed API."""


_FORBIDDEN_EXACT_KEYS = frozenset(
    {
        "full_hidden",
        "direct_full_hidden",
        "correction_hidden",
        "exact_correction_hidden",
        "exact_aggregate_correction",
        "aggregate_correction_hidden",
        "exact_runtime_correction",
        "exact_runtime_correction_vector",
        "exact_final_residual_correction",
        "final_residual_correction",
        "target_label",
        "target_labels",
        "target_logit",
        "target_logits",
        "target_token",
        "target_token_id",
    }
)


def _canonical_input_name(name: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def is_forbidden_deployment_input(name: object) -> bool:
    """Return whether *name* denotes unavailable or target-derived evidence."""

    key = _canonical_input_name(name)
    if key in _FORBIDDEN_EXACT_KEYS:
        return True
    if "full_hidden" in key or "correction_hidden" in key:
        return True
    if "target" in key and any(
        word in key for word in ("label", "logit", "token", "winner")
    ):
        return True
    if "exact" in key and any(
        phrase in key
        for phrase in (
            "aggregate_correction",
            "runtime_correction",
            "residual_correction",
        )
    ):
        return True
    return False


def guard_deployment_inputs(
    inputs: Mapping[str, object] | None = None, /, **named_inputs: object
) -> None:
    """Fail closed if a deployed call is offered an oracle quantity.

    The helper intentionally checks keys even when the associated value is
    ``None``: allowing a forbidden field conditionally makes it too easy for a
    future caller to wire an oracle into a Grade-B2 path accidentally.
    """

    supplied: dict[str, object] = {}
    if inputs is not None:
        supplied.update({str(key): value for key, value in inputs.items()})
    supplied.update(named_inputs)
    rejected = sorted(key for key in supplied if is_forbidden_deployment_input(key))
    if rejected:
        raise DeploymentInputError(
            "unavailable oracle/target input rejected from deployment path: "
            + ", ".join(rejected)
        )


def _finite_array(value: object, *, name: str, ndim: int) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != ndim:
        raise ValueError(f"{name} must have ndim={ndim}")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite binary64 values")
    return np.ascontiguousarray(result)


def orthogonality_defect(basis: object) -> float:
    h = _finite_array(basis, name="basis", ndim=2)
    if h.shape[1] == 0:
        return 0.0
    return float(np.linalg.norm(h.T @ h - np.eye(h.shape[1]), ord=2))


def folded_operator(head: object, down_residual: object) -> np.ndarray:
    """Compute the exact decoded-real folded operator ``T_e = G R_e``."""

    g = _finite_array(head, name="head", ndim=2)
    r = _finite_array(down_residual, name="down_residual", ndim=2)
    if g.shape[1] != r.shape[0]:
        raise ValueError("head and down_residual dimensions are incompatible")
    return np.ascontiguousarray(g @ r, dtype=np.float64)


def folded_family(head: object, down_residuals: Sequence[object]) -> tuple[np.ndarray, ...]:
    if not down_residuals:
        raise ValueError("at least one expert residual is required")
    return tuple(folded_operator(head, residual) for residual in down_residuals)


@dataclass(frozen=True)
class ExpertSideFactorisation:
    """Explicit true expert-side factorisation for a family of experts."""

    name: str
    basis: np.ndarray
    cores: tuple[np.ndarray, ...]
    residuals: tuple[np.ndarray, ...]
    orthogonality_defect: float

    @property
    def rank(self) -> int:
        return int(self.basis.shape[1])

    @property
    def vocabulary_rows(self) -> int:
        return int(self.basis.shape[0])

    @property
    def expert_count(self) -> int:
        return len(self.cores)

    @property
    def expert_width(self) -> int:
        return int(self.cores[0].shape[1]) if self.cores else 0


def factor_folded_operators(
    operators: Sequence[object],
    basis: object,
    *,
    name: str = "expert_side",
    orthogonality_tolerance: float = 1e-10,
) -> ExpertSideFactorisation:
    """Project exact folded operators and explicitly recompute every residual.

    Rank zero is a supported baseline: every core is empty and ``E_e=T_e``.
    For nonzero rank, ``H`` must be orthonormal within the declared tolerance;
    silently using ``H.T`` as a pseudoinverse for a nonorthogonal basis would
    change the stated deployment contract.
    """

    h = _finite_array(basis, name="basis", ndim=2)
    if not operators:
        raise ValueError("operators must be nonempty")
    if h.shape[1] > h.shape[0]:
        raise ValueError("factor rank cannot exceed vocabulary rows")
    defect = orthogonality_defect(h)
    if not np.isfinite(orthogonality_tolerance) or orthogonality_tolerance < 0:
        raise ValueError("orthogonality_tolerance must be finite and nonnegative")
    if defect > orthogonality_tolerance:
        raise ValueError(
            f"basis is not orthonormal: defect {defect:.6g} exceeds "
            f"{orthogonality_tolerance:.6g}"
        )

    cores: list[np.ndarray] = []
    explicit_residuals: list[np.ndarray] = []
    width: int | None = None
    for expert, value in enumerate(operators):
        operator = _finite_array(value, name=f"operators[{expert}]", ndim=2)
        if operator.shape[0] != h.shape[0]:
            raise ValueError("operator and basis vocabulary dimensions differ")
        if width is None:
            width = int(operator.shape[1])
        elif operator.shape[1] != width:
            raise ValueError("all folded operators must have the same input width")
        core = np.ascontiguousarray(h.T @ operator, dtype=np.float64)
        residual = np.ascontiguousarray(operator - h @ core, dtype=np.float64)
        cores.append(core)
        explicit_residuals.append(residual)
    return ExpertSideFactorisation(
        name=str(name),
        basis=h,
        cores=tuple(cores),
        residuals=tuple(explicit_residuals),
        orthogonality_defect=defect,
    )


def build_expert_side_factor(
    head: object,
    down_residuals: Sequence[object],
    basis: object,
    *,
    name: str = "expert_side",
    orthogonality_tolerance: float = 1e-10,
) -> ExpertSideFactorisation:
    """Fold ``G R_e`` first, then factor the true expert-side operators."""

    operators = folded_family(head, down_residuals)
    return factor_folded_operators(
        operators,
        basis,
        name=name,
        orthogonality_tolerance=orthogonality_tolerance,
    )


def runtime_factor_query(
    cores: Sequence[object],
    routing_weights: object,
    activations: object,
    **deployment_inputs: object,
) -> np.ndarray:
    """Compute the runtime-available query ``y=sum_e w_e C_e x_e``."""

    guard_deployment_inputs(deployment_inputs)
    if deployment_inputs:
        raise TypeError(
            "unexpected deployment inputs: " + ", ".join(sorted(deployment_inputs))
        )
    weights = _finite_array(routing_weights, name="routing_weights", ndim=1)
    x = _finite_array(activations, name="activations", ndim=2)
    if not cores or len(cores) != weights.size or x.shape[0] != weights.size:
        raise ValueError("expert counts for cores, weights, and activations differ")
    first = _finite_array(cores[0], name="cores[0]", ndim=2)
    rank, width = first.shape
    if x.shape[1] != width:
        raise ValueError("core and activation widths differ")
    y = np.zeros(rank, dtype=np.float64)
    for expert, value in enumerate(cores):
        core = _finite_array(value, name=f"cores[{expert}]", ndim=2)
        if core.shape != (rank, width):
            raise ValueError("core shapes differ")
        y += weights[expert] * (core @ x[expert])
    return np.ascontiguousarray(y)


def deployed_score_centres(
    head: object,
    base_hidden: object,
    factor: ExpertSideFactorisation,
    routing_weights: object,
    activations: object,
    **deployment_inputs: object,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``G h0 + H y`` and runtime query ``y``.

    Only factor cores participate in the runtime expert correction.  The
    explicit residual matrices remain proof metadata and are not contracted
    here.
    """

    guard_deployment_inputs(deployment_inputs)
    if deployment_inputs:
        raise TypeError(
            "unexpected deployment inputs: " + ", ".join(sorted(deployment_inputs))
        )
    g = _finite_array(head, name="head", ndim=2)
    h0 = _finite_array(base_hidden, name="base_hidden", ndim=1)
    if g.shape != (factor.vocabulary_rows, h0.size):
        raise ValueError("head/base_hidden/factor dimensions differ")
    y = runtime_factor_query(factor.cores, routing_weights, activations)
    centre = g @ h0 + factor.basis @ y
    return np.ascontiguousarray(centre, dtype=np.float64), y


def candidate_pair_centres(score_centres: object, candidate: int) -> np.ndarray:
    values = _finite_array(score_centres, name="score_centres", ndim=1)
    if not 0 <= int(candidate) < values.size:
        raise IndexError("candidate is outside the vocabulary")
    return np.ascontiguousarray(values[int(candidate)] - values, dtype=np.float64)


def audit_exact_residual_scores(
    residuals: Sequence[object], routing_weights: object, activations: object
) -> np.ndarray:
    """Post-hoc soundness-audit contraction of explicit ``E_e`` matrices.

    This deliberately audit-prefixed routine must not be wired into a
    deployment centre or radius.  It exists to test containment against the
    exact residual contribution on controlled and genuine validation data.
    """

    weights = _finite_array(routing_weights, name="routing_weights", ndim=1)
    x = _finite_array(activations, name="activations", ndim=2)
    if not residuals or len(residuals) != weights.size or x.shape[0] != weights.size:
        raise ValueError("expert counts differ")
    first = _finite_array(residuals[0], name="residuals[0]", ndim=2)
    rows, width = first.shape
    if x.shape[1] != width:
        raise ValueError("residual and activation widths differ")
    result = np.zeros(rows, dtype=np.float64)
    for expert, value in enumerate(residuals):
        residual = _finite_array(value, name=f"residuals[{expert}]", ndim=2)
        if residual.shape != (rows, width):
            raise ValueError("residual shapes differ")
        result += weights[expert] * (residual @ x[expert])
    return np.ascontiguousarray(result)


def audit_exact_folded_scores(
    head: object,
    base_hidden: object,
    down_residuals: Sequence[object],
    routing_weights: object,
    activations: object,
) -> np.ndarray:
    """Post-hoc reference scores from the exact expert-side folded family."""

    g = _finite_array(head, name="head", ndim=2)
    h0 = _finite_array(base_hidden, name="base_hidden", ndim=1)
    if g.shape[1] != h0.size:
        raise ValueError("head and base_hidden dimensions differ")
    operators = folded_family(g, down_residuals)
    weights = _finite_array(routing_weights, name="routing_weights", ndim=1)
    x = _finite_array(activations, name="activations", ndim=2)
    if len(operators) != weights.size or x.shape[0] != weights.size:
        raise ValueError("expert counts differ")
    correction = np.zeros(g.shape[0], dtype=np.float64)
    for expert, operator in enumerate(operators):
        if operator.shape[1] != x.shape[1]:
            raise ValueError("operator and activation widths differ")
        correction += weights[expert] * (operator @ x[expert])
    return np.ascontiguousarray(g @ h0 + correction, dtype=np.float64)


__all__ = [
    "DeploymentInputError",
    "ExpertSideFactorisation",
    "audit_exact_folded_scores",
    "audit_exact_residual_scores",
    "build_expert_side_factor",
    "candidate_pair_centres",
    "deployed_score_centres",
    "factor_folded_operators",
    "folded_family",
    "folded_operator",
    "guard_deployment_inputs",
    "is_forbidden_deployment_input",
    "orthogonality_defect",
    "runtime_factor_query",
]
