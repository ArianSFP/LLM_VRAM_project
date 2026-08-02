"""Controlled analytical vector-Jacobian products for the K=2 suffix.

These rules are exact derivatives of the explicitly stated small operations.
They are Grade-B controlled mathematics only.  They do not establish that an
authenticated layer-38 -> layer-39 backend graph has been captured or that a
nominal derivative remains valid over an uncertainty region.

Attention/GDN/SSM operations deliberately have no fallback Jacobian.  Their
exact replay semantics, recurrent-state edges, masks, fusion order, and
accumulation contract must be supplied before a VJP can be registered.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .interval_arithmetic import require_finite
from .swiglu_remainder import silu_prime_value, silu_value


CONTROLLED_GRADE_B = "GRADE_B_CONTROLLED_MATH_ONLY"
SUFFIX_LAYERS = (38, 39)
SUPPORTED_OPERATIONS = (
    "candidate_margin",
    "residual_add",
    "linear",
    "rmsnorm",
    "silu",
    "swiglu",
    "softmax",
    "routed_aggregation",
    "expert_local_moe",
)
UNSUPPORTED_GRAPH_OPERATIONS = (
    "attention",
    "gdn",
    "gdn_attention",
    "ssm",
    "ssm_recurrence",
    "recurrent_state_update",
)


class UnsupportedExactVJPOperation(RuntimeError):
    """Raised instead of silently substituting a nominal/guessed Jacobian."""


@dataclass(frozen=True)
class CandidateMarginVJP:
    margin: float
    logits_adjoint: np.ndarray
    evidence_grade: str = CONTROLLED_GRADE_B


@dataclass(frozen=True)
class LinearVJP:
    input_adjoint: np.ndarray
    weight_adjoint: np.ndarray
    bias_adjoint: np.ndarray | None
    evidence_grade: str = CONTROLLED_GRADE_B


@dataclass(frozen=True)
class RMSNormVJP:
    output: np.ndarray
    input_adjoint: np.ndarray
    weight_adjoint: np.ndarray
    inverse_rms: float
    evidence_grade: str = CONTROLLED_GRADE_B


@dataclass(frozen=True)
class SwiGLUVJP:
    output: np.ndarray
    gate_adjoint: np.ndarray
    up_adjoint: np.ndarray
    evidence_grade: str = CONTROLLED_GRADE_B


@dataclass(frozen=True)
class RoutedAggregationVJP:
    output: np.ndarray
    expert_output_adjoints: np.ndarray
    routing_weight_adjoint: np.ndarray
    evidence_grade: str = CONTROLLED_GRADE_B


@dataclass(frozen=True)
class ExpertLocalVJP:
    gate_output: np.ndarray
    up_output: np.ndarray
    swiglu_output: np.ndarray
    down_output: np.ndarray
    routed_output: np.ndarray
    routed_output_adjoint: np.ndarray
    down_output_adjoint: np.ndarray
    swiglu_adjoint: np.ndarray
    gate_output_adjoint: np.ndarray
    up_output_adjoint: np.ndarray
    input_adjoint: np.ndarray
    gate_weight_adjoint: np.ndarray
    up_weight_adjoint: np.ndarray
    down_weight_adjoint: np.ndarray
    routing_weight_adjoint: float
    evidence_grade: str = CONTROLLED_GRADE_B


@dataclass(frozen=True)
class BoundaryRole:
    layer: int
    boundary: str
    operation: str

    def validate(self) -> None:
        if isinstance(self.layer, bool) or not isinstance(self.layer, int):
            raise TypeError("boundary layer must be an integer")
        if self.layer not in SUFFIX_LAYERS:
            raise ValueError(f"controlled inventory only accepts layers {SUFFIX_LAYERS}")
        if not isinstance(self.boundary, str) or not self.boundary.strip():
            raise ValueError("boundary role name cannot be empty")
        _normalize_operation(self.operation)


@dataclass(frozen=True)
class VJPOperationInventoryEntry:
    operation: str
    exact_rule_available: bool
    evidence_grade: str
    boundary_roles: tuple[BoundaryRole, ...]
    blocked_reason: str | None


def _array(value: object, *, name: str, ndim: int | None = None) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if ndim is not None and result.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional")
    if result.size == 0:
        raise ValueError(f"{name} cannot be empty")
    require_finite(result, what=name)
    return result


def _vector(value: object, *, name: str) -> np.ndarray:
    return _array(value, name=name, ndim=1)


def _matrix(value: object, *, name: str) -> np.ndarray:
    return _array(value, name=name, ndim=2)


def _cotangent_like(value: object, reference: np.ndarray, *, name: str) -> np.ndarray:
    cotangent = np.asarray(value, dtype=np.float64)
    if cotangent.shape != reference.shape:
        raise ValueError(f"{name} shape {cotangent.shape} differs from output {reference.shape}")
    require_finite(cotangent, what=name)
    return cotangent


def _index(name: str, value: int, size: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if not 0 <= result < size:
        raise IndexError(f"{name} {result} is outside [0, {size})")
    return result


def candidate_margin_vjp(
    logits: object,
    candidate: int,
    competitor: int,
    *,
    cotangent: float = 1.0,
) -> CandidateMarginVJP:
    values = _vector(logits, name="logits")
    candidate_index = _index("candidate", candidate, values.size)
    competitor_index = _index("competitor", competitor, values.size)
    if candidate_index == competitor_index:
        raise ValueError("candidate and competitor must differ")
    scale = float(cotangent)
    if not np.isfinite(scale):
        raise ValueError("candidate-margin cotangent must be finite")
    adjoint = np.zeros_like(values)
    adjoint[candidate_index] = scale
    adjoint[competitor_index] = -scale
    margin = float(values[candidate_index] - values[competitor_index])
    if not np.isfinite(margin):
        raise FloatingPointError("candidate margin is not finite")
    return CandidateMarginVJP(margin=margin, logits_adjoint=adjoint)


def candidate_margin_hidden_vjp(
    output_weight: object,
    candidate: int,
    competitor: int,
    *,
    cotangent: float = 1.0,
) -> np.ndarray:
    """Direct final-head identity ``dm/dh = W[d] - W[j]``."""

    weight = _matrix(output_weight, name="output weight")
    candidate_index = _index("candidate", candidate, weight.shape[0])
    competitor_index = _index("competitor", competitor, weight.shape[0])
    if candidate_index == competitor_index:
        raise ValueError("candidate and competitor must differ")
    scale = float(cotangent)
    if not np.isfinite(scale):
        raise ValueError("candidate-margin cotangent must be finite")
    result = scale * (weight[candidate_index] - weight[competitor_index])
    require_finite(result, what="candidate-margin hidden adjoint")
    return result


def residual_add_vjp(
    left: object, right: object, output_cotangent: object
) -> tuple[np.ndarray, np.ndarray]:
    left_array = _array(left, name="residual-add left")
    right_array = _array(right, name="residual-add right")
    if left_array.shape != right_array.shape:
        raise ValueError("residual addition forbids implicit broadcasting")
    cotangent = _cotangent_like(output_cotangent, left_array, name="residual-add cotangent")
    return cotangent.copy(), cotangent.copy()


def linear_forward(
    input_value: object, weight: object, bias: object | None = None
) -> np.ndarray:
    x = _vector(input_value, name="linear input")
    matrix = _matrix(weight, name="linear weight")
    if matrix.shape[1] != x.size:
        raise ValueError("linear weight must have shape [output, input]")
    output = matrix @ x
    if bias is not None:
        bias_value = _vector(bias, name="linear bias")
        if bias_value.size != matrix.shape[0]:
            raise ValueError("linear bias dimension differs from output dimension")
        output = output + bias_value
    require_finite(output, what="linear output")
    return output


def linear_vjp(
    input_value: object,
    weight: object,
    output_cotangent: object,
    *,
    has_bias: bool = False,
) -> LinearVJP:
    x = _vector(input_value, name="linear input")
    matrix = _matrix(weight, name="linear weight")
    if matrix.shape[1] != x.size:
        raise ValueError("linear weight must have shape [output, input]")
    cotangent = _vector(output_cotangent, name="linear output cotangent")
    if cotangent.size != matrix.shape[0]:
        raise ValueError("linear cotangent dimension differs from output dimension")
    input_adjoint = matrix.T @ cotangent
    weight_adjoint = np.outer(cotangent, x)
    bias_adjoint = cotangent.copy() if has_bias else None
    require_finite(input_adjoint, weight_adjoint, what="linear VJP")
    return LinearVJP(input_adjoint, weight_adjoint, bias_adjoint)


def rmsnorm_forward(input_value: object, weight: object, *, epsilon: float) -> np.ndarray:
    x = _vector(input_value, name="RMSNorm input")
    gain = _vector(weight, name="RMSNorm weight")
    if gain.shape != x.shape:
        raise ValueError("RMSNorm weight must match the input")
    eps = float(epsilon)
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError("RMSNorm epsilon must be finite and strictly positive")
    denominator = float(np.sqrt(np.mean(x * x, dtype=np.float64) + eps))
    if not np.isfinite(denominator) or denominator <= 0.0:
        raise FloatingPointError("RMSNorm denominator is invalid")
    result = gain * x / denominator
    require_finite(result, what="RMSNorm output")
    return result


def rmsnorm_vjp(
    input_value: object,
    weight: object,
    output_cotangent: object,
    *,
    epsilon: float,
) -> RMSNormVJP:
    x = _vector(input_value, name="RMSNorm input")
    gain = _vector(weight, name="RMSNorm weight")
    if gain.shape != x.shape:
        raise ValueError("RMSNorm weight must match the input")
    cotangent = _vector(output_cotangent, name="RMSNorm output cotangent")
    if cotangent.shape != x.shape:
        raise ValueError("RMSNorm cotangent must match the input")
    output = rmsnorm_forward(x, gain, epsilon=epsilon)
    eps = float(epsilon)
    inverse_rms = float(1.0 / np.sqrt(np.mean(x * x, dtype=np.float64) + eps))
    weighted_cotangent = cotangent * gain
    contraction = float(weighted_cotangent @ x)
    input_adjoint = (
        weighted_cotangent * inverse_rms
        - x * contraction * (inverse_rms**3) / x.size
    )
    weight_adjoint = cotangent * x * inverse_rms
    require_finite(input_adjoint, weight_adjoint, what="RMSNorm VJP")
    return RMSNormVJP(
        output=output,
        input_adjoint=input_adjoint,
        weight_adjoint=weight_adjoint,
        inverse_rms=inverse_rms,
    )


def silu_vjp(input_value: object, output_cotangent: object) -> np.ndarray:
    x = _array(input_value, name="SiLU input")
    cotangent = _cotangent_like(output_cotangent, x, name="SiLU output cotangent")
    result = cotangent * silu_prime_value(x)
    require_finite(result, what="SiLU VJP")
    return result


def swiglu_forward(gate: object, up: object) -> np.ndarray:
    gate_value = _array(gate, name="SwiGLU gate")
    up_value = _array(up, name="SwiGLU up")
    if gate_value.shape != up_value.shape:
        raise ValueError("SwiGLU gate and up values must have identical shapes")
    result = silu_value(gate_value) * up_value
    require_finite(result, what="SwiGLU output")
    return result


def swiglu_vjp(
    gate: object, up: object, output_cotangent: object
) -> SwiGLUVJP:
    gate_value = _array(gate, name="SwiGLU gate")
    up_value = _array(up, name="SwiGLU up")
    if gate_value.shape != up_value.shape:
        raise ValueError("SwiGLU gate and up values must have identical shapes")
    cotangent = _cotangent_like(
        output_cotangent, gate_value, name="SwiGLU output cotangent"
    )
    output = swiglu_forward(gate_value, up_value)
    gate_adjoint = cotangent * up_value * silu_prime_value(gate_value)
    up_adjoint = cotangent * silu_value(gate_value)
    require_finite(gate_adjoint, up_adjoint, what="SwiGLU VJP")
    return SwiGLUVJP(output, gate_adjoint, up_adjoint)


def softmax_forward(logits: object) -> np.ndarray:
    values = _vector(logits, name="softmax logits")
    shifted = values - np.max(values)
    exponentials = np.exp(shifted)
    denominator = float(np.sum(exponentials, dtype=np.float64))
    if not np.isfinite(denominator) or denominator <= 0.0:
        raise FloatingPointError("softmax denominator is invalid")
    probabilities = exponentials / denominator
    require_finite(probabilities, what="softmax probabilities")
    return probabilities


def softmax_vjp(logits: object, output_cotangent: object) -> np.ndarray:
    probabilities = softmax_forward(logits)
    cotangent = _vector(output_cotangent, name="softmax output cotangent")
    if cotangent.shape != probabilities.shape:
        raise ValueError("softmax cotangent must match logits")
    result = probabilities * (cotangent - float(cotangent @ probabilities))
    require_finite(result, what="softmax VJP")
    return result


def routed_aggregation_forward(
    expert_outputs: object, routing_weights: object
) -> np.ndarray:
    outputs = _matrix(expert_outputs, name="selected expert outputs")
    weights = _vector(routing_weights, name="routing weights")
    if outputs.shape[0] != weights.size:
        raise ValueError("one routing weight is required per selected expert")
    result = weights @ outputs
    require_finite(result, what="routed aggregate")
    return result


def routed_aggregation_vjp(
    expert_outputs: object,
    routing_weights: object,
    output_cotangent: object,
) -> RoutedAggregationVJP:
    outputs = _matrix(expert_outputs, name="selected expert outputs")
    weights = _vector(routing_weights, name="routing weights")
    if outputs.shape[0] != weights.size:
        raise ValueError("one routing weight is required per selected expert")
    cotangent = _vector(output_cotangent, name="routed aggregate cotangent")
    if cotangent.size != outputs.shape[1]:
        raise ValueError("routed aggregate cotangent has the wrong hidden width")
    output = routed_aggregation_forward(outputs, weights)
    output_adjoints = weights[:, None] * cotangent[None, :]
    weight_adjoint = outputs @ cotangent
    require_finite(output_adjoints, weight_adjoint, what="routed aggregation VJP")
    return RoutedAggregationVJP(output, output_adjoints, weight_adjoint)


def expert_local_vjp(
    input_value: object,
    gate_weight: object,
    up_weight: object,
    down_weight: object,
    routing_weight: float,
    routed_output_cotangent: object,
) -> ExpertLocalVJP:
    """Exact local VJP for one fixed-route routed expert.

    The route set is fixed and ``routing_weight`` is treated as an explicit
    scalar input.  Router-logit and top-k derivatives are intentionally not
    hidden inside this operation.
    """

    x = _vector(input_value, name="expert input")
    gate_matrix = _matrix(gate_weight, name="gate weight")
    up_matrix = _matrix(up_weight, name="up weight")
    down_matrix = _matrix(down_weight, name="down weight")
    if gate_matrix.shape != up_matrix.shape or gate_matrix.shape[1] != x.size:
        raise ValueError("gate/up weights must share shape [intermediate, hidden]")
    if down_matrix.shape != (x.size, gate_matrix.shape[0]):
        raise ValueError("down weight must have shape [hidden, intermediate]")
    route = float(routing_weight)
    if not np.isfinite(route):
        raise ValueError("routing weight must be finite")
    cotangent = _vector(routed_output_cotangent, name="routed output cotangent")
    if cotangent.shape != x.shape:
        raise ValueError("routed output cotangent must match hidden width")

    gate_output = gate_matrix @ x
    up_output = up_matrix @ x
    swiglu_output = swiglu_forward(gate_output, up_output)
    down_output = down_matrix @ swiglu_output
    routed_output = route * down_output

    down_output_adjoint = route * cotangent
    swiglu_adjoint = down_matrix.T @ down_output_adjoint
    swiglu_local = swiglu_vjp(gate_output, up_output, swiglu_adjoint)
    gate_output_adjoint = swiglu_local.gate_adjoint
    up_output_adjoint = swiglu_local.up_adjoint
    input_adjoint = (
        gate_matrix.T @ gate_output_adjoint + up_matrix.T @ up_output_adjoint
    )
    gate_weight_adjoint = np.outer(gate_output_adjoint, x)
    up_weight_adjoint = np.outer(up_output_adjoint, x)
    down_weight_adjoint = np.outer(down_output_adjoint, swiglu_output)
    route_adjoint = float(cotangent @ down_output)
    require_finite(
        gate_output,
        up_output,
        swiglu_output,
        down_output,
        routed_output,
        down_output_adjoint,
        swiglu_adjoint,
        gate_output_adjoint,
        up_output_adjoint,
        input_adjoint,
        gate_weight_adjoint,
        up_weight_adjoint,
        down_weight_adjoint,
        what="expert-local VJP",
    )
    return ExpertLocalVJP(
        gate_output=gate_output,
        up_output=up_output,
        swiglu_output=swiglu_output,
        down_output=down_output,
        routed_output=routed_output,
        routed_output_adjoint=cotangent.copy(),
        down_output_adjoint=down_output_adjoint,
        swiglu_adjoint=swiglu_adjoint,
        gate_output_adjoint=gate_output_adjoint,
        up_output_adjoint=up_output_adjoint,
        input_adjoint=input_adjoint,
        gate_weight_adjoint=gate_weight_adjoint,
        up_weight_adjoint=up_weight_adjoint,
        down_weight_adjoint=down_weight_adjoint,
        routing_weight_adjoint=route_adjoint,
    )


def _normalize_operation(operation: str) -> str:
    if not isinstance(operation, str) or not operation.strip():
        raise ValueError("operation name cannot be empty")
    normalized = operation.strip().lower().replace("-", "_").replace("/", "_")
    known = set(SUPPORTED_OPERATIONS) | set(UNSUPPORTED_GRAPH_OPERATIONS)
    if normalized not in known:
        raise UnsupportedExactVJPOperation(
            f"no exact VJP is registered for operation {operation!r}"
        )
    return normalized


def build_vjp_inventory(
    boundary_roles: Iterable[BoundaryRole] = (),
) -> tuple[VJPOperationInventoryEntry, ...]:
    roles_by_operation: dict[str, list[BoundaryRole]] = {
        operation: [] for operation in SUPPORTED_OPERATIONS + UNSUPPORTED_GRAPH_OPERATIONS
    }
    for role in boundary_roles:
        if not isinstance(role, BoundaryRole):
            raise TypeError("boundary roles must be BoundaryRole instances")
        role.validate()
        roles_by_operation[_normalize_operation(role.operation)].append(role)
    result: list[VJPOperationInventoryEntry] = []
    for operation in SUPPORTED_OPERATIONS:
        result.append(
            VJPOperationInventoryEntry(
                operation=operation,
                exact_rule_available=True,
                evidence_grade=CONTROLLED_GRADE_B,
                boundary_roles=tuple(roles_by_operation[operation]),
                blocked_reason=None,
            )
        )
    reason = (
        "exact authenticated replay rule, recurrent-state edges, fusion semantics, "
        "and accumulation contract have not been supplied"
    )
    for operation in UNSUPPORTED_GRAPH_OPERATIONS:
        result.append(
            VJPOperationInventoryEntry(
                operation=operation,
                exact_rule_available=False,
                evidence_grade=CONTROLLED_GRADE_B,
                boundary_roles=tuple(roles_by_operation[operation]),
                blocked_reason=reason,
            )
        )
    return tuple(result)


def require_exact_vjp(operation: str) -> str:
    normalized = _normalize_operation(operation)
    if normalized in UNSUPPORTED_GRAPH_OPERATIONS:
        raise UnsupportedExactVJPOperation(
            f"{normalized} VJP is blocked: exact replay semantics and state edges are required; "
            "a nominal Jacobian will not be substituted"
        )
    return normalized


def unsupported_gdn_attention_vjp(
    operation: str, *, observed_operation_name: str | None = None
) -> None:
    normalized = _normalize_operation(operation)
    if normalized not in UNSUPPORTED_GRAPH_OPERATIONS:
        raise ValueError("this blocker is only for unsupported graph operations")
    observed = (
        f" (observed backend operation {observed_operation_name!r})"
        if observed_operation_name
        else ""
    )
    raise UnsupportedExactVJPOperation(
        f"{normalized}{observed} has no authenticated exact replay/VJP rule; "
        "refusing a nominal-Jacobian fallback"
    )


__all__ = [
    "BoundaryRole",
    "CONTROLLED_GRADE_B",
    "CandidateMarginVJP",
    "ExpertLocalVJP",
    "LinearVJP",
    "RMSNormVJP",
    "RoutedAggregationVJP",
    "SUPPORTED_OPERATIONS",
    "SUFFIX_LAYERS",
    "SwiGLUVJP",
    "UNSUPPORTED_GRAPH_OPERATIONS",
    "UnsupportedExactVJPOperation",
    "VJPOperationInventoryEntry",
    "build_vjp_inventory",
    "candidate_margin_hidden_vjp",
    "candidate_margin_vjp",
    "expert_local_vjp",
    "linear_forward",
    "linear_vjp",
    "require_exact_vjp",
    "residual_add_vjp",
    "rmsnorm_forward",
    "rmsnorm_vjp",
    "routed_aggregation_forward",
    "routed_aggregation_vjp",
    "silu_vjp",
    "softmax_forward",
    "softmax_vjp",
    "swiglu_forward",
    "swiglu_vjp",
    "unsupported_gdn_attention_vjp",
]
