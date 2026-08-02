"""SHA-bound suffix-only nominal VJPs for the authenticated layer-39 graph.

This module deliberately starts at an exact ``l38_output`` checkpoint.  It
does not implement or imply a layer-38 GDN/SSM derivative.  A separate
layer-38 MoE composite can be differentiated from an injected downstream
``q38`` at the exact captured MoE input, which is the Grade-B1 reset required
by the K=2 down-only oracle.

The scientific nominal cache edge is explicit: authenticated prior float16
K/V rows are constants, while the current K/V row is replaced by the
unrounded continuous float64 value.  This is not the derivative of the
literal float16 cast and no straight-through estimator is used.

All pass thresholds remain frozen but disabled.  Building a bound tape or
passing controlled finite differences never authorizes Gate A or scientific
use; an independently authenticated external Gate-A result is still required.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from types import MappingProxyType
from typing import Any, Iterable, Iterator, Mapping, Protocol, Sequence, TypeAlias

import numpy as np

from .gguf_tensor_reader import EXPECTED_MODEL_SHA256
from .interval_arithmetic import require_finite
from .reverse_vjp import rmsnorm_vjp, swiglu_vjp
from .swiglu_remainder import silu_value
from .two_layer_replay import (
    AuthenticatedRoPEInputs,
    apply_authenticated_rope_float64,
    replay_array_content_sha256,
    rmsnorm_float64,
    sigmoid_float64,
)


TAPE_SCHEMA = "rankbounds-typed-sha-bound-suffix-vjp-tape-v2"
HARNESS_SCHEMA = "rankbounds-genuine-suffix-vjp-harness-v2"
CONTROLLED_HARNESS_SCHEMA = "rankbounds-controlled-suffix-vjp-harness-v1"
MARGIN_VJP_SCHEMA = "rankbounds-suffix-margin-vjp-v2"
PINNED_EVIDENCE_GRADE = "not_applicable_pre_gate_a_nominal_vjp_diagnostic"
EVIDENCE_GRADE = PINNED_EVIDENCE_GRADE
PINNED_BLOCKER = (
    "external authenticated Gate-A replay evidence has not passed; the "
    "unrounded-current VJP cache forward has no dedicated matching artifact "
    "to the empirical float16-cache replay; VJP pass thresholds remain disabled"
)
CACHE_EDGE_CONTRACT = (
    "authenticated_prior_f16_rows_are_constants;current_kv_row_is_unrounded_"
    "continuous_float64;not_literal_f16_cast_derivative;no_ste"
)
EMPIRICAL_CACHE_FORWARD_CONTRACT = (
    "authenticated_float16_cache_after_including_current_kv_row;empirical_"
    "replay_forward;not_the_unrounded_current_vjp_forward"
)
CACHE_FORWARD_ALIGNMENT_ARTIFACT_SCHEMA = (
    "rankbounds-vjp-empirical-cache-forward-alignment-v1"
)
SOURCE_PARENT_COMMIT = "f957a5f78faa1cf66cfbec487daf4590e0b1956b"
SOURCE_EXPERIMENT_HEAD = "39206f5afaf96474f6edb5bbb7c2bc831c4e88ac"
PINNED_GRAPH_SHA256 = "0710daae69e4065fc41a54040b2e8bd79377b22af68b754272062941f2d0560d"
PINNED_CAPTURE_MAP_SHA256 = "2c91822a951bbc7d5f54a83e0d6b7257320724c64e061a7d2e1c9a819b43045b"
PINNED_LLAMA_CPP_COMMIT = "0e4a0362239713ea95a6864a17a8de4b0ad90d62"
PINNED_L38_X_DOWN_ORDINAL = 3666
PINNED_L39_X_DOWN_ORDINAL = 3746
CONTROLLED_FACTORY_KIND = "controlled_self_consistency_binder"
GENUINE_FACTORY_KIND = "sealed_authenticated_factory"
_AUTHENTICATED_FACTORY_SEAL = object()
FROZEN_DISABLED_VALIDATION_THRESHOLDS: Mapping[str, Any] = MappingProxyType({
    "schema": "rankbounds-suffix-vjp-validation-thresholds-v1",
    "enabled": False,
    "selected_from_genuine_observations": False,
    "manual_vs_torch_max_absolute_error": 5.0e-10,
    "random_direction_max_relative_error": 5.0e-7,
    "sampled_coordinate_max_relative_error": 5.0e-6,
    "status": "frozen_but_disabled_pending_external_gate_a",
})


class GenuineSuffixVJPError(RuntimeError):
    """The suffix tape or VJP cannot be produced without guessing."""


class GenuineSuffixVJPBlocked(GenuineSuffixVJPError):
    """An authenticated input, supported operation, or external gate is absent."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GenuineSuffixVJPError(message)


def _array(value: object, *, name: str, ndim: int | None = None) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if ndim is not None and result.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional")
    if result.size == 0:
        raise ValueError(f"{name} cannot be empty")
    require_finite(result, what=name)
    result = np.array(result, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result


def _vector(value: object, *, name: str) -> np.ndarray:
    return _array(value, name=name, ndim=1)


def _matrix(value: object, *, name: str) -> np.ndarray:
    return _array(value, name=name, ndim=2)


def _integer_vector(value: object, *, name: str) -> np.ndarray:
    raw = np.asarray(value)
    if raw.ndim != 1 or raw.size == 0 or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{name} must be a nonempty integer vector")
    result = np.array(raw, dtype=np.int64, copy=True)
    result.setflags(write=False)
    return result


def _hex_sha256(value: object, *, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase hexadecimal SHA-256")
    return value


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return sha256(encoded).hexdigest()


def _softmax(value: np.ndarray) -> np.ndarray:
    shifted = value - np.max(value)
    exponential = np.exp(shifted)
    denominator = float(np.sum(exponential, dtype=np.float64))
    if not np.isfinite(denominator) or denominator <= 0.0:
        raise FloatingPointError("softmax denominator is invalid")
    result = exponential / denominator
    require_finite(result, what="softmax")
    return result


def _softmax_vjp_from_probabilities(
    probabilities: np.ndarray, output_cotangent: np.ndarray
) -> np.ndarray:
    result = probabilities * (
        output_cotangent - float(probabilities @ output_cotangent)
    )
    require_finite(result, what="softmax VJP")
    return result


def _rmsnorm_heads_vjp(
    input_value: np.ndarray,
    weight: np.ndarray,
    output_cotangent: np.ndarray,
    *,
    epsilon: float,
) -> np.ndarray:
    _require(input_value.shape == output_cotangent.shape, "head RMSNorm cotangent shape differs")
    result = np.empty_like(input_value, dtype=np.float64)
    for head in range(input_value.shape[0]):
        result[head] = rmsnorm_vjp(
            input_value[head], weight, output_cotangent[head], epsilon=epsilon
        ).input_adjoint
    require_finite(result, what="per-head RMSNorm VJP")
    return result


def _rope_transpose(
    output_cotangent: np.ndarray,
    pair_indices: np.ndarray,
    cosine: np.ndarray,
    sine: np.ndarray,
) -> np.ndarray:
    pairs = np.asarray(pair_indices, dtype=np.int64)
    result = np.array(output_cotangent, dtype=np.float64, copy=True)
    left = output_cotangent[:, pairs[:, 0]]
    right = output_cotangent[:, pairs[:, 1]]
    result[:, pairs[:, 0]] = left * cosine + right * sine
    result[:, pairs[:, 1]] = -left * sine + right * cosine
    require_finite(result, what="RoPE transpose VJP")
    return result


@dataclass(frozen=True)
class ExpertWeights:
    expert_id: int
    gate: np.ndarray
    up: np.ndarray
    down: np.ndarray


@dataclass(frozen=True)
class MoEWeights:
    router: np.ndarray
    selected_experts: tuple[ExpertWeights, ...]
    shared_router: np.ndarray
    shared_gate: np.ndarray
    shared_up: np.ndarray
    shared_down: np.ndarray


@dataclass(frozen=True)
class ExpertForwardTape:
    expert_id: int
    gate_weight: np.ndarray
    up_weight: np.ndarray
    down_weight: np.ndarray
    gate_output: np.ndarray
    up_output: np.ndarray
    swiglu_output: np.ndarray
    authenticated_x_down: np.ndarray | None
    authenticated_x_down_source: str | None
    down_output: np.ndarray


@dataclass(frozen=True)
class MoEForwardTape:
    layer: int
    input_value: np.ndarray
    router_weight: np.ndarray
    router_logits: np.ndarray
    selected_experts: np.ndarray
    selected_router_rows: np.ndarray
    routing_weights: np.ndarray
    authenticated_route_weights: np.ndarray | None
    route_order_expert_ids: tuple[int, ...]
    continuous_ranked_selected_expert_ids: tuple[int, ...]
    authenticated_route_order_matches_continuous_rank: bool
    continuous_route_weight_sum: float
    authenticated_route_weight_sum: float | None
    route_weight_max_absolute_discrepancy: float | None
    route_weight_l2_discrepancy: float | None
    authenticated_x_down_source: str | None
    authenticated_x_down_available: bool
    authenticated_x_down_max_absolute_discrepancy: float | None
    experts: tuple[ExpertForwardTape, ...]
    routed_aggregate: np.ndarray
    shared_router: np.ndarray
    shared_gate_weight: np.ndarray
    shared_up_weight: np.ndarray
    shared_down_weight: np.ndarray
    shared_gate_scalar: float
    shared_gate_output: np.ndarray
    shared_up_output: np.ndarray
    shared_swiglu_output: np.ndarray
    shared_down_output: np.ndarray
    shared_gated_output: np.ndarray
    output: np.ndarray


@dataclass(frozen=True)
class ExpertLocalAdjoints:
    expert_id: int
    routing_weight: float
    q_routed_aggregate: np.ndarray
    q_down_output: np.ndarray
    q_swiglu_output: np.ndarray
    q_gate_output: np.ndarray
    q_up_output: np.ndarray
    q_expert_input: np.ndarray
    routing_weight_adjoint: float


@dataclass(frozen=True)
class SharedExpertAdjoints:
    q_shared_gated_output: np.ndarray
    q_shared_down_output: np.ndarray
    q_shared_swiglu_output: np.ndarray
    q_shared_gate_output: np.ndarray
    q_shared_up_output: np.ndarray
    q_shared_gate_scalar: float
    q_shared_router_logit: float
    q_shared_input: np.ndarray


@dataclass(frozen=True)
class MoEVJPResult:
    layer: int
    q_moe_output: np.ndarray
    q_moe_aggregate: np.ndarray
    q_selected_down_output: np.ndarray
    q_selected_router_logits: np.ndarray
    q_router_input: np.ndarray
    expert_local: tuple[ExpertLocalAdjoints, ...]
    shared: SharedExpertAdjoints
    q_moe_input: np.ndarray


def _validate_moe_weights(weights: MoEWeights, hidden_width: int) -> None:
    router = _matrix(weights.router, name="MoE router")
    _require(router.shape[1] == hidden_width, "MoE router input width differs")
    ids = [item.expert_id for item in weights.selected_experts]
    _require(len(ids) > 0 and len(set(ids)) == len(ids), "selected expert IDs are empty or duplicated")
    _require(all(0 <= item < router.shape[0] for item in ids), "selected expert ID is out of range")
    for expert in weights.selected_experts:
        gate = _matrix(expert.gate, name="expert gate weight")
        up = _matrix(expert.up, name="expert up weight")
        down = _matrix(expert.down, name="expert down weight")
        _require(gate.shape == up.shape, "expert gate/up shapes differ")
        _require(gate.shape[1] == hidden_width, "expert input width differs")
        _require(down.shape == (hidden_width, gate.shape[0]), "expert down shape differs")
    _require(_vector(weights.shared_router, name="shared router").size == hidden_width, "shared router width differs")
    shared_gate = _matrix(weights.shared_gate, name="shared gate")
    shared_up = _matrix(weights.shared_up, name="shared up")
    shared_down = _matrix(weights.shared_down, name="shared down")
    _require(shared_gate.shape == shared_up.shape, "shared gate/up shapes differ")
    _require(shared_gate.shape[1] == hidden_width, "shared expert input width differs")
    _require(shared_down.shape == (hidden_width, shared_gate.shape[0]), "shared down shape differs")


def build_moe_tape(
    input_value: object,
    weights: MoEWeights,
    *,
    layer: int,
    authenticated_route_weights: object | None = None,
    authenticated_x_down: object | None = None,
    authenticated_x_down_source: str | None = None,
) -> MoEForwardTape:
    """Build the full differentiable fixed-set MoE composite."""

    x = _vector(input_value, name=f"layer-{layer} MoE input")
    _validate_moe_weights(weights, x.size)
    router = _matrix(weights.router, name="MoE router")
    selected = _integer_vector(
        [item.expert_id for item in weights.selected_experts], name="selected experts"
    )
    logits = router @ x
    expert_ids = np.arange(logits.size, dtype=np.int64)
    ranking = np.lexsort((expert_ids, -logits))
    membership_gap = float(logits[ranking[selected.size - 1]] - logits[ranking[selected.size]])
    if membership_gap == 0.0:
        raise GenuineSuffixVJPBlocked(
            f"layer {layer} router has an exact selected-set membership tie"
        )
    if set(int(item) for item in ranking[: selected.size]) != set(int(item) for item in selected):
        raise GenuineSuffixVJPBlocked(
            f"layer {layer} continuous selected set differs from authenticated route"
        )
    route_weights = _softmax(logits[selected])
    authenticated: np.ndarray | None = None
    authenticated_sum: float | None = None
    route_max_discrepancy: float | None = None
    route_l2_discrepancy: float | None = None
    if authenticated_route_weights is not None:
        authenticated = _vector(
            authenticated_route_weights, name="authenticated route weights"
        )
        _require(authenticated.shape == route_weights.shape, "authenticated route-weight shape differs")
        _require(np.all(authenticated >= 0.0), "authenticated route weight is negative")
        authenticated_sum = float(np.sum(authenticated, dtype=np.float64))
        _require(
            abs(authenticated_sum - 1.0) <= 1.0e-5,
            f"authenticated route weights do not sum to one: {authenticated_sum:.17g}",
        )
        discrepancy = authenticated - route_weights
        route_max_discrepancy = float(np.max(np.abs(discrepancy)))
        route_l2_discrepancy = float(np.linalg.norm(discrepancy))

    captured_x_down: np.ndarray | None = None
    if authenticated_x_down is not None:
        captured_x_down = _matrix(
            authenticated_x_down, name=f"layer-{layer} authenticated x_down"
        )
        _require(
            captured_x_down.shape[0] == selected.size,
            "authenticated x_down selected-expert count differs",
        )
        _require(
            isinstance(authenticated_x_down_source, str)
            and authenticated_x_down_source.startswith("authenticated_capture_ordinal:"),
            "authenticated x_down requires an authenticated capture-ordinal source",
        )
    else:
        _require(
            authenticated_x_down_source is None,
            "authenticated x_down source was supplied without captured x_down",
        )

    expert_tapes: list[ExpertForwardTape] = []
    aggregate = np.zeros_like(x)
    x_down_discrepancies: list[float] = []
    for expert_index, (route_weight, expert) in enumerate(
        zip(route_weights, weights.selected_experts)
    ):
        gate_weight = _matrix(expert.gate, name="expert gate weight")
        up_weight = _matrix(expert.up, name="expert up weight")
        down_weight = _matrix(expert.down, name="expert down weight")
        gate = gate_weight @ x
        up = up_weight @ x
        swiglu = silu_value(gate) * up
        captured_expert_x_down: np.ndarray | None = None
        if captured_x_down is not None:
            captured_expert_x_down = _vector(
                captured_x_down[expert_index],
                name=f"layer-{layer} expert-{expert.expert_id} authenticated x_down",
            )
            _require(
                captured_expert_x_down.shape == swiglu.shape,
                "authenticated x_down intermediate width differs",
            )
            x_down_discrepancies.append(
                float(np.max(np.abs(captured_expert_x_down - swiglu)))
            )
        down = down_weight @ swiglu
        aggregate += float(route_weight) * down
        expert_tapes.append(ExpertForwardTape(
            expert_id=expert.expert_id,
            gate_weight=gate_weight,
            up_weight=up_weight,
            down_weight=down_weight,
            gate_output=_vector(gate, name="expert gate output"),
            up_output=_vector(up, name="expert up output"),
            swiglu_output=_vector(swiglu, name="expert SwiGLU output"),
            authenticated_x_down=captured_expert_x_down,
            authenticated_x_down_source=authenticated_x_down_source,
            down_output=_vector(down, name="expert down output"),
        ))

    shared_router = _vector(weights.shared_router, name="shared router")
    shared_gate_weight = _matrix(weights.shared_gate, name="shared gate weight")
    shared_up_weight = _matrix(weights.shared_up, name="shared up weight")
    shared_down_weight = _matrix(weights.shared_down, name="shared down weight")
    shared_logit = float(shared_router @ x)
    shared_scalar = float(sigmoid_float64(np.asarray([shared_logit]))[0])
    shared_gate = shared_gate_weight @ x
    shared_up = shared_up_weight @ x
    shared_swiglu = silu_value(shared_gate) * shared_up
    shared_down = shared_down_weight @ shared_swiglu
    shared_gated = shared_scalar * shared_down
    output = aggregate + shared_gated
    require_finite(logits, route_weights, aggregate, output, what="MoE tape")
    return MoEForwardTape(
        layer=layer,
        input_value=x,
        router_weight=router,
        router_logits=_vector(logits, name="router logits"),
        selected_experts=selected,
        selected_router_rows=_matrix(router[selected], name="selected router rows"),
        routing_weights=_vector(route_weights, name="routing weights"),
        authenticated_route_weights=authenticated,
        route_order_expert_ids=tuple(int(item) for item in selected),
        continuous_ranked_selected_expert_ids=tuple(
            int(item) for item in ranking[: selected.size]
        ),
        authenticated_route_order_matches_continuous_rank=bool(
            np.array_equal(selected, ranking[: selected.size])
        ),
        continuous_route_weight_sum=float(np.sum(route_weights, dtype=np.float64)),
        authenticated_route_weight_sum=authenticated_sum,
        route_weight_max_absolute_discrepancy=route_max_discrepancy,
        route_weight_l2_discrepancy=route_l2_discrepancy,
        authenticated_x_down_source=authenticated_x_down_source,
        authenticated_x_down_available=captured_x_down is not None,
        authenticated_x_down_max_absolute_discrepancy=(
            max(x_down_discrepancies) if x_down_discrepancies else None
        ),
        experts=tuple(expert_tapes),
        routed_aggregate=_vector(aggregate, name="routed aggregate"),
        shared_router=shared_router,
        shared_gate_weight=shared_gate_weight,
        shared_up_weight=shared_up_weight,
        shared_down_weight=shared_down_weight,
        shared_gate_scalar=shared_scalar,
        shared_gate_output=_vector(shared_gate, name="shared gate output"),
        shared_up_output=_vector(shared_up, name="shared up output"),
        shared_swiglu_output=_vector(shared_swiglu, name="shared SwiGLU output"),
        shared_down_output=_vector(shared_down, name="shared down output"),
        shared_gated_output=_vector(shared_gated, name="shared gated output"),
        output=_vector(output, name="MoE output"),
    )


def reverse_moe(tape: MoEForwardTape, output_cotangent: object) -> MoEVJPResult:
    q = _vector(output_cotangent, name=f"layer-{tape.layer} MoE output cotangent")
    _require(q.shape == tape.output.shape, "MoE output cotangent width differs")
    local_records: list[ExpertLocalAdjoints] = []
    expert_input_total = np.zeros_like(tape.input_value)
    route_weight_adjoint = np.empty(len(tape.experts), dtype=np.float64)
    selected_down_adjoints: list[np.ndarray] = []
    for index, (weight, expert) in enumerate(zip(tape.routing_weights, tape.experts)):
        q_down = float(weight) * q
        q_swiglu = expert.down_weight.T @ q_down
        swiglu_local = swiglu_vjp(
            expert.gate_output, expert.up_output, q_swiglu
        )
        q_input = (
            expert.gate_weight.T @ swiglu_local.gate_adjoint
            + expert.up_weight.T @ swiglu_local.up_adjoint
        )
        route_weight_adjoint[index] = float(q @ expert.down_output)
        expert_input_total += q_input
        selected_down_adjoints.append(q_down)
        local_records.append(ExpertLocalAdjoints(
            expert_id=expert.expert_id,
            routing_weight=float(weight),
            q_routed_aggregate=q.copy(),
            q_down_output=_vector(q_down, name="selected down-output adjoint"),
            q_swiglu_output=_vector(q_swiglu, name="expert SwiGLU adjoint"),
            q_gate_output=_vector(swiglu_local.gate_adjoint, name="expert gate adjoint"),
            q_up_output=_vector(swiglu_local.up_adjoint, name="expert up adjoint"),
            q_expert_input=_vector(q_input, name="expert input adjoint"),
            routing_weight_adjoint=float(route_weight_adjoint[index]),
        ))

    q_selected_logits = _softmax_vjp_from_probabilities(
        tape.routing_weights, route_weight_adjoint
    )
    q_router_input = tape.selected_router_rows.T @ q_selected_logits

    q_shared_down = tape.shared_gate_scalar * q
    q_shared_swiglu = tape.shared_down_weight.T @ q_shared_down
    shared_swiglu_local = swiglu_vjp(
        tape.shared_gate_output, tape.shared_up_output, q_shared_swiglu
    )
    q_shared_scalar = float(q @ tape.shared_down_output)
    q_shared_router_logit = (
        q_shared_scalar * tape.shared_gate_scalar * (1.0 - tape.shared_gate_scalar)
    )
    q_shared_input = (
        tape.shared_gate_weight.T @ shared_swiglu_local.gate_adjoint
        + tape.shared_up_weight.T @ shared_swiglu_local.up_adjoint
        + q_shared_router_logit * tape.shared_router
    )
    q_input = expert_input_total + q_router_input + q_shared_input
    selected_down = np.stack(selected_down_adjoints)
    require_finite(q_input, selected_down, q_selected_logits, what="MoE VJP")
    shared_record = SharedExpertAdjoints(
        q_shared_gated_output=q.copy(),
        q_shared_down_output=_vector(q_shared_down, name="shared down adjoint"),
        q_shared_swiglu_output=_vector(q_shared_swiglu, name="shared SwiGLU adjoint"),
        q_shared_gate_output=_vector(shared_swiglu_local.gate_adjoint, name="shared gate adjoint"),
        q_shared_up_output=_vector(shared_swiglu_local.up_adjoint, name="shared up adjoint"),
        q_shared_gate_scalar=q_shared_scalar,
        q_shared_router_logit=q_shared_router_logit,
        q_shared_input=_vector(q_shared_input, name="shared input adjoint"),
    )
    return MoEVJPResult(
        layer=tape.layer,
        q_moe_output=q.copy(),
        q_moe_aggregate=q.copy(),
        q_selected_down_output=_matrix(selected_down, name="selected down adjoints"),
        q_selected_router_logits=_vector(q_selected_logits, name="selected router-logit adjoints"),
        q_router_input=_vector(q_router_input, name="router input adjoint"),
        expert_local=tuple(local_records),
        shared=shared_record,
        q_moe_input=_vector(q_input, name="MoE input adjoint"),
    )


def exact_b1_x_down(tape: MoEForwardTape) -> np.ndarray:
    """Return captured expert-order SwiGLU activations, never recomputed ones.

    The returned rows are the exact-activation B1 ``x_down`` inputs bound to
    capture ordinals.  A continuous forward ``swiglu_output`` is deliberately
    insufficient and is never relabelled as an exact captured activation.
    """

    _require(
        tape.authenticated_x_down_available
        and isinstance(tape.authenticated_x_down_source, str)
        and tape.authenticated_x_down_source.startswith(
            "authenticated_capture_ordinal:"
        ),
        f"layer {tape.layer} exact B1 x_down is unavailable from capture",
    )
    rows: list[np.ndarray] = []
    for expected_id, expert in zip(tape.route_order_expert_ids, tape.experts):
        _require(
            expert.expert_id == expected_id,
            f"layer {tape.layer} x_down expert order changed",
        )
        _require(
            expert.authenticated_x_down is not None
            and expert.authenticated_x_down_source
            == tape.authenticated_x_down_source,
            f"layer {tape.layer} expert {expert.expert_id} lacks bound x_down",
        )
        rows.append(expert.authenticated_x_down)
    return _matrix(np.stack(rows), name=f"layer-{tape.layer} exact B1 x_down")


@dataclass(frozen=True)
class AttentionWeights:
    joint_q_gate: np.ndarray
    key: np.ndarray
    value: np.ndarray
    query_norm: np.ndarray
    key_norm: np.ndarray
    output: np.ndarray


@dataclass(frozen=True)
class AttentionStaticInputs:
    query_heads: int
    kv_heads: int
    head_width: int
    scale: float
    captured_key_cache_after: np.ndarray
    captured_value_cache_after: np.ndarray
    write_index: int
    active_cache_indices: tuple[int, ...]
    additive_mask: np.ndarray
    rope_pair_indices: np.ndarray
    rope_cosine: np.ndarray
    rope_sine: np.ndarray
    authenticated_prior_cache_dtype: str


@dataclass(frozen=True)
class AttentionForwardTape:
    input_value: np.ndarray
    weights: AttentionWeights
    static: AttentionStaticInputs
    joint_q_gate: np.ndarray
    query_heads_raw: np.ndarray
    query_gate: np.ndarray
    query_pre_rope: np.ndarray
    query_post_rope: np.ndarray
    key_flat: np.ndarray
    key_pre_rope: np.ndarray
    key_post_rope: np.ndarray
    value_current: np.ndarray
    active_key_cache: np.ndarray
    active_value_cache: np.ndarray
    active_write_index: int
    probabilities: np.ndarray
    pregate_heads: np.ndarray
    gate_sigmoid: np.ndarray
    gated_heads: np.ndarray
    output: np.ndarray
    cache_edge_contract: str = CACHE_EDGE_CONTRACT


@dataclass(frozen=True)
class AttentionVJPResult:
    q_attention_output: np.ndarray
    q_gated_heads: np.ndarray
    q_pregate_heads: np.ndarray
    q_query_gate: np.ndarray
    q_probabilities: np.ndarray
    q_attention_logits: np.ndarray
    q_query_post_rope: np.ndarray
    q_key_current_unrounded: np.ndarray
    q_value_current_unrounded: np.ndarray
    discarded_constant_prior_key_cache_adjoint: np.ndarray
    discarded_constant_prior_value_cache_adjoint: np.ndarray
    q_query_pre_rope: np.ndarray
    q_key_pre_rope: np.ndarray
    q_query_heads_raw: np.ndarray
    q_key_flat: np.ndarray
    q_joint_q_gate: np.ndarray
    q_attention_input: np.ndarray
    cache_edge_contract: str = CACHE_EDGE_CONTRACT


def _validate_attention_static(static: AttentionStaticInputs) -> None:
    for name, value in (
        ("query_heads", static.query_heads),
        ("kv_heads", static.kv_heads),
        ("head_width", static.head_width),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    _require(
        static.query_heads % static.kv_heads == 0,
        "query heads must be an integer multiple of KV heads",
    )
    scale = float(static.scale)
    _require(np.isfinite(scale) and scale > 0.0, "attention scale must be finite and positive")
    key_cache = np.asarray(static.captured_key_cache_after)
    value_cache = np.asarray(static.captured_value_cache_after)
    _require(key_cache.ndim == value_cache.ndim == 3, "captured caches must be three-dimensional")
    _require(key_cache.shape == value_cache.shape, "captured K/V cache shapes differ")
    _require(
        key_cache.shape[0] == static.kv_heads and key_cache.shape[2] == static.head_width,
        "captured cache geometry differs",
    )
    _require(np.all(np.isfinite(key_cache)) and np.all(np.isfinite(value_cache)), "captured cache is nonfinite")
    _require(
        0 <= static.write_index < key_cache.shape[1],
        "attention write index is outside cache",
    )
    active = tuple(int(item) for item in static.active_cache_indices)
    _require(active and len(set(active)) == len(active), "active cache indices are empty or duplicated")
    _require(all(0 <= item < key_cache.shape[1] for item in active), "active cache index is outside capacity")
    _require(static.write_index in active, "current write index is not active")
    mask = np.asarray(static.additive_mask, dtype=np.float64)
    _require(
        mask.shape in ((key_cache.shape[1],), (static.query_heads, key_cache.shape[1])),
        "attention mask shape differs",
    )
    selected_mask = mask[np.asarray(active)] if mask.ndim == 1 else mask[:, np.asarray(active)]
    _require(np.all(np.isfinite(selected_mask)), "active attention mask contains a nonfinite entry")
    pairs = np.asarray(static.rope_pair_indices)
    _require(
        pairs.ndim == 2 and pairs.shape[1] == 2 and np.issubdtype(pairs.dtype, np.integer),
        "RoPE pairs must be an integer [pairs,2] matrix",
    )
    _require(
        np.asarray(static.rope_cosine).shape == (pairs.shape[0],)
        and np.asarray(static.rope_sine).shape == (pairs.shape[0],),
        "RoPE factor shape differs",
    )


def build_attention_tape(
    input_value: object,
    weights: AttentionWeights,
    static: AttentionStaticInputs,
    *,
    epsilon: float,
) -> AttentionForwardTape:
    """Forward the exact declared continuous layer-39 attention graph."""

    x = _vector(input_value, name="layer-39 attention input")
    _validate_attention_static(static)
    qh, kh, width = static.query_heads, static.kv_heads, static.head_width
    joint_weight = _matrix(weights.joint_q_gate, name="joint Q/gate weight")
    key_weight = _matrix(weights.key, name="key weight")
    value_weight = _matrix(weights.value, name="value weight")
    qnorm = _vector(weights.query_norm, name="query norm weight")
    knorm = _vector(weights.key_norm, name="key norm weight")
    output_weight = _matrix(weights.output, name="attention output weight")
    _require(joint_weight.shape == (2 * qh * width, x.size), "joint Q/gate weight shape differs")
    _require(key_weight.shape == value_weight.shape == (kh * width, x.size), "K/V weight shape differs")
    _require(qnorm.shape == knorm.shape == (width,), "Q/K norm weight shape differs")
    _require(output_weight.shape == (x.size, qh * width), "attention output weight shape differs")

    joint = joint_weight @ x
    per_head = joint.reshape(qh, 2, width)
    query_raw = per_head[:, 0, :]
    query_gate = per_head[:, 1, :]
    query_pre = rmsnorm_float64(query_raw, qnorm, epsilon=epsilon, axis=-1)
    key_flat = key_weight @ x
    key_raw = key_flat.reshape(kh, width)
    key_pre = rmsnorm_float64(key_raw, knorm, epsilon=epsilon, axis=-1)
    value_current = (value_weight @ x).reshape(kh, width)
    pairs = np.asarray(static.rope_pair_indices, dtype=np.int64)
    cosine = np.asarray(static.rope_cosine, dtype=np.float64)
    sine = np.asarray(static.rope_sine, dtype=np.float64)
    query_post = apply_authenticated_rope_float64(query_pre, pairs, cosine, sine)
    key_post = apply_authenticated_rope_float64(key_pre, pairs, cosine, sine)

    active = np.asarray(static.active_cache_indices, dtype=np.int64)
    active_write = tuple(static.active_cache_indices).index(static.write_index)
    key_cache = np.asarray(static.captured_key_cache_after, dtype=np.float64)[:, active, :].copy()
    value_cache = np.asarray(static.captured_value_cache_after, dtype=np.float64)[:, active, :].copy()
    # The current row is a differentiable, unrounded continuous edge.  Prior
    # rows retain their authenticated captured f16 values as constants.
    key_cache[:, active_write, :] = key_post
    value_cache[:, active_write, :] = value_current
    raw_mask = np.asarray(static.additive_mask, dtype=np.float64)
    mask = (
        np.broadcast_to(raw_mask[active], (qh, active.size))
        if raw_mask.ndim == 1
        else raw_mask[:, active]
    )
    group_size = qh // kh
    probabilities = np.empty((qh, active.size), dtype=np.float64)
    pregate = np.empty((qh, width), dtype=np.float64)
    for query_head in range(qh):
        kv_head = query_head // group_size
        logits = key_cache[kv_head] @ query_post[query_head] * float(static.scale)
        probabilities[query_head] = _softmax(logits + mask[query_head])
        pregate[query_head] = probabilities[query_head] @ value_cache[kv_head]
    gate_sigmoid = sigmoid_float64(query_gate)
    gated = pregate * gate_sigmoid
    output = output_weight @ gated.reshape(-1)
    require_finite(output, probabilities, key_cache, value_cache, what="attention tape")
    frozen_weights = AttentionWeights(
        joint_q_gate=joint_weight,
        key=key_weight,
        value=value_weight,
        query_norm=qnorm,
        key_norm=knorm,
        output=output_weight,
    )
    return AttentionForwardTape(
        input_value=x,
        weights=frozen_weights,
        static=static,
        joint_q_gate=_vector(joint, name="joint Q/gate"),
        query_heads_raw=_matrix(query_raw, name="raw query heads"),
        query_gate=_matrix(query_gate, name="query gate"),
        query_pre_rope=_matrix(query_pre, name="query pre-RoPE"),
        query_post_rope=_matrix(query_post, name="query post-RoPE"),
        key_flat=_vector(key_flat, name="key flat"),
        key_pre_rope=_matrix(key_pre, name="key pre-RoPE"),
        key_post_rope=_matrix(key_post, name="key post-RoPE"),
        value_current=_matrix(value_current, name="current value"),
        active_key_cache=_array(key_cache, name="active key cache", ndim=3),
        active_value_cache=_array(value_cache, name="active value cache", ndim=3),
        active_write_index=active_write,
        probabilities=_matrix(probabilities, name="attention probabilities"),
        pregate_heads=_matrix(pregate, name="attention pregate"),
        gate_sigmoid=_matrix(gate_sigmoid, name="attention gate sigmoid"),
        gated_heads=_matrix(gated, name="attention gated heads"),
        output=_vector(output, name="attention output"),
    )


def reverse_attention(
    tape: AttentionForwardTape, output_cotangent: object, *, epsilon: float
) -> AttentionVJPResult:
    q_output = _vector(output_cotangent, name="attention output cotangent")
    _require(q_output.shape == tape.output.shape, "attention output cotangent width differs")
    q_gated = (tape.weights.output.T @ q_output).reshape(tape.gated_heads.shape)
    q_pregate = q_gated * tape.gate_sigmoid
    q_query_gate = (
        q_gated
        * tape.pregate_heads
        * tape.gate_sigmoid
        * (1.0 - tape.gate_sigmoid)
    )
    q_probabilities = np.empty_like(tape.probabilities)
    q_logits = np.empty_like(tape.probabilities)
    q_query_post = np.zeros_like(tape.query_post_rope)
    q_key_cache = np.zeros_like(tape.active_key_cache)
    q_value_cache = np.zeros_like(tape.active_value_cache)
    group_size = tape.static.query_heads // tape.static.kv_heads
    for query_head in range(tape.static.query_heads):
        kv_head = query_head // group_size
        q_probabilities[query_head] = (
            tape.active_value_cache[kv_head] @ q_pregate[query_head]
        )
        q_value_cache[kv_head] += np.outer(
            tape.probabilities[query_head], q_pregate[query_head]
        )
        q_logits[query_head] = _softmax_vjp_from_probabilities(
            tape.probabilities[query_head], q_probabilities[query_head]
        )
        q_query_post[query_head] += (
            float(tape.static.scale)
            * tape.active_key_cache[kv_head].T
            @ q_logits[query_head]
        )
        q_key_cache[kv_head] += (
            float(tape.static.scale)
            * np.outer(q_logits[query_head], tape.query_post_rope[query_head])
        )
    q_key_current = q_key_cache[:, tape.active_write_index, :]
    q_value_current = q_value_cache[:, tape.active_write_index, :]
    prior_mask = np.ones(tape.active_key_cache.shape[1], dtype=bool)
    prior_mask[tape.active_write_index] = False
    discarded_key = q_key_cache[:, prior_mask, :]
    discarded_value = q_value_cache[:, prior_mask, :]
    q_query_pre = _rope_transpose(
        q_query_post,
        tape.static.rope_pair_indices,
        tape.static.rope_cosine,
        tape.static.rope_sine,
    )
    q_key_pre = _rope_transpose(
        q_key_current,
        tape.static.rope_pair_indices,
        tape.static.rope_cosine,
        tape.static.rope_sine,
    )
    q_query_raw = _rmsnorm_heads_vjp(
        tape.query_heads_raw,
        tape.weights.query_norm,
        q_query_pre,
        epsilon=epsilon,
    )
    key_raw = tape.key_flat.reshape(tape.key_pre_rope.shape)
    q_key_raw = _rmsnorm_heads_vjp(
        key_raw,
        tape.weights.key_norm,
        q_key_pre,
        epsilon=epsilon,
    )
    q_joint_per_head = np.empty(
        (tape.static.query_heads, 2, tape.static.head_width), dtype=np.float64
    )
    q_joint_per_head[:, 0, :] = q_query_raw
    q_joint_per_head[:, 1, :] = q_query_gate
    q_joint = q_joint_per_head.reshape(-1)
    q_input = (
        tape.weights.joint_q_gate.T @ q_joint
        + tape.weights.key.T @ q_key_raw.reshape(-1)
        + tape.weights.value.T @ q_value_current.reshape(-1)
    )
    require_finite(q_input, q_key_current, q_value_current, what="attention VJP")
    return AttentionVJPResult(
        q_attention_output=q_output,
        q_gated_heads=_matrix(q_gated, name="gated-head adjoint"),
        q_pregate_heads=_matrix(q_pregate, name="pregate adjoint"),
        q_query_gate=_matrix(q_query_gate, name="query-gate adjoint"),
        q_probabilities=_matrix(q_probabilities, name="probability adjoint"),
        q_attention_logits=_matrix(q_logits, name="attention-logit adjoint"),
        q_query_post_rope=_matrix(q_query_post, name="post-RoPE query adjoint"),
        q_key_current_unrounded=_matrix(q_key_current, name="current unrounded key adjoint"),
        q_value_current_unrounded=_matrix(q_value_current, name="current unrounded value adjoint"),
        discarded_constant_prior_key_cache_adjoint=_array(
            discarded_key, name="discarded prior-key adjoint", ndim=3
        ),
        discarded_constant_prior_value_cache_adjoint=_array(
            discarded_value, name="discarded prior-value adjoint", ndim=3
        ),
        q_query_pre_rope=_matrix(q_query_pre, name="pre-RoPE query adjoint"),
        q_key_pre_rope=_matrix(q_key_pre, name="pre-RoPE key adjoint"),
        q_query_heads_raw=_matrix(q_query_raw, name="raw-query adjoint"),
        q_key_flat=_vector(q_key_raw.reshape(-1), name="flat-key adjoint"),
        q_joint_q_gate=_vector(q_joint, name="joint-Q/gate adjoint"),
        q_attention_input=_vector(q_input, name="attention input adjoint"),
    )


@dataclass(frozen=True)
class SuffixStaticInputs:
    l39_attention_norm_weight: np.ndarray
    attention_weights: AttentionWeights
    attention_static: AttentionStaticInputs
    l39_post_attention_norm_weight: np.ndarray
    l39_moe_weights: MoEWeights
    l39_authenticated_route_weights: np.ndarray | None
    l39_authenticated_x_down: np.ndarray | None
    l39_authenticated_x_down_source: str | None
    final_norm_weight: np.ndarray
    output_row_ids: np.ndarray
    output_weight_rows: np.ndarray
    rms_epsilon: float


@dataclass(frozen=True)
class SuffixForwardTape:
    l38_output: np.ndarray
    static: SuffixStaticInputs
    l39_attention_norm: np.ndarray
    attention: AttentionForwardTape
    l39_attention_residual: np.ndarray
    l39_moe_input: np.ndarray
    l39_moe: MoEForwardTape
    final_hidden: np.ndarray
    final_normalized: np.ndarray
    requested_logits: np.ndarray


@dataclass(frozen=True)
class MarginVJPResult:
    candidate: int
    competitor: int
    margin: float
    harness_binding_sha256: str
    harness_factory_kind: str
    q_final_normalized: np.ndarray
    q_final_hidden: np.ndarray
    q_layer39_moe_output: np.ndarray
    layer39_moe: MoEVJPResult
    q_layer39_moe_input: np.ndarray
    q_layer39_attention_residual: np.ndarray
    attention: AttentionVJPResult
    q_layer38_layer_output: np.ndarray
    q_layer38_moe_output: np.ndarray
    layer38_moe: MoEVJPResult
    q_layer38_moe_input: np.ndarray
    evidence_grade: str = EVIDENCE_GRADE
    blocker: str = PINNED_BLOCKER
    scientific_use_authorized: bool = False
    gate_a_replay_agreement_passed: bool = False

    def to_mapping(self) -> dict[str, Any]:
        validate_margin_inventory(self)

        def record(value: np.ndarray) -> dict[str, Any]:
            array = np.asarray(value, dtype=np.float64)
            return {
                "shape": list(array.shape),
                "l2_norm": float(np.linalg.norm(array.reshape(-1))),
                "content_sha256": replay_array_content_sha256(array),
            }

        return {
            "schema": MARGIN_VJP_SCHEMA,
            "candidate": self.candidate,
            "competitor": self.competitor,
            "margin": self.margin,
            "harness_binding_sha256": self.harness_binding_sha256,
            "harness_factory_kind": self.harness_factory_kind,
            "evidence_grade": self.evidence_grade,
            "blocker": self.blocker,
            "scientific_use_authorized": False,
            "gate_a_replay_agreement_passed": False,
            "cache_edge_contract": self.attention.cache_edge_contract,
            "empirical_cache_forward_contract": EMPIRICAL_CACHE_FORWARD_CONTRACT,
            "cache_forward_alignment_artifact_sha256": None,
            "empirical_gate_a_reuse_authorized": False,
            "q_layer39_moe_output": record(self.q_layer39_moe_output),
            "q_layer39_moe_input": record(self.q_layer39_moe_input),
            "q_layer38_layer_output": record(self.q_layer38_layer_output),
            "q_layer38_moe_output": record(self.q_layer38_moe_output),
            "q_layer38_moe_input": record(self.q_layer38_moe_input),
            "layer39_q_moe_aggregate": record(self.layer39_moe.q_moe_aggregate),
            "layer39_q_selected_down_output": record(
                self.layer39_moe.q_selected_down_output
            ),
            "layer38_q_moe_aggregate": record(self.layer38_moe.q_moe_aggregate),
            "layer38_q_selected_down_output": record(
                self.layer38_moe.q_selected_down_output
            ),
        }


def build_suffix_tape(
    l38_output: object,
    static: SuffixStaticInputs,
) -> SuffixForwardTape:
    """Build the suffix-only continuous tape from an exact layer-38 output."""

    entrance = _vector(l38_output, name="exact layer-38 output")
    epsilon = float(static.rms_epsilon)
    _require(np.isfinite(epsilon) and epsilon > 0.0, "RMS epsilon is invalid")
    attention_norm_weight = _vector(
        static.l39_attention_norm_weight, name="layer-39 attention norm weight"
    )
    post_norm_weight = _vector(
        static.l39_post_attention_norm_weight, name="layer-39 post-attention norm weight"
    )
    final_norm_weight = _vector(static.final_norm_weight, name="final norm weight")
    _require(
        attention_norm_weight.shape
        == post_norm_weight.shape
        == final_norm_weight.shape
        == entrance.shape,
        "suffix RMSNorm weight geometry differs",
    )
    row_ids = _integer_vector(static.output_row_ids, name="requested output row IDs")
    _require(len(set(int(item) for item in row_ids)) == row_ids.size, "requested output row IDs are duplicated")
    output_rows = _matrix(static.output_weight_rows, name="requested output rows")
    _require(output_rows.shape == (row_ids.size, entrance.size), "requested output-row shape differs")

    l39_attn_norm = rmsnorm_float64(
        entrance, attention_norm_weight, epsilon=epsilon
    )
    attention = build_attention_tape(
        l39_attn_norm,
        static.attention_weights,
        static.attention_static,
        epsilon=epsilon,
    )
    residual = entrance + attention.output
    moe_input = rmsnorm_float64(residual, post_norm_weight, epsilon=epsilon)
    moe_tape = build_moe_tape(
        moe_input,
        static.l39_moe_weights,
        layer=39,
        authenticated_route_weights=static.l39_authenticated_route_weights,
        authenticated_x_down=static.l39_authenticated_x_down,
        authenticated_x_down_source=static.l39_authenticated_x_down_source,
    )
    final_hidden = residual + moe_tape.output
    final_normalized = rmsnorm_float64(
        final_hidden, final_norm_weight, epsilon=epsilon
    )
    logits = output_rows @ final_normalized
    require_finite(logits, final_hidden, what="suffix forward tape")
    frozen_static = replace(
        static,
        l39_attention_norm_weight=attention_norm_weight,
        l39_post_attention_norm_weight=post_norm_weight,
        final_norm_weight=final_norm_weight,
        output_row_ids=row_ids,
        output_weight_rows=output_rows,
    )
    return SuffixForwardTape(
        l38_output=entrance,
        static=frozen_static,
        l39_attention_norm=_vector(l39_attn_norm, name="layer-39 attention norm"),
        attention=attention,
        l39_attention_residual=_vector(residual, name="layer-39 attention residual"),
        l39_moe_input=_vector(moe_input, name="layer-39 MoE input"),
        l39_moe=moe_tape,
        final_hidden=_vector(final_hidden, name="final hidden"),
        final_normalized=_vector(final_normalized, name="final normalized"),
        requested_logits=_vector(logits, name="requested logits"),
    )


def rebuild_suffix_tape(
    tape: SuffixForwardTape, *, l38_output: object
) -> SuffixForwardTape:
    return build_suffix_tape(l38_output, tape.static)


def rebuild_moe_tape(tape: MoEForwardTape, *, input_value: object) -> MoEForwardTape:
    weights = MoEWeights(
        router=tape.router_weight,
        selected_experts=tuple(
            ExpertWeights(
                expert_id=item.expert_id,
                gate=item.gate_weight,
                up=item.up_weight,
                down=item.down_weight,
            )
            for item in tape.experts
        ),
        shared_router=tape.shared_router,
        shared_gate=tape.shared_gate_weight,
        shared_up=tape.shared_up_weight,
        shared_down=tape.shared_down_weight,
    )
    return build_moe_tape(
        input_value,
        weights,
        layer=tape.layer,
        authenticated_route_weights=tape.authenticated_route_weights,
        authenticated_x_down=(
            exact_b1_x_down(tape) if tape.authenticated_x_down_available else None
        ),
        authenticated_x_down_source=tape.authenticated_x_down_source,
    )


def _row_index(row_ids: np.ndarray, token_id: int, *, name: str) -> int:
    if isinstance(token_id, bool) or not isinstance(token_id, (int, np.integer)):
        raise TypeError(f"{name} must be an integer token ID")
    matches = np.flatnonzero(row_ids == int(token_id))
    if matches.size != 1:
        raise GenuineSuffixVJPBlocked(
            f"{name} token {int(token_id)} is not present exactly once in requested output rows"
        )
    return int(matches[0])


def reverse_margin(
    harness: SuffixVJPHarness,
    *,
    candidate: int,
    competitor: int,
) -> MarginVJPResult:
    """Reverse one margin and bind the result to exactly one harness."""

    validate_harness_binding(harness)
    return _reverse_margin_from_validated_harness(
        harness, candidate=candidate, competitor=competitor
    )


def _reverse_margin_from_validated_harness(
    harness: SuffixVJPHarness,
    *,
    candidate: int,
    competitor: int,
) -> MarginVJPResult:
    suffix = harness.suffix_tape
    layer38_moe = harness.layer38_moe_tape

    candidate_index = _row_index(suffix.static.output_row_ids, candidate, name="candidate")
    competitor_index = _row_index(suffix.static.output_row_ids, competitor, name="competitor")
    _require(candidate_index != competitor_index, "candidate and competitor must differ")
    q_final_normalized = (
        suffix.static.output_weight_rows[candidate_index]
        - suffix.static.output_weight_rows[competitor_index]
    )
    epsilon = float(suffix.static.rms_epsilon)
    q_final_hidden = rmsnorm_vjp(
        suffix.final_hidden,
        suffix.static.final_norm_weight,
        q_final_normalized,
        epsilon=epsilon,
    ).input_adjoint
    layer39 = reverse_moe(suffix.l39_moe, q_final_hidden)
    q_residual_from_moe_input = rmsnorm_vjp(
        suffix.l39_attention_residual,
        suffix.static.l39_post_attention_norm_weight,
        layer39.q_moe_input,
        epsilon=epsilon,
    ).input_adjoint
    q_l39_residual = q_final_hidden + q_residual_from_moe_input
    attention = reverse_attention(
        suffix.attention, q_l39_residual, epsilon=epsilon
    )
    q_l38_from_attention_norm = rmsnorm_vjp(
        suffix.l38_output,
        suffix.static.l39_attention_norm_weight,
        attention.q_attention_input,
        epsilon=epsilon,
    ).input_adjoint
    q_l38_output = q_l39_residual + q_l38_from_attention_norm
    layer38 = reverse_moe(layer38_moe, q_l38_output)
    margin = float(
        suffix.requested_logits[candidate_index]
        - suffix.requested_logits[competitor_index]
    )
    require_finite(q_l38_output, q_l39_residual, what="suffix margin VJP")
    return MarginVJPResult(
        candidate=int(candidate),
        competitor=int(competitor),
        margin=margin,
        harness_binding_sha256=harness.evidence_binding.binding_sha256,
        harness_factory_kind=harness.factory_kind,
        q_final_normalized=_vector(q_final_normalized, name="final-normalized adjoint"),
        q_final_hidden=_vector(q_final_hidden, name="final-hidden adjoint"),
        q_layer39_moe_output=_vector(q_final_hidden, name="layer-39 MoE-output adjoint"),
        layer39_moe=layer39,
        q_layer39_moe_input=layer39.q_moe_input,
        q_layer39_attention_residual=_vector(q_l39_residual, name="layer-39 residual adjoint"),
        attention=attention,
        q_layer38_layer_output=_vector(q_l38_output, name="layer-38 layer-output adjoint"),
        q_layer38_moe_output=_vector(q_l38_output, name="layer-38 MoE-output adjoint"),
        layer38_moe=layer38,
        q_layer38_moe_input=layer38.q_moe_input,
    )


def reverse_margin_batches(
    harness: SuffixVJPHarness,
    *,
    candidate: int,
    competitors: Iterable[int],
    competitor_batch_size: int,
) -> Iterator[tuple[MarginVJPResult, ...]]:
    """Yield bounded competitor batches without retaining prior results."""

    if (
        isinstance(competitor_batch_size, bool)
        or not isinstance(competitor_batch_size, int)
        or competitor_batch_size <= 0
    ):
        raise ValueError("competitor_batch_size must be a positive integer")
    validate_harness_binding(harness)
    seen: set[int] = set()
    batch: list[MarginVJPResult] = []
    for raw_competitor in competitors:
        competitor = int(raw_competitor)
        _require(competitor != int(candidate), "competitor equals candidate")
        _require(competitor not in seen, "competitors are duplicated")
        seen.add(competitor)
        batch.append(_reverse_margin_from_validated_harness(
            harness,
            candidate=int(candidate),
            competitor=competitor,
        ))
        if len(batch) == competitor_batch_size:
            yield tuple(batch)
            batch.clear()
    _require(seen, "competitors are empty")
    if batch:
        yield tuple(batch)


@dataclass(frozen=True)
class TapeFieldHash:
    role: str
    type_tag: str
    content_sha256: str


@dataclass(frozen=True)
class DependencyHash:
    relative_path: str
    content_sha256: str


@dataclass(frozen=True)
class CommitTriad:
    source_parent_commit: str
    source_experiment_head: str
    new_experiment_head: str
    parent_source_merge_base: str
    parent_source_ahead_by: int
    parent_source_behind_by: int
    new_source_merge_base: str
    new_experiment_ahead_by: int
    new_experiment_behind_by: int


@dataclass(frozen=True)
class EvidenceHashBinding:
    factory_kind: str
    model_sha256: str
    capture_manifest_sha256: str
    graph_sha256: str
    capture_map_sha256: str
    llama_cpp_commit: str
    implementation_sha256: str
    token_position: int
    field_hashes: tuple[TapeFieldHash, ...]
    dependency_hashes: tuple[DependencyHash, ...]
    commit_triad: CommitTriad | None
    model_reverified_after_extraction: bool
    post_extraction_model_sha256: str | None
    binding_sha256: str

    def payload(self) -> dict[str, Any]:
        return {
            "schema": TAPE_SCHEMA,
            "factory_kind": self.factory_kind,
            "model_sha256": self.model_sha256,
            "capture_manifest_sha256": self.capture_manifest_sha256,
            "graph_sha256": self.graph_sha256,
            "capture_map_sha256": self.capture_map_sha256,
            "llama_cpp_commit": self.llama_cpp_commit,
            "implementation_sha256": self.implementation_sha256,
            "token_position": self.token_position,
            "field_hashes": [asdict(item) for item in self.field_hashes],
            "dependency_hashes": [asdict(item) for item in self.dependency_hashes],
            "commit_triad": (
                asdict(self.commit_triad) if self.commit_triad is not None else None
            ),
            "model_reverified_after_extraction": (
                self.model_reverified_after_extraction
            ),
            "post_extraction_model_sha256": self.post_extraction_model_sha256,
            "vjp_cache_forward_contract": CACHE_EDGE_CONTRACT,
            "empirical_cache_forward_contract": EMPIRICAL_CACHE_FORWARD_CONTRACT,
            "cache_forward_alignment_artifact_schema": (
                CACHE_FORWARD_ALIGNMENT_ARTIFACT_SCHEMA
            ),
        }


@dataclass(frozen=True)
class ControlledSuffixVJPHarness:
    suffix_tape: SuffixForwardTape
    layer38_moe_tape: MoEForwardTape
    evidence_binding: EvidenceHashBinding
    validation_thresholds: Mapping[str, Any]
    cache_forward_alignment_artifact_sha256: str | None = None
    cache_forward_alignment_status: str = "missing_not_evaluated"
    empirical_gate_a_reuse_authorized: bool = False
    gate_a_replay_agreement_passed: bool = False
    vjp_validation_thresholds_enabled: bool = False
    scientific_use_authorized: bool = False
    evidence_grade: str = PINNED_EVIDENCE_GRADE
    blocker: str = PINNED_BLOCKER
    factory_kind: str = CONTROLLED_FACTORY_KIND

    def to_mapping(self) -> dict[str, Any]:
        return _harness_mapping(self, schema=CONTROLLED_HARNESS_SCHEMA)


@dataclass(frozen=True)
class GenuineSuffixVJPHarness:
    suffix_tape: SuffixForwardTape
    layer38_moe_tape: MoEForwardTape
    evidence_binding: EvidenceHashBinding
    validation_thresholds: Mapping[str, Any]
    cache_forward_alignment_artifact_sha256: str | None = None
    cache_forward_alignment_status: str = "missing_not_evaluated"
    empirical_gate_a_reuse_authorized: bool = False
    gate_a_replay_agreement_passed: bool = False
    vjp_validation_thresholds_enabled: bool = False
    scientific_use_authorized: bool = False
    evidence_grade: str = PINNED_EVIDENCE_GRADE
    blocker: str = PINNED_BLOCKER
    factory_kind: str = GENUINE_FACTORY_KIND
    _factory_seal: object | None = None

    def to_mapping(self) -> dict[str, Any]:
        return _harness_mapping(self, schema=HARNESS_SCHEMA)


SuffixVJPHarness: TypeAlias = ControlledSuffixVJPHarness | GenuineSuffixVJPHarness


def _harness_mapping(harness: SuffixVJPHarness, *, schema: str) -> dict[str, Any]:
    validate_harness_binding(harness)
    def moe_authentication(tape: MoEForwardTape) -> dict[str, Any]:
        return {
            "layer": tape.layer,
            "route_order_expert_ids": list(tape.route_order_expert_ids),
            "continuous_ranked_selected_expert_ids": list(
                tape.continuous_ranked_selected_expert_ids
            ),
            "authenticated_route_order_matches_continuous_rank": (
                tape.authenticated_route_order_matches_continuous_rank
            ),
            "continuous_route_weight_sum": tape.continuous_route_weight_sum,
            "authenticated_route_weight_sum": tape.authenticated_route_weight_sum,
            "route_weight_max_absolute_discrepancy": (
                tape.route_weight_max_absolute_discrepancy
            ),
            "route_weight_l2_discrepancy": tape.route_weight_l2_discrepancy,
            "authenticated_x_down_available": tape.authenticated_x_down_available,
            "authenticated_x_down_source": tape.authenticated_x_down_source,
            "authenticated_x_down_max_absolute_discrepancy": (
                tape.authenticated_x_down_max_absolute_discrepancy
            ),
            "continuous_swiglu_is_not_relabelled_exact_b1_x_down": True,
        }

    return {
        "schema": schema,
        "factory_kind": harness.factory_kind,
        "evidence_grade": harness.evidence_grade,
        "gate_a_replay_agreement_passed": False,
        "vjp_validation_thresholds_enabled": False,
        "scientific_use_authorized": False,
        "blocker": harness.blocker,
        "vjp_cache_forward_contract": CACHE_EDGE_CONTRACT,
        "empirical_cache_forward_contract": EMPIRICAL_CACHE_FORWARD_CONTRACT,
        "cache_forward_alignment_artifact_schema": (
            CACHE_FORWARD_ALIGNMENT_ARTIFACT_SCHEMA
        ),
        "cache_forward_alignment_artifact_sha256": (
            harness.cache_forward_alignment_artifact_sha256
        ),
        "cache_forward_alignment_status": harness.cache_forward_alignment_status,
        "empirical_gate_a_reuse_authorized": False,
        "layer38_gdn_vjp": "not_implemented_outside_suffix_boundary",
        "moe_input_authentication": [
            moe_authentication(harness.layer38_moe_tape),
            moe_authentication(harness.suffix_tape.l39_moe),
        ],
        "validation_thresholds": dict(harness.validation_thresholds),
        "evidence_binding": {
            **harness.evidence_binding.payload(),
            "binding_sha256": harness.evidence_binding.binding_sha256,
        },
        "required_vjp_inventory": required_vjp_inventory(),
    }


@dataclass(frozen=True)
class FiniteDifferenceStepRecord:
    operation: str
    check_kind: str
    sample_index: int
    coordinate: int | None
    step: float
    numeric_derivative: float
    analytic_derivative: float
    absolute_error: float
    true_relative_error: float | None
    true_relative_defined: bool
    selected_best_step: bool
    selected_worst_step: bool
    step_sensitivity_absolute: float


@dataclass(frozen=True)
class SuffixVJPAudit:
    candidate: int
    competitor: int
    evidence_binding_sha256: str
    random_direction_count: int
    sampled_coordinate_count: int
    steps: tuple[float, ...]
    step_records: tuple[FiniteDifferenceStepRecord, ...]
    worst_operation: str
    worst_step: float
    maximum_step_sensitivity_absolute: float
    suffix_directional_max_absolute_error: float
    suffix_directional_max_relative_error: float | None
    suffix_coordinate_max_absolute_error: float
    suffix_coordinate_max_relative_error: float | None
    layer38_moe_directional_max_absolute_error: float
    layer38_moe_directional_max_relative_error: float | None
    layer38_moe_coordinate_max_absolute_error: float
    layer38_moe_coordinate_max_relative_error: float | None
    thresholds_enabled: bool = False
    pass_status: str = "not_evaluated_thresholds_disabled"
    gate_a_replay_agreement_passed: bool = False
    scientific_use_authorized: bool = False
    evidence_grade: str = EVIDENCE_GRADE

    def to_mapping(self) -> dict[str, Any]:
        _require(
            self.thresholds_enabled is False
            and self.pass_status == "not_evaluated_thresholds_disabled"
            and self.gate_a_replay_agreement_passed is False
            and self.scientific_use_authorized is False
            and self.evidence_grade == PINNED_EVIDENCE_GRADE,
            "suffix VJP audit evidence flags changed",
        )
        result = asdict(self)
        result["schema"] = "rankbounds-genuine-suffix-vjp-audit-v2"
        result["validation_thresholds"] = dict(
            FROZEN_DISABLED_VALIDATION_THRESHOLDS
        )
        return result


def _typed_content_sha256(type_tag: str, payload: bytes) -> str:
    return sha256(type_tag.encode("utf-8") + b"\0" + payload).hexdigest()


def _iter_typed_members(
    value: object, *, prefix: str
) -> Iterable[TapeFieldHash]:
    if isinstance(value, np.ndarray):
        _require(not value.dtype.hasobject, f"{prefix} has an object dtype")
        contiguous = np.ascontiguousarray(value)
        metadata = json.dumps(
            {"dtype": contiguous.dtype.str, "shape": list(contiguous.shape)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
        type_tag = f"ndarray:{contiguous.dtype.str}:{contiguous.ndim}d"
        yield TapeFieldHash(
            role=prefix,
            type_tag=type_tag,
            content_sha256=_typed_content_sha256(
                type_tag, metadata + b"\0" + contiguous.tobytes(order="C")
            ),
        )
        return
    if hasattr(value, "__dataclass_fields__"):
        field_names = tuple(value.__dataclass_fields__)  # type: ignore[attr-defined]
        type_tag = f"dataclass:{type(value).__module__}.{type(value).__qualname__}"
        yield TapeFieldHash(
            role=prefix,
            type_tag=type_tag,
            content_sha256=_typed_content_sha256(
                type_tag, json.dumps(field_names, separators=(",", ":")).encode("ascii")
            ),
        )
        for field_name in field_names:
            yield from _iter_typed_members(
                getattr(value, field_name), prefix=f"{prefix}.{field_name}"
            )
        return
    if isinstance(value, (tuple, list)):
        type_tag = f"{type(value).__name__}:{len(value)}"
        yield TapeFieldHash(
            role=prefix,
            type_tag=type_tag,
            content_sha256=_typed_content_sha256(
                type_tag, str(len(value)).encode("ascii")
            ),
        )
        for index, item in enumerate(value):
            yield from _iter_typed_members(item, prefix=f"{prefix}[{index}]")
        return
    if isinstance(value, Mapping):
        keys = sorted(value, key=lambda item: (type(item).__qualname__, repr(item)))
        type_tag = f"mapping:{type(value).__module__}.{type(value).__qualname__}:{len(keys)}"
        key_payload = json.dumps(
            [(type(item).__qualname__, repr(item)) for item in keys],
            separators=(",", ":"),
        ).encode("utf-8")
        yield TapeFieldHash(
            role=prefix,
            type_tag=type_tag,
            content_sha256=_typed_content_sha256(type_tag, key_payload),
        )
        for key in keys:
            yield from _iter_typed_members(
                value[key], prefix=f"{prefix}[{type(key).__qualname__}:{key!r}]"
            )
        return
    if isinstance(value, np.generic):
        scalar = np.asarray(value)
        type_tag = f"numpy-scalar:{scalar.dtype.str}"
        yield TapeFieldHash(
            role=prefix,
            type_tag=type_tag,
            content_sha256=_typed_content_sha256(type_tag, scalar.tobytes()),
        )
        return
    if value is None:
        type_tag, payload = "none", b""
    elif isinstance(value, bool):
        type_tag, payload = "bool", (b"true" if value else b"false")
    elif isinstance(value, int):
        type_tag, payload = "int", str(value).encode("ascii")
    elif isinstance(value, float):
        _require(np.isfinite(value), f"{prefix} is a nonfinite scalar")
        type_tag, payload = "float", value.hex().encode("ascii")
    elif isinstance(value, str):
        type_tag, payload = "str", value.encode("utf-8")
    else:
        raise GenuineSuffixVJPError(
            f"unsupported derivative-controlling tape field {prefix}: "
            f"{type(value).__module__}.{type(value).__qualname__}"
        )
    yield TapeFieldHash(
        role=prefix,
        type_tag=type_tag,
        content_sha256=_typed_content_sha256(type_tag, payload),
    )


def _tape_field_hashes(
    suffix: SuffixForwardTape, layer38_moe: MoEForwardTape
) -> tuple[TapeFieldHash, ...]:
    records = tuple(
        record
        for root_name, root in (("suffix", suffix), ("layer38_moe", layer38_moe))
        for record in _iter_typed_members(root, prefix=root_name)
    )
    _require(
        records and len({item.role for item in records}) == len(records),
        "typed tape-field roles are empty or duplicated",
    )
    return records


def _transitive_local_dependency_hashes() -> tuple[DependencyHash, ...]:
    source_root = Path(__file__).resolve().parent
    repository_root = Path(__file__).resolve().parents[3]
    pending = [Path(__file__).resolve()]
    visited: set[Path] = set()
    while pending:
        path = pending.pop()
        if path in visited:
            continue
        _require(path.parent == source_root, f"dependency escaped source root: {path}")
        visited.add(path)
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, SyntaxError) as error:
            raise GenuineSuffixVJPError(f"cannot inspect local dependency {path}: {error}") from error
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.level != 1:
                continue
            candidates: list[str] = []
            if node.module:
                candidates.append(node.module.split(".", 1)[0])
            else:
                candidates.extend(alias.name.split(".", 1)[0] for alias in node.names)
            for candidate in candidates:
                dependency = source_root / f"{candidate}.py"
                if dependency.is_file() and dependency not in visited:
                    pending.append(dependency.resolve())
    return tuple(
        DependencyHash(
            relative_path=path.relative_to(repository_root).as_posix(),
            content_sha256=sha256(path.read_bytes()).hexdigest(),
        )
        for path in sorted(visited, key=lambda item: item.name)
    )


def _build_evidence_binding(
    suffix: SuffixForwardTape,
    layer38_moe: MoEForwardTape,
    *,
    factory_kind: str,
    model_sha256: str,
    capture_manifest_sha256: str,
    graph_sha256: str,
    capture_map_sha256: str,
    llama_cpp_commit: str,
    implementation_sha256: str,
    token_position: int,
    commit_triad: CommitTriad | None,
    model_reverified_after_extraction: bool,
    post_extraction_model_sha256: str | None,
) -> EvidenceHashBinding:
    for name, value in (
        ("model_sha256", model_sha256),
        ("capture_manifest_sha256", capture_manifest_sha256),
        ("graph_sha256", graph_sha256),
        ("capture_map_sha256", capture_map_sha256),
        ("implementation_sha256", implementation_sha256),
    ):
        _hex_sha256(value, name=name)
    if isinstance(token_position, bool) or not isinstance(token_position, int) or token_position < 0:
        raise ValueError("token_position must be a nonnegative integer")
    _require(isinstance(llama_cpp_commit, str) and llama_cpp_commit.strip(), "llama.cpp commit is empty")
    if model_reverified_after_extraction:
        _require(
            post_extraction_model_sha256 == model_sha256,
            "post-extraction model hash differs from the initial model binding",
        )
        _hex_sha256(
            post_extraction_model_sha256,
            name="post_extraction_model_sha256",
        )
    else:
        _require(
            post_extraction_model_sha256 is None,
            "post-extraction model hash was supplied without reverification",
        )
    field_hashes = _tape_field_hashes(suffix, layer38_moe)
    dependency_hashes = _transitive_local_dependency_hashes()
    provisional = EvidenceHashBinding(
        factory_kind=factory_kind,
        model_sha256=model_sha256,
        capture_manifest_sha256=capture_manifest_sha256,
        graph_sha256=graph_sha256,
        capture_map_sha256=capture_map_sha256,
        llama_cpp_commit=llama_cpp_commit,
        implementation_sha256=implementation_sha256,
        token_position=token_position,
        field_hashes=field_hashes,
        dependency_hashes=dependency_hashes,
        commit_triad=commit_triad,
        model_reverified_after_extraction=model_reverified_after_extraction,
        post_extraction_model_sha256=post_extraction_model_sha256,
        binding_sha256="0" * 64,
    )
    return replace(
        provisional,
        binding_sha256=_canonical_sha256(provisional.payload()),
    )


def bind_controlled_suffix_tapes(
    suffix: SuffixForwardTape,
    layer38_moe: MoEForwardTape,
    *,
    model_sha256: str,
    capture_manifest_sha256: str,
    graph_sha256: str,
    capture_map_sha256: str,
    llama_cpp_commit: str,
    implementation_sha256: str,
    token_position: int,
) -> ControlledSuffixVJPHarness:
    """Bind controlled tapes for derivative self-consistency tests only."""

    binding = _build_evidence_binding(
        suffix,
        layer38_moe,
        factory_kind=CONTROLLED_FACTORY_KIND,
        model_sha256=model_sha256,
        capture_manifest_sha256=capture_manifest_sha256,
        graph_sha256=graph_sha256,
        capture_map_sha256=capture_map_sha256,
        llama_cpp_commit=llama_cpp_commit,
        implementation_sha256=implementation_sha256,
        token_position=token_position,
        commit_triad=None,
        model_reverified_after_extraction=False,
        post_extraction_model_sha256=None,
    )
    return ControlledSuffixVJPHarness(
        suffix_tape=suffix,
        layer38_moe_tape=layer38_moe,
        evidence_binding=binding,
        validation_thresholds=FROZEN_DISABLED_VALIDATION_THRESHOLDS,
    )


def validate_harness_binding(harness: SuffixVJPHarness) -> None:
    if not isinstance(harness, (ControlledSuffixVJPHarness, GenuineSuffixVJPHarness)):
        raise TypeError("harness must be a controlled or sealed genuine suffix VJP harness")
    _require(
        harness.gate_a_replay_agreement_passed is False
        and harness.vjp_validation_thresholds_enabled is False
        and harness.scientific_use_authorized is False,
        "pre-Gate-A suffix VJP harness cannot authorize science",
    )
    _require(
        harness.empirical_gate_a_reuse_authorized is False,
        "empirical Gate-A evidence cannot be reused for the distinct VJP cache forward",
    )
    _require(
        harness.cache_forward_alignment_artifact_sha256 is None
        and harness.cache_forward_alignment_status == "missing_not_evaluated",
        "this harness schema has no bound dedicated cache-forward alignment artifact",
    )
    _require(
        harness.evidence_grade == PINNED_EVIDENCE_GRADE
        and harness.blocker == PINNED_BLOCKER,
        "suffix VJP evidence grade or blocker changed",
    )
    _require(
        dict(harness.validation_thresholds)
        == dict(FROZEN_DISABLED_VALIDATION_THRESHOLDS)
        and harness.validation_thresholds.get("enabled") is False,
        "VJP validation thresholds were changed or enabled",
    )
    _require(
        sha256(Path(__file__).read_bytes()).hexdigest()
        == harness.evidence_binding.implementation_sha256,
        "suffix VJP implementation SHA-256 changed",
    )
    observed = _tape_field_hashes(harness.suffix_tape, harness.layer38_moe_tape)
    _require(
        observed == harness.evidence_binding.field_hashes,
        "suffix VJP typed tape field hash changed",
    )
    _require(
        _transitive_local_dependency_hashes()
        == harness.evidence_binding.dependency_hashes,
        "suffix VJP transitive dependency SHA-256 changed",
    )
    if isinstance(harness, ControlledSuffixVJPHarness):
        _require(
            harness.factory_kind == CONTROLLED_FACTORY_KIND
            and harness.evidence_binding.factory_kind == CONTROLLED_FACTORY_KIND
            and harness.evidence_binding.commit_triad is None
            and harness.evidence_binding.model_reverified_after_extraction is False,
            "controlled self-consistency harness was promoted or relabelled",
        )
        _require(
            harness.evidence_binding.post_extraction_model_sha256 is None,
            "controlled harness claims a post-extraction authoritative model hash",
        )
    else:
        _require(
            harness._factory_seal is _AUTHENTICATED_FACTORY_SEAL,
            "genuine harness was not created by the sealed authenticated factory",
        )
        _require(
            harness.factory_kind == GENUINE_FACTORY_KIND
            and harness.evidence_binding.factory_kind == GENUINE_FACTORY_KIND
            and harness.evidence_binding.model_reverified_after_extraction is True
            and harness.evidence_binding.post_extraction_model_sha256
            == EXPECTED_MODEL_SHA256,
            "sealed genuine factory provenance changed",
        )
        _require(
            harness.evidence_binding.model_sha256 == EXPECTED_MODEL_SHA256
            and harness.evidence_binding.graph_sha256 == PINNED_GRAPH_SHA256
            and harness.evidence_binding.capture_map_sha256
            == PINNED_CAPTURE_MAP_SHA256
            and harness.evidence_binding.llama_cpp_commit
            == PINNED_LLAMA_CPP_COMMIT,
            "genuine harness authoritative anchor changed",
        )
        _require(
            harness.layer38_moe_tape.authenticated_x_down_source
            == (
                f"authenticated_capture_ordinal:{PINNED_L38_X_DOWN_ORDINAL}:"
                "l38_routed_swiglu"
            )
            and harness.suffix_tape.l39_moe.authenticated_x_down_source
            == (
                f"authenticated_capture_ordinal:{PINNED_L39_X_DOWN_ORDINAL}:"
                "l39_routed_swiglu"
            )
            and harness.layer38_moe_tape.authenticated_x_down_available
            and harness.suffix_tape.l39_moe.authenticated_x_down_available,
            "genuine harness exact B1 x_down ordinal binding changed",
        )
        _hex_sha256(
            harness.evidence_binding.capture_manifest_sha256,
            name="genuine capture manifest SHA-256",
        )
        triad = harness.evidence_binding.commit_triad
        _require(triad is not None, "genuine harness commit triad is missing")
        _require(
            triad.source_parent_commit == SOURCE_PARENT_COMMIT
            and triad.source_experiment_head == SOURCE_EXPERIMENT_HEAD
            and triad.parent_source_merge_base == SOURCE_PARENT_COMMIT
            and triad.parent_source_ahead_by == 1
            and triad.parent_source_behind_by == 0
            and triad.new_source_merge_base == SOURCE_EXPERIMENT_HEAD
            and triad.new_experiment_head != SOURCE_EXPERIMENT_HEAD,
            "genuine harness commit triad differs from the pinned lineage",
        )
        _require(
            triad.new_experiment_ahead_by >= 1
            and triad.new_experiment_behind_by == 0,
            "genuine harness new/source commit counts changed",
        )
        _validate_committed_dependencies(
            harness.evidence_binding.dependency_hashes, triad
        )
    _require(
        _canonical_sha256(harness.evidence_binding.payload())
        == harness.evidence_binding.binding_sha256,
        "suffix VJP evidence binding SHA-256 changed",
    )


def _central_scalar_derivative(
    function: Any,
    point: np.ndarray,
    direction: np.ndarray,
    steps: tuple[float, ...],
) -> tuple[float, ...]:
    return tuple(
        float(function(point + step * direction) - function(point - step * direction))
        / (2.0 * step)
        for step in steps
    )


def _finite_difference_records(
    *,
    operation: str,
    check_kind: str,
    sample_index: int,
    coordinate: int | None,
    steps: tuple[float, ...],
    numeric: tuple[float, ...],
    analytic: float,
) -> tuple[FiniteDifferenceStepRecord, ...]:
    _require(len(steps) == len(numeric) and steps, "finite-difference record shape differs")
    absolute = tuple(abs(value - analytic) for value in numeric)
    best_index = min(range(len(steps)), key=lambda index: absolute[index])
    worst_index = max(range(len(steps)), key=lambda index: absolute[index])
    sensitivity = float(max(numeric) - min(numeric))
    relative_defined = analytic != 0.0
    return tuple(
        FiniteDifferenceStepRecord(
            operation=operation,
            check_kind=check_kind,
            sample_index=sample_index,
            coordinate=coordinate,
            step=step,
            numeric_derivative=value,
            analytic_derivative=analytic,
            absolute_error=float(error),
            true_relative_error=(
                float(error / abs(analytic)) if relative_defined else None
            ),
            true_relative_defined=relative_defined,
            selected_best_step=index == best_index,
            selected_worst_step=index == worst_index,
            step_sensitivity_absolute=sensitivity,
        )
        for index, (step, value, error) in enumerate(zip(steps, numeric, absolute))
    )


def audit_bound_margin_vjp(
    harness: SuffixVJPHarness,
    result: MarginVJPResult,
    *,
    random_direction_count: int = 4,
    sampled_coordinate_count: int = 8,
    steps: Sequence[float] = (1.0e-4, 3.0e-5, 1.0e-5),
    seed: int = 20260730,
) -> SuffixVJPAudit:
    """Run bound, deterministic FDs without enabling a pass decision."""

    validate_harness_binding(harness)
    validate_margin_inventory(result, harness=harness)
    for name, value in (
        ("random_direction_count", random_direction_count),
        ("sampled_coordinate_count", sampled_coordinate_count),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    step_values = tuple(float(item) for item in steps)
    _require(
        step_values
        and all(np.isfinite(item) and item > 0.0 for item in step_values),
        "finite-difference steps must be finite and positive",
    )
    suffix = harness.suffix_tape
    layer38 = harness.layer38_moe_tape
    _require(
        sampled_coordinate_count <= suffix.l38_output.size
        and sampled_coordinate_count <= layer38.input_value.size,
        "sampled_coordinate_count exceeds a differentiated input width",
    )
    candidate, competitor = result.candidate, result.competitor

    def suffix_scalar(value: np.ndarray) -> float:
        rebuilt = rebuild_suffix_tape(suffix, l38_output=value)
        return float(
            rebuilt.requested_logits[
                _row_index(rebuilt.static.output_row_ids, candidate, name="candidate")
            ]
            - rebuilt.requested_logits[
                _row_index(rebuilt.static.output_row_ids, competitor, name="competitor")
            ]
        )

    q38 = result.q_layer38_moe_output

    def layer38_scalar(value: np.ndarray) -> float:
        return float(q38 @ rebuild_moe_tape(layer38, input_value=value).output)

    rng = np.random.default_rng(seed)
    records: list[FiniteDifferenceStepRecord] = []
    for sample_index in range(random_direction_count):
        suffix_direction = rng.normal(size=suffix.l38_output.size)
        suffix_direction /= np.linalg.norm(suffix_direction)
        numeric = _central_scalar_derivative(
            suffix_scalar, suffix.l38_output, suffix_direction, step_values
        )
        records.extend(_finite_difference_records(
            operation="suffix_l38_output_to_margin",
            check_kind="random_direction",
            sample_index=sample_index,
            coordinate=None,
            steps=step_values,
            numeric=numeric,
            analytic=float(result.q_layer38_layer_output @ suffix_direction),
        ))
        local_direction = rng.normal(size=layer38.input_value.size)
        local_direction /= np.linalg.norm(local_direction)
        numeric_local = _central_scalar_derivative(
            layer38_scalar, layer38.input_value, local_direction, step_values
        )
        records.extend(_finite_difference_records(
            operation="layer38_moe_input_to_local_scalar",
            check_kind="random_direction",
            sample_index=sample_index,
            coordinate=None,
            steps=step_values,
            numeric=numeric_local,
            analytic=float(result.q_layer38_moe_input @ local_direction),
        ))

    suffix_coordinates = tuple(
        int(item)
        for item in rng.choice(
            suffix.l38_output.size, size=sampled_coordinate_count, replace=False
        )
    )
    layer38_coordinates = tuple(
        int(item)
        for item in rng.choice(
            layer38.input_value.size, size=sampled_coordinate_count, replace=False
        )
    )
    for sample_index, coordinate in enumerate(suffix_coordinates):
        direction = np.zeros_like(suffix.l38_output)
        direction[coordinate] = 1.0
        records.extend(_finite_difference_records(
            operation="suffix_l38_output_to_margin",
            check_kind="sampled_coordinate",
            sample_index=sample_index,
            coordinate=coordinate,
            steps=step_values,
            numeric=_central_scalar_derivative(
                suffix_scalar, suffix.l38_output, direction, step_values
            ),
            analytic=float(result.q_layer38_layer_output[coordinate]),
        ))
    for sample_index, coordinate in enumerate(layer38_coordinates):
        direction = np.zeros_like(layer38.input_value)
        direction[coordinate] = 1.0
        records.extend(_finite_difference_records(
            operation="layer38_moe_input_to_local_scalar",
            check_kind="sampled_coordinate",
            sample_index=sample_index,
            coordinate=coordinate,
            steps=step_values,
            numeric=_central_scalar_derivative(
                layer38_scalar, layer38.input_value, direction, step_values
            ),
            analytic=float(result.q_layer38_moe_input[coordinate]),
        ))

    def maxima(
        *, operation: str, check_kind: str
    ) -> tuple[float, float | None]:
        selected = tuple(
            item
            for item in records
            if item.operation == operation
            and item.check_kind == check_kind
            and item.selected_best_step
        )
        _require(selected, f"finite-difference records missing for {operation}/{check_kind}")
        relative = tuple(
            item.true_relative_error
            for item in selected
            if item.true_relative_defined and item.true_relative_error is not None
        )
        return (
            max(item.absolute_error for item in selected),
            max(relative) if relative else None,
        )

    suffix_dir_abs, suffix_dir_rel = maxima(
        operation="suffix_l38_output_to_margin", check_kind="random_direction"
    )
    suffix_coord_abs, suffix_coord_rel = maxima(
        operation="suffix_l38_output_to_margin", check_kind="sampled_coordinate"
    )
    layer38_dir_abs, layer38_dir_rel = maxima(
        operation="layer38_moe_input_to_local_scalar", check_kind="random_direction"
    )
    layer38_coord_abs, layer38_coord_rel = maxima(
        operation="layer38_moe_input_to_local_scalar",
        check_kind="sampled_coordinate",
    )
    worst = max(records, key=lambda item: item.absolute_error)
    return SuffixVJPAudit(
        candidate=candidate,
        competitor=competitor,
        evidence_binding_sha256=harness.evidence_binding.binding_sha256,
        random_direction_count=random_direction_count,
        sampled_coordinate_count=sampled_coordinate_count,
        steps=step_values,
        step_records=tuple(records),
        worst_operation=worst.operation,
        worst_step=worst.step,
        maximum_step_sensitivity_absolute=max(
            item.step_sensitivity_absolute for item in records
        ),
        suffix_directional_max_absolute_error=suffix_dir_abs,
        suffix_directional_max_relative_error=suffix_dir_rel,
        suffix_coordinate_max_absolute_error=suffix_coord_abs,
        suffix_coordinate_max_relative_error=suffix_coord_rel,
        layer38_moe_directional_max_absolute_error=layer38_dir_abs,
        layer38_moe_directional_max_relative_error=layer38_dir_rel,
        layer38_moe_coordinate_max_absolute_error=layer38_coord_abs,
        layer38_moe_coordinate_max_relative_error=layer38_coord_rel,
    )


def required_vjp_inventory() -> dict[str, Any]:
    return {
        "schema": "rankbounds-suffix-vjp-inventory-v1",
        "implemented": [
            "dm_d_layer39_moe_output",
            "dm_d_layer39_moe_input",
            "dm_d_layer38_layer_output",
            "dm_d_layer38_moe_output",
            "dm_d_layer38_moe_input",
            "layer38_q_moe_aggregate",
            "layer38_q_selected_down_output_equals_weight_times_q",
            "layer39_q_moe_aggregate",
            "layer39_q_selected_down_output_equals_weight_times_q",
            "layer38_39_expert_local_gate_up_down_adjoints",
            "selected_softmax_router_vjp",
            "shared_expert_and_sigmoid_router_vjp",
            "layer39_full_attention_vjp",
            "unrounded_current_kv_continuous_edge",
            "typed_binding_of_all_derivative_controlling_tape_fields",
            "captured_ordinal_exact_b1_x_down_separate_from_continuous_swiglu",
            "post_extraction_full_gguf_reverification",
        ],
        "explicitly_excluded": [
            "layer38_gdn_vjp",
            "literal_float16_cast_derivative",
            "straight_through_estimator",
            "route_set_derivative",
            "gate_a_authorization",
            "empirical_float16_cache_gate_a_reuse_without_alignment_artifact",
        ],
        "explicit_validation_blockers": [
            "sealed_authenticated_genuine_factory_run_not_completed",
            "independent_pytorch_float64_autograd_validation_required",
            "dedicated_vjp_empirical_cache_forward_alignment_artifact_missing",
            "external_authenticated_gate_a_replay_evidence_missing",
        ],
    }


def validate_margin_inventory(
    result: MarginVJPResult, *, harness: SuffixVJPHarness | None = None
) -> None:
    _require(
        result.scientific_use_authorized is False
        and result.gate_a_replay_agreement_passed is False
        and result.evidence_grade == EVIDENCE_GRADE,
        "nominal margin VJP evidence boundary changed",
    )
    _require(result.blocker == PINNED_BLOCKER, "nominal margin VJP blocker changed")
    _hex_sha256(result.harness_binding_sha256, name="harness_binding_sha256")
    _require(
        result.harness_factory_kind
        in (CONTROLLED_FACTORY_KIND, GENUINE_FACTORY_KIND),
        "margin VJP harness factory kind changed",
    )
    if harness is not None:
        validate_harness_binding(harness)
        _require(
            result.harness_binding_sha256
            == harness.evidence_binding.binding_sha256
            and result.harness_factory_kind == harness.factory_kind,
            "margin VJP belongs to a different harness binding",
        )
    for layer_result in (result.layer38_moe, result.layer39_moe):
        expected = np.stack([
            item.routing_weight * layer_result.q_moe_aggregate
            for item in layer_result.expert_local
        ])
        _require(
            np.array_equal(expected, layer_result.q_selected_down_output),
            f"layer {layer_result.layer} selected down adjoints are not weight*q",
        )
        _require(
            np.array_equal(layer_result.q_moe_output, layer_result.q_moe_aggregate),
            f"layer {layer_result.layer} aggregate adjoint identity changed",
        )
    _require(
        result.attention.cache_edge_contract == CACHE_EDGE_CONTRACT,
        "continuous cache-edge contract changed",
    )


def _git_output(arguments: Sequence[str]) -> str:
    repository_root = Path(__file__).resolve().parents[3]
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise GenuineSuffixVJPBlocked(
            f"genuine factory cannot authenticate commit lineage: {error}"
        ) from error
    return completed.stdout.strip()


def _git_bytes(arguments: Sequence[str]) -> bytes:
    repository_root = Path(__file__).resolve().parents[3]
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=repository_root,
            check=True,
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise GenuineSuffixVJPBlocked(
            f"genuine factory cannot read committed dependency bytes: {error}"
        ) from error
    return completed.stdout


def _git_commit(value: object, *, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 40
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise GenuineSuffixVJPBlocked(f"{name} is not a pinned lowercase Git commit")
    return value


def _authenticate_commit_triad(
    requested_new_experiment_head: str | None,
) -> CommitTriad:
    actual_head = _git_commit(_git_output(("rev-parse", "HEAD")), name="actual HEAD")
    requested = (
        actual_head
        if requested_new_experiment_head is None
        else _git_commit(
            requested_new_experiment_head, name="requested new experiment head"
        )
    )
    _require(requested == actual_head, "requested new experiment head differs from checked-out HEAD")
    if requested == SOURCE_EXPERIMENT_HEAD:
        raise GenuineSuffixVJPBlocked(
            "genuine factory requires a committed new experiment head distinct "
            "from the completed source experiment; current work is uncommitted"
        )
    parent_source_merge_base = _git_output(
        ("merge-base", SOURCE_PARENT_COMMIT, SOURCE_EXPERIMENT_HEAD)
    )
    counts = _git_output(
        ("rev-list", "--left-right", "--count", f"{SOURCE_PARENT_COMMIT}...{SOURCE_EXPERIMENT_HEAD}")
    ).split()
    _require(len(counts) == 2, "parent/source Git count output is malformed")
    parent_behind, source_ahead = (int(item) for item in counts)
    new_source_merge_base = _git_output(
        ("merge-base", SOURCE_EXPERIMENT_HEAD, requested)
    )
    new_counts = _git_output(
        ("rev-list", "--left-right", "--count", f"{SOURCE_EXPERIMENT_HEAD}...{requested}")
    ).split()
    _require(len(new_counts) == 2, "source/new Git count output is malformed")
    new_behind, new_ahead = (int(item) for item in new_counts)
    _require(
        parent_source_merge_base == SOURCE_PARENT_COMMIT
        and source_ahead == 1
        and parent_behind == 0,
        "source parent/child relationship is not the pinned one-commit lineage",
    )
    _require(
        new_source_merge_base == SOURCE_EXPERIMENT_HEAD,
        "new experiment head is not a descendant of the source experiment head",
    )
    _require(
        new_ahead >= 1 and new_behind == 0,
        "new experiment commit counts do not describe a strict descendant",
    )
    return CommitTriad(
        source_parent_commit=SOURCE_PARENT_COMMIT,
        source_experiment_head=SOURCE_EXPERIMENT_HEAD,
        new_experiment_head=requested,
        parent_source_merge_base=parent_source_merge_base,
        parent_source_ahead_by=source_ahead,
        parent_source_behind_by=parent_behind,
        new_source_merge_base=new_source_merge_base,
        new_experiment_ahead_by=new_ahead,
        new_experiment_behind_by=new_behind,
    )


def _validate_committed_dependencies(
    dependencies: Sequence[DependencyHash], triad: CommitTriad
) -> None:
    _require(
        _git_output(("rev-parse", "HEAD")) == triad.new_experiment_head,
        "checked-out HEAD changed after genuine harness construction",
    )
    for dependency in dependencies:
        committed = _git_bytes(
            ("show", f"{triad.new_experiment_head}:{dependency.relative_path}")
        )
        _require(
            sha256(committed).hexdigest() == dependency.content_sha256,
            f"local dependency is not pinned to new experiment head: {dependency.relative_path}",
        )


def _captured_route_ids(value: object, *, role: str) -> np.ndarray:
    raw = _vector(value, name=role)
    rounded = np.rint(raw)
    _require(np.array_equal(raw, rounded), f"{role} contains a nonintegral expert ID")
    ids = _integer_vector(rounded.astype(np.int64), name=role)
    _require(len(set(int(item) for item in ids)) == ids.size, f"{role} contains duplicate expert IDs")
    return ids


class GenuineTensorReader(Protocol):
    index: Any

    def read_vector(self, tensor_name: str, *, dtype: Any = np.float64) -> np.ndarray: ...
    def read_rows(
        self,
        tensor_name: str,
        start: int,
        stop: int,
        *,
        expert: int | None = None,
        dtype: Any = np.float64,
    ) -> np.ndarray: ...


def _read_full_matrix(reader: GenuineTensorReader, name: str) -> np.ndarray:
    descriptor = reader.index.tensor(name)
    _require(len(descriptor.dimensions) == 2, f"{name} is not a matrix")
    return reader.read_rows(name, 0, descriptor.dimensions[1], dtype=np.float64)


def _load_genuine_moe_weights(
    reader: GenuineTensorReader, layer: int, selected_ids: Sequence[int]
) -> MoEWeights:
    router = _read_full_matrix(reader, f"blk.{layer}.ffn_gate_inp.weight")
    experts: list[ExpertWeights] = []
    for expert_id in selected_ids:
        projections: dict[str, np.ndarray] = {}
        for projection in ("gate", "up", "down"):
            name = f"blk.{layer}.ffn_{projection}_exps.weight"
            descriptor = reader.index.tensor(name)
            projections[projection] = reader.read_rows(
                name,
                0,
                descriptor.dimensions[1],
                expert=int(expert_id),
                dtype=np.float64,
            )
        experts.append(ExpertWeights(
            expert_id=int(expert_id),
            gate=projections["gate"],
            up=projections["up"],
            down=projections["down"],
        ))
    return MoEWeights(
        router=router,
        selected_experts=tuple(experts),
        shared_router=reader.read_vector(
            f"blk.{layer}.ffn_gate_inp_shexp.weight", dtype=np.float64
        ),
        shared_gate=_read_full_matrix(reader, f"blk.{layer}.ffn_gate_shexp.weight"),
        shared_up=_read_full_matrix(reader, f"blk.{layer}.ffn_up_shexp.weight"),
        shared_down=_read_full_matrix(reader, f"blk.{layer}.ffn_down_shexp.weight"),
    )


def build_genuine_suffix_vjp_harness(
    capture: object,
    reader: GenuineTensorReader,
    *,
    model_binding: object,
    expected_capture_manifest_sha256: str,
    token_position: int,
    requested_output_rows: Sequence[int],
    new_experiment_head: str | None = None,
) -> GenuineSuffixVJPHarness:
    """Build a genuine-input harness while keeping every scientific gate false."""

    # Imports are local to keep controlled tape tests independent of raw-capture
    # and GGUF orchestration dependencies.
    from .genuine_two_layer_replay import (
        EXPECTED_CAPTURE_MAP_SHA256,
        EXPECTED_GRAPH_SHA256,
        ORDINAL_ROLES,
        _attention_sidecar_contracts,
        _validate_model_binding,
        authenticate_model_reader,
        authenticate_arithmetic_metadata,
        authenticate_ordinal_roles,
        ggml_layer39_key_cache,
        ggml_layer39_value_cache,
        ggml_ne0_ne1_to_rows,
        ggml_vector,
    )
    from .raw_capture_assembler import (
        AssembledRawCapture,
        EXPECTED_LLAMA_CPP_COMMIT,
        assemble_raw_capture,
    )

    if not isinstance(capture, AssembledRawCapture):
        raise TypeError("genuine suffix VJP requires AssembledRawCapture")
    commit_triad = _authenticate_commit_triad(new_experiment_head)
    _validate_committed_dependencies(
        _transitive_local_dependency_hashes(), commit_triad
    )
    expected_manifest_sha = _hex_sha256(
        expected_capture_manifest_sha256,
        name="expected_capture_manifest_sha256",
    )
    _require(
        EXPECTED_GRAPH_SHA256 == PINNED_GRAPH_SHA256
        and EXPECTED_CAPTURE_MAP_SHA256 == PINNED_CAPTURE_MAP_SHA256
        and EXPECTED_LLAMA_CPP_COMMIT == PINNED_LLAMA_CPP_COMMIT,
        "imported replay anchors differ from suffix-VJP pinned anchors",
    )
    capture = assemble_raw_capture(
        capture.root,
        expected_manifest_sha256=expected_manifest_sha,
        expected_model_sha256=EXPECTED_MODEL_SHA256,
        expected_llama_cpp_commit=PINNED_LLAMA_CPP_COMMIT,
        expected_capture_map_sha256=PINNED_CAPTURE_MAP_SHA256,
        expected_graph_sha256=PINNED_GRAPH_SHA256,
    )
    _require(capture.replay_readiness == "ready", f"capture replay is blocked: {capture.replay_block_reason}")
    _require(not capture.missing_replay_inputs, f"capture is missing replay inputs: {capture.missing_replay_inputs}")
    _require(token_position in capture.token_positions, "requested token is absent from capture")
    _validate_model_binding(reader, model_binding)
    _require(getattr(model_binding, "sha256", None) == EXPECTED_MODEL_SHA256, "model binding SHA-256 differs")
    authenticate_ordinal_roles(capture, token_position)
    metadata = authenticate_arithmetic_metadata(reader.index)
    row_ids = tuple(int(item) for item in requested_output_rows)
    _require(row_ids and len(set(row_ids)) == len(row_ids), "requested output rows are empty or duplicated")
    _require(all(0 <= item < metadata.vocabulary_rows for item in row_ids), "requested output row is out of range")

    l38_output = ggml_vector(
        capture.load_ordinal(token_position, ORDINAL_ROLES["l38_output"].ordinal),
        role="l38_output",
    )
    l38_moe_input = ggml_vector(
        capture.load_ordinal(token_position, ORDINAL_ROLES["l38_moe_input"].ordinal),
        role="l38_moe_input",
    )
    l38_route = _captured_route_ids(
        ggml_vector(
            capture.load_ordinal(token_position, ORDINAL_ROLES["l38_route"].ordinal),
            role="l38_route",
        ),
        role="l38_route",
    )
    l39_route = _captured_route_ids(
        ggml_vector(
            capture.load_ordinal(token_position, ORDINAL_ROLES["l39_route"].ordinal),
            role="l39_route",
        ),
        role="l39_route",
    )
    l38_route_weights = ggml_vector(
        capture.load_ordinal(token_position, ORDINAL_ROLES["l38_route_weights"].ordinal),
        role="l38_route_weights",
    )
    l39_route_weights = ggml_vector(
        capture.load_ordinal(token_position, ORDINAL_ROLES["l39_route_weights"].ordinal),
        role="l39_route_weights",
    )
    l38_x_down_role = ORDINAL_ROLES["l38_routed_swiglu"]
    l39_x_down_role = ORDINAL_ROLES["l39_routed_swiglu"]
    _require(
        l38_x_down_role.ordinal == PINNED_L38_X_DOWN_ORDINAL
        and l39_x_down_role.ordinal == PINNED_L39_X_DOWN_ORDINAL,
        "captured x_down ordinals differ from pinned suffix-VJP anchors",
    )
    l38_authenticated_x_down = ggml_ne0_ne1_to_rows(
        capture.load_ordinal(token_position, l38_x_down_role.ordinal),
        role="l38_routed_swiglu",
    )
    l39_authenticated_x_down = ggml_ne0_ne1_to_rows(
        capture.load_ordinal(token_position, l39_x_down_role.ordinal),
        role="l39_routed_swiglu",
    )
    _require(
        l38_authenticated_x_down.shape[0] == l38_route.size
        and l39_authenticated_x_down.shape[0] == l39_route.size,
        "captured x_down expert axis does not match captured route order",
    )

    key_record = capture.require_ordinal(
        token_position, ORDINAL_ROLES["l39_key_cache_after"].ordinal
    )
    value_record = capture.require_ordinal(
        token_position, ORDINAL_ROLES["l39_value_cache_after"].ordinal
    )
    key_cache = ggml_layer39_key_cache(
        key_record.load(),
        role="l39_key_cache_after",
        byte_strides=key_record.byte_strides,
    )
    value_cache = ggml_layer39_value_cache(
        value_record.load(),
        role="l39_value_cache_after",
        byte_strides=value_record.byte_strides,
    )
    _require(
        key_cache.dtype == np.dtype(np.float16)
        and value_cache.dtype == np.dtype(np.float16),
        "authenticated prior K/V cache rows are not float16",
    )
    rope, context, mask = _attention_sidecar_contracts(
        capture, token_position, metadata=metadata, key_cache=key_cache
    )
    rope.validate()
    attention_weights = AttentionWeights(
        joint_q_gate=_read_full_matrix(reader, "blk.39.attn_q.weight"),
        key=_read_full_matrix(reader, "blk.39.attn_k.weight"),
        value=_read_full_matrix(reader, "blk.39.attn_v.weight"),
        query_norm=reader.read_vector("blk.39.attn_q_norm.weight", dtype=np.float64),
        key_norm=reader.read_vector("blk.39.attn_k_norm.weight", dtype=np.float64),
        output=_read_full_matrix(reader, "blk.39.attn_output.weight"),
    )
    attention_static = AttentionStaticInputs(
        query_heads=metadata.query_heads,
        kv_heads=metadata.kv_heads,
        head_width=metadata.attention_head_width,
        scale=metadata.attention_scale,
        captured_key_cache_after=key_cache,
        captured_value_cache_after=value_cache,
        write_index=context.write_index,
        active_cache_indices=context.active_cache_indices,
        additive_mask=mask.values,
        rope_pair_indices=rope.pair_indices,
        rope_cosine=rope.cosine,
        rope_sine=rope.sine,
        authenticated_prior_cache_dtype=str(key_cache.dtype),
    )
    output_rows = np.stack([
        reader.read_rows("output.weight", row, row + 1, dtype=np.float64)[0]
        for row in row_ids
    ])
    static = SuffixStaticInputs(
        l39_attention_norm_weight=reader.read_vector(
            "blk.39.attn_norm.weight", dtype=np.float64
        ),
        attention_weights=attention_weights,
        attention_static=attention_static,
        l39_post_attention_norm_weight=reader.read_vector(
            "blk.39.post_attention_norm.weight", dtype=np.float64
        ),
        l39_moe_weights=_load_genuine_moe_weights(reader, 39, l39_route),
        l39_authenticated_route_weights=l39_route_weights,
        l39_authenticated_x_down=l39_authenticated_x_down,
        l39_authenticated_x_down_source=(
            f"authenticated_capture_ordinal:{l39_x_down_role.ordinal}:"
            "l39_routed_swiglu"
        ),
        final_norm_weight=reader.read_vector("output_norm.weight", dtype=np.float64),
        output_row_ids=np.asarray(row_ids, dtype=np.int64),
        output_weight_rows=output_rows,
        rms_epsilon=metadata.rms_epsilon,
    )
    suffix = build_suffix_tape(l38_output, static)
    layer38_moe = build_moe_tape(
        l38_moe_input,
        _load_genuine_moe_weights(reader, 38, l38_route),
        layer=38,
        authenticated_route_weights=l38_route_weights,
        authenticated_x_down=l38_authenticated_x_down,
        authenticated_x_down_source=(
            f"authenticated_capture_ordinal:{l38_x_down_role.ordinal}:"
            "l38_routed_swiglu"
        ),
    )
    selection = capture.manifest.get("capture_selection")
    _require(isinstance(selection, Mapping), "capture selection metadata is missing")
    _require(selection.get("graph_sha256") == EXPECTED_GRAPH_SHA256, "graph SHA-256 differs")
    _require(selection.get("capture_map_sha256") == EXPECTED_CAPTURE_MAP_SHA256, "capture-map SHA-256 differs")
    _require(capture.manifest.get("llama_cpp_commit") == EXPECTED_LLAMA_CPP_COMMIT, "llama.cpp commit differs")
    # Re-hash the full GGUF after all tensor extraction. Stat identity checks
    # alone cannot establish that bytes remained stable throughout the read.
    post_extraction_binding = authenticate_model_reader(reader)
    _require(
        post_extraction_binding.path == getattr(model_binding, "path", None)
        and post_extraction_binding.file_size == getattr(model_binding, "file_size", None)
        and post_extraction_binding.sha256 == getattr(model_binding, "sha256", None)
        and post_extraction_binding.stat_device == getattr(model_binding, "stat_device", None)
        and post_extraction_binding.stat_inode == getattr(model_binding, "stat_inode", None)
        and post_extraction_binding.stat_mtime_ns == getattr(model_binding, "stat_mtime_ns", None),
        "authoritative GGUF changed during suffix VJP tensor extraction",
    )
    implementation_sha = sha256(Path(__file__).read_bytes()).hexdigest()
    evidence_binding = _build_evidence_binding(
        suffix,
        layer38_moe,
        factory_kind=GENUINE_FACTORY_KIND,
        model_sha256=getattr(model_binding, "sha256"),
        capture_manifest_sha256=capture.manifest_sha256,
        graph_sha256=EXPECTED_GRAPH_SHA256,
        capture_map_sha256=EXPECTED_CAPTURE_MAP_SHA256,
        llama_cpp_commit=EXPECTED_LLAMA_CPP_COMMIT,
        implementation_sha256=implementation_sha,
        token_position=token_position,
        commit_triad=commit_triad,
        model_reverified_after_extraction=True,
        post_extraction_model_sha256=post_extraction_binding.sha256,
    )
    harness = GenuineSuffixVJPHarness(
        suffix_tape=suffix,
        layer38_moe_tape=layer38_moe,
        evidence_binding=evidence_binding,
        validation_thresholds=FROZEN_DISABLED_VALIDATION_THRESHOLDS,
        _factory_seal=_AUTHENTICATED_FACTORY_SEAL,
    )
    validate_harness_binding(harness)
    return harness


__all__ = [
    "AttentionForwardTape",
    "AttentionStaticInputs",
    "AttentionVJPResult",
    "AttentionWeights",
    "CACHE_EDGE_CONTRACT",
    "CACHE_FORWARD_ALIGNMENT_ARTIFACT_SCHEMA",
    "CONTROLLED_FACTORY_KIND",
    "ControlledSuffixVJPHarness",
    "CommitTriad",
    "DependencyHash",
    "EVIDENCE_GRADE",
    "EMPIRICAL_CACHE_FORWARD_CONTRACT",
    "EvidenceHashBinding",
    "ExpertLocalAdjoints",
    "ExpertWeights",
    "FROZEN_DISABLED_VALIDATION_THRESHOLDS",
    "FiniteDifferenceStepRecord",
    "GENUINE_FACTORY_KIND",
    "GenuineSuffixVJPBlocked",
    "GenuineSuffixVJPError",
    "GenuineSuffixVJPHarness",
    "MarginVJPResult",
    "MoEForwardTape",
    "MoEVJPResult",
    "MoEWeights",
    "PINNED_BLOCKER",
    "PINNED_EVIDENCE_GRADE",
    "SOURCE_EXPERIMENT_HEAD",
    "SOURCE_PARENT_COMMIT",
    "SuffixForwardTape",
    "SuffixStaticInputs",
    "SuffixVJPAudit",
    "TapeFieldHash",
    "audit_bound_margin_vjp",
    "bind_controlled_suffix_tapes",
    "build_attention_tape",
    "build_genuine_suffix_vjp_harness",
    "build_moe_tape",
    "build_suffix_tape",
    "exact_b1_x_down",
    "rebuild_moe_tape",
    "rebuild_suffix_tape",
    "required_vjp_inventory",
    "reverse_attention",
    "reverse_margin",
    "reverse_margin_batches",
    "reverse_moe",
    "validate_harness_binding",
    "validate_margin_inventory",
]
