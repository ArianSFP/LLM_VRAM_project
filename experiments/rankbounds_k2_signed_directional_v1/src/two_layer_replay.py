"""Trace-driven controlled replay primitives for the layer-38/39 suffix.

Continuous float64 calculations and scalar-order float32 references are
separate contracts.  Neither is silently labelled as empirical llama.cpp
replay: empirical evidence requires ordinal-qualified captured boundaries.
Missing operations, states, caches, or trace roles raise immediately.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from enum import Enum
from hashlib import sha256
from math import sqrt
from typing import Callable, Iterable, Mapping, Protocol

import numpy as np

try:  # Package import in the local repository checkout.
    from .interval_arithmetic import require_finite
    from .swiglu_remainder import silu_value
except ImportError:  # Standalone WORK_DIR mirrored at /workspace/projects.
    from interval_arithmetic import require_finite
    from swiglu_remainder import silu_value


class ReplayError(RuntimeError):
    """Replay cannot continue without inventing an operation or value."""


class MissingReplayBoundaryError(ReplayError):
    """An ordinal-qualified scientific input boundary is absent."""


class ArithmeticContract(str, Enum):
    CONTINUOUS_FLOAT64 = "continuous_dequantized_q8_float64"
    SCALAR_ORDER_FLOAT32_REFERENCE = "controlled_scalar_order_float32_reference"
    CAPTURED_EMPIRICAL_BACKEND = "captured_empirical_backend_boundary"


CONTROLLED_EVIDENCE = "controlled_math_only_not_genuine_replay"
BOUNDARY_COMPARISON_SCHEMA = "rankbounds-boundary-comparison-v2"
SCALE_AWARE_TELEMETRY_SCHEMA = "rankbounds-scale-aware-boundary-telemetry-v1"
CONTROLLED_OPERATION_TELEMETRY_SCHEMA = (
    "rankbounds-controlled-float32-float64-operation-telemetry-v1"
)


def _require_sha256(value: object, *, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase hexadecimal SHA-256")
    return value


def replay_array_content_sha256(value: object) -> str:
    """Hash canonical logical array content including dtype and shape.

    This is deliberately distinct from a raw span hash for a strided GGML
    view.  The payload assembler must first authenticate the raw span, decode
    it stride-aware, and then record this canonical-content hash.
    """

    array = np.asarray(value)
    if array.dtype.hasobject:
        raise TypeError("replay array content hash forbids object dtype")
    header = (
        array.dtype.str
        + "|"
        + ",".join(str(int(dimension)) for dimension in array.shape)
        + "|"
    ).encode("ascii")
    return sha256(header + np.ascontiguousarray(array).tobytes(order="C")).hexdigest()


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


def sigmoid_float64(value: object) -> np.ndarray:
    x = _array(value, name="sigmoid input")
    result = np.empty_like(x)
    positive = x >= 0.0
    result[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    result[~positive] = exp_x / (1.0 + exp_x)
    require_finite(result, what="sigmoid output")
    return result


def softplus_float64(value: object) -> np.ndarray:
    x = _array(value, name="softplus input")
    result = np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))
    require_finite(result, what="softplus output")
    return result


def softmax_float64(value: object) -> np.ndarray:
    x = _vector(value, name="softmax input")
    exponentials = np.exp(x - np.max(x))
    denominator = float(np.sum(exponentials, dtype=np.float64))
    if not np.isfinite(denominator) or denominator <= 0.0:
        raise FloatingPointError("softmax denominator is invalid")
    result = exponentials / denominator
    require_finite(result, what="softmax output")
    return result


def rmsnorm_float64(
    value: object, weight: object, *, epsilon: float, axis: int = -1
) -> np.ndarray:
    x = _array(value, name="RMSNorm input")
    gain = _vector(weight, name="RMSNorm weight")
    eps = float(epsilon)
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError("RMSNorm epsilon must be finite and positive")
    normalized_axis = axis if axis >= 0 else x.ndim + axis
    if not 0 <= normalized_axis < x.ndim:
        raise ValueError("RMSNorm axis is outside the input")
    if x.shape[normalized_axis] != gain.size:
        raise ValueError("RMSNorm weight length differs from normalized axis")
    denominator = np.sqrt(np.mean(x * x, axis=normalized_axis, keepdims=True) + eps)
    shape = [1] * x.ndim
    shape[normalized_axis] = gain.size
    result = x / denominator * gain.reshape(shape)
    require_finite(result, what="RMSNorm output")
    return result


def residual_add_float64(left: object, right: object) -> np.ndarray:
    lhs = _array(left, name="residual left")
    rhs = _array(right, name="residual right")
    if lhs.shape != rhs.shape:
        raise ValueError("residual addition forbids broadcasting")
    result = lhs + rhs
    require_finite(result, what="residual output")
    return result


def linear_float64(weight: object, input_value: object) -> np.ndarray:
    matrix = _matrix(weight, name="linear weight")
    vector = _vector(input_value, name="linear input")
    if matrix.shape[1] != vector.size:
        raise ValueError("linear weight must have shape [output, input]")
    result = matrix @ vector
    require_finite(result, what="linear output")
    return result


def depthwise_causal_conv1d_float64(
    history_and_tokens: object, kernel: object
) -> np.ndarray:
    """GGML SSM-conv order with kernel index zero on the oldest sample.

    ``history_and_tokens`` is ``[kernel_width - 1 + tokens, channels]`` and
    the logical GGUF kernel is ``[channels, kernel_width]``.
    """

    sequence = _matrix(history_and_tokens, name="SSM convolution input")
    weights = _matrix(kernel, name="SSM convolution kernel")
    channels, kernel_width = weights.shape
    if sequence.shape[1] != channels or sequence.shape[0] < kernel_width:
        raise ValueError("SSM convolution input/kernel shapes are inconsistent")
    token_count = sequence.shape[0] - kernel_width + 1
    output = np.empty((token_count, channels), dtype=np.float64)
    for token in range(token_count):
        output[token] = np.sum(
            sequence[token : token + kernel_width].T * weights,
            axis=1,
            dtype=np.float64,
        )
    require_finite(output, what="SSM convolution output")
    return output


def l2_normalize_float64(
    value: object, *, epsilon: float, axis: int = -1
) -> np.ndarray:
    """Observed GGML L2 norm: divide by ``max(sqrt(sum(x^2)), eps)``."""

    x = _array(value, name="L2-normalization input")
    eps = float(epsilon)
    if not np.isfinite(eps) or eps < 0.0:
        raise ValueError("L2-normalization epsilon must be finite and nonnegative")
    normalized_axis = axis if axis >= 0 else x.ndim + axis
    if not 0 <= normalized_axis < x.ndim:
        raise ValueError("L2-normalization axis is outside the input")
    norms = np.sqrt(np.sum(x * x, axis=normalized_axis, keepdims=True))
    denominator = np.maximum(norms, eps)
    if np.any(denominator == 0.0):
        raise ReplayError("L2 normalization has a zero denominator")
    result = x / denominator
    require_finite(result, what="L2-normalization output")
    return result


@dataclass(frozen=True)
class PreparedGatedDeltaInputs:
    query: np.ndarray
    key: np.ndarray
    value: np.ndarray
    log_decay: np.ndarray
    beta: np.ndarray
    convolution_silu: np.ndarray
    evidence: str = CONTROLLED_EVIDENCE


def prepare_gated_delta_inputs_float64(
    convolution_output_raw: object,
    alpha_logits: object,
    beta_logits: object,
    dt_bias: object,
    state_decay_a: object,
    *,
    key_heads: int,
    value_heads: int,
    head_width: int,
    l2_epsilon: float,
) -> PreparedGatedDeltaInputs:
    """Apply the observed SiLU/split/L2/control path before GDN state update."""

    raw = _matrix(convolution_output_raw, name="raw SSM convolution output")
    for name, count in (("key_heads", key_heads), ("value_heads", value_heads), ("head_width", head_width)):
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError(f"{name} must be a positive integer")
    expected_width = 2 * key_heads * head_width + value_heads * head_width
    if raw.shape[1] != expected_width:
        raise ValueError("raw SSM convolution width differs from declared head geometry")
    alpha = _matrix(alpha_logits, name="GDN alpha logits")
    beta_input = _matrix(beta_logits, name="GDN beta logits")
    if alpha.shape != (raw.shape[0], value_heads) or beta_input.shape != alpha.shape:
        raise ValueError("GDN alpha/beta logits must have [tokens, value_heads]")
    dt = _vector(dt_bias, name="GDN dt bias")
    decay_a = _vector(state_decay_a, name="GDN state decay A")
    if dt.size != value_heads or decay_a.size != value_heads:
        raise ValueError("GDN dt/A vectors must match value-head count")
    activated = silu_value(raw)
    key_values = key_heads * head_width
    query = activated[:, :key_values].reshape(raw.shape[0], key_heads, head_width)
    key = activated[:, key_values : 2 * key_values].reshape(
        raw.shape[0], key_heads, head_width
    )
    value = activated[:, 2 * key_values :].reshape(
        raw.shape[0], value_heads, head_width
    )
    query = l2_normalize_float64(query, epsilon=l2_epsilon, axis=-1)
    key = l2_normalize_float64(key, epsilon=l2_epsilon, axis=-1)
    log_decay = softplus_float64(alpha + dt[None, :]) * decay_a[None, :]
    beta_value = sigmoid_float64(beta_input)
    require_finite(
        query, key, value, log_decay, beta_value, what="prepared GDN inputs"
    )
    return PreparedGatedDeltaInputs(
        query=query,
        key=key,
        value=value,
        log_decay=log_decay,
        beta=beta_value,
        convolution_silu=activated,
    )


@dataclass(frozen=True)
class GatedDeltaPostprocessResult:
    normalized: np.ndarray
    gated: np.ndarray
    projected: np.ndarray
    evidence: str = CONTROLLED_EVIDENCE


def gated_delta_postprocess_float64(
    gdn_output: object,
    z_gate: object,
    norm_weight: object,
    output_weight: object,
    *,
    epsilon: float,
) -> GatedDeltaPostprocessResult:
    core = _array(gdn_output, name="GDN core output", ndim=3)
    z = _array(z_gate, name="GDN z gate", ndim=3)
    if core.shape != z.shape:
        raise ValueError("GDN core output and z gate shapes differ")
    normalized = rmsnorm_float64(core, norm_weight, epsilon=epsilon, axis=-1)
    gated = normalized * silu_value(z)
    matrix = _matrix(output_weight, name="GDN output projection")
    if matrix.shape[1] != gated.shape[1] * gated.shape[2]:
        raise ValueError("GDN output projection input width differs from flattened heads")
    projected = np.stack(
        [matrix @ gated[token].reshape(-1) for token in range(gated.shape[0])],
        axis=0,
    )
    require_finite(projected, what="GDN postprocessed output")
    return GatedDeltaPostprocessResult(normalized, gated, projected)


@dataclass(frozen=True)
class PreparedFullAttentionInputs:
    query_pre_rope: np.ndarray
    query_gate: np.ndarray
    key_pre_rope: np.ndarray
    value: np.ndarray
    evidence: str = CONTROLLED_EVIDENCE


def prepare_full_attention_inputs_float64(
    joint_query_gate_projection: object,
    key_projection: object,
    value_projection: object,
    query_norm_weight: object,
    key_norm_weight: object,
    *,
    query_heads: int,
    kv_heads: int,
    head_width: int,
    rms_epsilon: float,
) -> PreparedFullAttentionInputs:
    """Split and normalize layer-39 Q/gate/K/V before authenticated IMRoPE."""

    joint = _vector(joint_query_gate_projection, name="joint query/gate projection")
    key_flat = _vector(key_projection, name="key projection")
    value_flat = _vector(value_projection, name="value projection")
    for name, count in (("query_heads", query_heads), ("kv_heads", kv_heads), ("head_width", head_width)):
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if joint.size != 2 * query_heads * head_width:
        raise ValueError("joint query/gate projection has the wrong width")
    if key_flat.size != kv_heads * head_width or value_flat.size != key_flat.size:
        raise ValueError("K/V projections have the wrong width")
    split = joint.reshape(query_heads, 2, head_width)
    query = rmsnorm_float64(
        split[:, 0, :], query_norm_weight, epsilon=rms_epsilon, axis=-1
    )
    key = rmsnorm_float64(
        key_flat.reshape(kv_heads, head_width),
        key_norm_weight,
        epsilon=rms_epsilon,
        axis=-1,
    )
    return PreparedFullAttentionInputs(
        query_pre_rope=query,
        query_gate=split[:, 1, :].copy(),
        key_pre_rope=key,
        value=value_flat.reshape(kv_heads, head_width).copy(),
    )


def apply_authenticated_rope_float64(
    value: object,
    pair_indices: object,
    cosine: object,
    sine: object,
) -> np.ndarray:
    """Apply explicitly supplied disjoint rotary pairs and factors.

    This avoids guessing Qwen IMRoPE sections or position semantics.  Genuine
    replay must derive ``pair_indices/cosine/sine`` from the authenticated
    graph/backend metadata.
    """

    x = _matrix(value, name="pre-RoPE heads")
    pairs = np.asarray(pair_indices)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not np.issubdtype(pairs.dtype, np.integer):
        raise ValueError("rotary pair indices must be an integer [pairs, 2] matrix")
    pairs = pairs.astype(np.int64)
    if np.any(pairs < 0) or np.any(pairs >= x.shape[1]):
        raise IndexError("rotary pair index is outside head width")
    flattened = pairs.reshape(-1)
    if len(set(int(index) for index in flattened)) != flattened.size:
        raise ValueError("rotary coordinate pairs must be disjoint")
    cos = np.asarray(cosine, dtype=np.float64)
    sin = np.asarray(sine, dtype=np.float64)
    expected_shapes = ((pairs.shape[0],), (x.shape[0], pairs.shape[0]))
    if cos.shape not in expected_shapes or sin.shape != cos.shape:
        raise ValueError("rotary cosine/sine factors have the wrong shape")
    require_finite(cos, sin, what="rotary factors")
    cos = np.broadcast_to(cos, (x.shape[0], pairs.shape[0]))
    sin = np.broadcast_to(sin, (x.shape[0], pairs.shape[0]))
    result = x.copy()
    left = x[:, pairs[:, 0]]
    right = x[:, pairs[:, 1]]
    result[:, pairs[:, 0]] = left * cos - right * sin
    result[:, pairs[:, 1]] = left * sin + right * cos
    require_finite(result, what="post-RoPE heads")
    return result


@dataclass(frozen=True)
class AuthenticatedRoPEInputs:
    """Explicit rotary inputs whose source payload was authenticated upstream.

    ``source_sha256`` identifies the immutable provenance record or captured
    leaf payload that authenticated the position-dependent factors.  This
    object deliberately has no constructor that derives factors from guessed
    model defaults.
    """

    absolute_position: int
    position_input: np.ndarray
    cache_position_coordinate: int
    position_input_content_sha256: str
    pair_indices: np.ndarray
    cosine: np.ndarray
    sine: np.ndarray
    source_sha256: str

    def validate(self) -> None:
        if (
            isinstance(self.absolute_position, bool)
            or not isinstance(self.absolute_position, int)
            or self.absolute_position < 0
        ):
            raise ValueError("RoPE absolute position must be a nonnegative integer")
        _require_sha256(self.source_sha256, name="RoPE source_sha256")
        position_input = np.asarray(self.position_input)
        if position_input.size == 0 or not np.issubdtype(
            position_input.dtype, np.integer
        ):
            raise ValueError("authenticated RoPE position input must be a nonempty integer array")
        if (
            isinstance(self.cache_position_coordinate, bool)
            or not isinstance(self.cache_position_coordinate, int)
            or not 0 <= self.cache_position_coordinate < position_input.size
        ):
            raise ValueError("RoPE cache-position coordinate is outside position input")
        if (
            int(position_input.reshape(-1)[self.cache_position_coordinate])
            != self.absolute_position
        ):
            raise ReplayError(
                "authenticated RoPE position input does not encode cache position"
            )
        _require_sha256(
            self.position_input_content_sha256,
            name="RoPE position-input content SHA-256",
        )
        if replay_array_content_sha256(position_input) != self.position_input_content_sha256:
            raise ReplayError("authenticated RoPE position-input content hash mismatch")
        pairs = np.asarray(self.pair_indices)
        if (
            pairs.ndim != 2
            or pairs.shape[1] != 2
            or not np.issubdtype(pairs.dtype, np.integer)
        ):
            raise ValueError("authenticated RoPE pairs must be an integer [pairs, 2] matrix")
        # Head-independent factors are intentional: one authenticated IMRoPE
        # position contract must apply to both the 16 Q heads and two K heads.
        cosine = np.asarray(self.cosine)
        sine = np.asarray(self.sine)
        if cosine.shape != (pairs.shape[0],) or sine.shape != cosine.shape:
            raise ValueError("authenticated RoPE factors must be head-independent vectors")
        require_finite(cosine, sine, what="authenticated RoPE factors")


def apply_authenticated_rope_inputs_float64(
    value: object,
    inputs: AuthenticatedRoPEInputs,
    *,
    expected_absolute_position: int,
) -> np.ndarray:
    """Apply a checked position-bound RoPE contract, never inferred defaults."""

    if not isinstance(inputs, AuthenticatedRoPEInputs):
        raise TypeError("genuine replay requires AuthenticatedRoPEInputs")
    inputs.validate()
    if inputs.absolute_position != expected_absolute_position:
        raise ReplayError(
            "authenticated RoPE position differs from attention context position"
        )
    return apply_authenticated_rope_float64(
        value,
        inputs.pair_indices,
        inputs.cosine,
        inputs.sine,
    )


def gdn_captured_state_to_logical_float64(value: object) -> np.ndarray:
    """Convert pinned GGML captured storage ``[..., j, i]`` to ``[..., i, j]``.

    The CPU ``GATED_DELTA_NET`` kernel stores ``s_out[j*S_v + i] = S[i][j]``.
    A canonical NumPy array decoded from the GGML tensor is consequently
    transposed relative to the matrix expressions used by the replay kernel.
    This explicit adapter prevents a symmetric/zero fixture from hiding that
    orientation difference.
    """

    captured = _array(value, name="captured transposed GDN state")
    if captured.ndim not in (3, 4) or captured.shape[-1] != captured.shape[-2]:
        raise ValueError(
            "captured GDN state must be [heads,j,i] or [snapshots,heads,j,i]"
        )
    logical = np.swapaxes(captured, -1, -2).copy()
    require_finite(logical, what="logical GDN state")
    return logical


def gdn_logical_state_to_captured_float64(value: object) -> np.ndarray:
    """Convert logical ``[..., i, j]`` state back to pinned captured storage."""

    logical = _array(value, name="logical GDN state")
    if logical.ndim not in (3, 4) or logical.shape[-1] != logical.shape[-2]:
        raise ValueError(
            "logical GDN state must be [heads,i,j] or [snapshots,heads,i,j]"
        )
    captured = np.swapaxes(logical, -1, -2).copy()
    require_finite(captured, what="captured transposed GDN state")
    return captured


@dataclass(frozen=True)
class GatedDeltaNetResult:
    output: np.ndarray
    final_state: np.ndarray
    newest_first_state_snapshots: np.ndarray
    arithmetic_contract: ArithmeticContract
    evidence: str = CONTROLLED_EVIDENCE


def _gdn_inputs(
    query: object,
    key: object,
    value: object,
    log_decay: object,
    beta: object,
    state: object,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q = _array(query, name="GDN query", ndim=3)
    k = _array(key, name="GDN key", ndim=3)
    v = _array(value, name="GDN value", ndim=3)
    s = _array(state, name="GDN state", ndim=3)
    if q.shape != k.shape:
        raise ValueError("GDN q/k must share [tokens, key_heads, width]")
    if q.shape[0] != v.shape[0] or q.shape[2] != v.shape[2]:
        raise ValueError("GDN q/k/v token counts and widths must agree")
    if v.shape[1] % q.shape[1] != 0:
        raise ValueError("GDN value heads must be a multiple of key/query heads")
    if s.shape != (v.shape[1], v.shape[2], v.shape[2]):
        raise ValueError("GDN state must have shape [value_heads, width, width]")
    g = np.asarray(log_decay, dtype=np.float64)
    if g.shape not in ((v.shape[0], v.shape[1]), v.shape):
        raise ValueError("GDN log decay must be scalar-per-head or coordinate-per-head")
    b = np.asarray(beta, dtype=np.float64)
    if b.shape != (v.shape[0], v.shape[1]):
        raise ValueError("GDN beta must have shape [tokens, heads]")
    require_finite(g, b, what="GDN gate/beta")
    return q, k, v, g, b, s


def gated_delta_net_float64(
    query: object,
    key: object,
    value: object,
    log_decay: object,
    beta: object,
    state: object,
    *,
    snapshot_count: int = 1,
) -> GatedDeltaNetResult:
    """Continuous form of the observed ``GGML_OP_GATED_DELTA_NET`` update."""

    q, k, v, g, b, initial = _gdn_inputs(query, key, value, log_decay, beta, state)
    if isinstance(snapshot_count, bool) or not isinstance(snapshot_count, int) or snapshot_count <= 0:
        raise ValueError("snapshot_count must be a positive integer")
    current = initial.copy()
    output = np.empty_like(v)
    chronological: list[np.ndarray] = []
    scale = 1.0 / sqrt(float(q.shape[2]))
    for token in range(v.shape[0]):
        for head in range(v.shape[1]):
            key_head = head % q.shape[1]
            if g.ndim == 2:
                current[head] *= np.exp(g[token, head])
            else:
                current[head] *= np.exp(g[token, head])[:, None]
            prediction = k[token, key_head] @ current[head]
            delta = (v[token, head] - prediction) * b[token, head]
            current[head] += np.outer(k[token, key_head], delta)
            output[token, head] = (q[token, key_head] @ current[head]) * scale
        chronological.append(current.copy())
    snapshots = np.stack(
        list(reversed(chronological[-min(snapshot_count, len(chronological)) :])),
        axis=0,
    )
    require_finite(output, current, snapshots, what="continuous GDN result")
    return GatedDeltaNetResult(
        output=output,
        final_state=current,
        newest_first_state_snapshots=snapshots,
        arithmetic_contract=ArithmeticContract.CONTINUOUS_FLOAT64,
    )


def gated_delta_net_scalar_float32_reference(
    query: object,
    key: object,
    value: object,
    log_decay: object,
    beta: object,
    state: object,
    *,
    snapshot_count: int = 1,
) -> GatedDeltaNetResult:
    """Explicit scalar-order float32 reference, distinct from backend evidence."""

    q64, k64, v64, g64, b64, s64 = _gdn_inputs(
        query, key, value, log_decay, beta, state
    )
    if isinstance(snapshot_count, bool) or not isinstance(snapshot_count, int) or snapshot_count <= 0:
        raise ValueError("snapshot_count must be a positive integer")
    q, k, v, g, b, current = (
        q64.astype(np.float32),
        k64.astype(np.float32),
        v64.astype(np.float32),
        g64.astype(np.float32),
        b64.astype(np.float32),
        s64.astype(np.float32),
    )
    output = np.empty_like(v)
    chronological: list[np.ndarray] = []
    width = q.shape[2]
    scale = np.float32(1.0 / np.sqrt(np.float32(width)))
    for token in range(v.shape[0]):
        for head in range(v.shape[1]):
            key_head = head % q.shape[1]
            if g.ndim == 2:
                decay = np.float32(np.exp(g[token, head]))
                for row in range(width):
                    for column in range(width):
                        current[head, row, column] = np.float32(
                            current[head, row, column] * decay
                        )
            else:
                for row in range(width):
                    decay = np.float32(np.exp(g[token, head, row]))
                    for column in range(width):
                        current[head, row, column] = np.float32(
                            current[head, row, column] * decay
                        )
            delta = np.empty(width, dtype=np.float32)
            for column in range(width):
                total = np.float32(0.0)
                for row in range(width):
                    total = np.float32(
                        total
                        + np.float32(
                            current[head, row, column] * k[token, key_head, row]
                        )
                    )
                delta[column] = np.float32(
                    np.float32(v[token, head, column] - total) * b[token, head]
                )
            for row in range(width):
                for column in range(width):
                    current[head, row, column] = np.float32(
                        current[head, row, column]
                            + np.float32(k[token, key_head, row] * delta[column])
                    )
            for column in range(width):
                total = np.float32(0.0)
                for row in range(width):
                    total = np.float32(
                        total
                        + np.float32(
                            current[head, row, column] * q[token, key_head, row]
                        )
                    )
                output[token, head, column] = np.float32(total * scale)
        chronological.append(current.copy())
    snapshots = np.stack(
        list(reversed(chronological[-min(snapshot_count, len(chronological)) :])),
        axis=0,
    )
    return GatedDeltaNetResult(
        output=output,
        final_state=current,
        newest_first_state_snapshots=snapshots,
        arithmetic_contract=ArithmeticContract.SCALAR_ORDER_FLOAT32_REFERENCE,
    )


@dataclass(frozen=True)
class FullAttentionStepResult:
    key_cache: np.ndarray
    value_cache: np.ndarray
    probabilities: np.ndarray
    pregate_heads: np.ndarray
    gated_heads: np.ndarray
    projected_output: np.ndarray | None
    arithmetic_contract: ArithmeticContract = ArithmeticContract.CONTINUOUS_FLOAT64
    evidence: str = CONTROLLED_EVIDENCE


@dataclass(frozen=True)
class AuthenticatedAttentionContext:
    """Position/write-index contract authenticated by immutable trace metadata.

    ``active_cache_indices`` describes the physical slots consumed by this
    one-token attention step; it prevents the replay from silently assuming a
    contiguous prefix or inventing a cache mask.  ``source_sha256`` binds the
    values to the upstream authenticated metadata record.
    """

    absolute_position: int
    context_length: int
    cache_capacity: int
    storage_cache_capacity: int
    write_index: int
    active_cache_indices: tuple[int, ...]
    context_length_input: np.ndarray
    context_length_input_content_sha256: str
    key_cache_write_indices: np.ndarray
    key_cache_write_indices_content_sha256: str
    value_cache_write_indices: np.ndarray
    value_cache_write_indices_content_sha256: str
    source_sha256: str

    def validate(
        self, *, observed_cache_capacity: int, observed_kv_feature_count: int
    ) -> None:
        integer_fields = {
            "absolute_position": self.absolute_position,
            "context_length": self.context_length,
            "cache_capacity": self.cache_capacity,
            "storage_cache_capacity": self.storage_cache_capacity,
            "write_index": self.write_index,
        }
        for name, value in integer_fields.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"attention {name} must be an integer")
        if self.absolute_position < 0 or self.write_index < 0:
            raise ValueError("attention absolute position/write index cannot be negative")
        if (
            self.context_length <= 0
            or self.cache_capacity <= 0
            or self.storage_cache_capacity <= 0
        ):
            raise ValueError("attention context/cache capacities must be positive")
        if self.cache_capacity != observed_cache_capacity:
            raise ReplayError(
                "authenticated cache capacity differs from captured post-update cache"
            )
        if self.context_length > self.cache_capacity:
            raise ValueError("attention context length exceeds cache capacity")
        if self.write_index >= self.cache_capacity:
            raise ValueError("attention write index exceeds cache capacity")
        if self.write_index >= self.storage_cache_capacity:
            raise ValueError("attention write index exceeds storage cache capacity")
        if not isinstance(self.active_cache_indices, tuple) or any(
            isinstance(index, bool) or not isinstance(index, int)
            for index in self.active_cache_indices
        ):
            raise ValueError("active cache indices must be an integer tuple")
        if len(self.active_cache_indices) != self.context_length:
            raise ReplayError(
                "authenticated active-cache count differs from context length"
            )
        if tuple(sorted(self.active_cache_indices)) != self.active_cache_indices:
            raise ValueError("active cache indices must be strictly increasing")
        if len(set(self.active_cache_indices)) != len(self.active_cache_indices):
            raise ValueError("active cache indices must be unique")
        if any(index < 0 or index >= self.cache_capacity for index in self.active_cache_indices):
            raise ValueError("active cache index exceeds cache capacity")
        if self.write_index not in self.active_cache_indices:
            raise ReplayError("current write index is absent from authenticated active cache")
        if self.context_length > self.absolute_position + 1:
            raise ReplayError("context length is impossible for the authenticated position")
        _require_sha256(self.source_sha256, name="attention context source_sha256")

        context_input = np.asarray(self.context_length_input)
        if context_input.size != 1 or not np.issubdtype(context_input.dtype, np.integer):
            raise ValueError("exact context-length input must be a scalar integer array")
        if int(context_input.reshape(-1)[0]) != self.context_length:
            raise ReplayError("exact context-length input differs from declared context")
        _require_sha256(
            self.context_length_input_content_sha256,
            name="context-length input content SHA-256",
        )
        if (
            replay_array_content_sha256(context_input)
            != self.context_length_input_content_sha256
        ):
            raise ReplayError("exact context-length input content hash mismatch")

        key_indices = np.asarray(self.key_cache_write_indices)
        value_indices = np.asarray(self.value_cache_write_indices)
        if key_indices.size != 1 or not np.issubdtype(key_indices.dtype, np.integer):
            raise ValueError("exact K-cache write indices must contain one integer")
        if value_indices.size != observed_kv_feature_count or not np.issubdtype(
            value_indices.dtype, np.integer
        ):
            raise ValueError(
                "exact V-cache write indices must contain one integer per KV feature"
            )
        if int(key_indices.reshape(-1)[0]) != self.write_index:
            raise ReplayError("exact K-cache write index differs from declared write row")
        expected_value_indices = (
            np.arange(observed_kv_feature_count, dtype=np.int64)
            * self.storage_cache_capacity
            + self.write_index
        )
        if not np.array_equal(
            value_indices.reshape(-1).astype(np.int64), expected_value_indices
        ):
            raise ReplayError(
                "exact V-cache write indices do not encode the declared write row"
            )
        for name, array, declared_hash in (
            (
                "K-cache write indices",
                key_indices,
                self.key_cache_write_indices_content_sha256,
            ),
            (
                "V-cache write indices",
                value_indices,
                self.value_cache_write_indices_content_sha256,
            ),
        ):
            _require_sha256(declared_hash, name=f"{name} content SHA-256")
            if replay_array_content_sha256(array) != declared_hash:
                raise ReplayError(f"exact {name} content hash mismatch")


@dataclass(frozen=True)
class AuthenticatedAttentionMask:
    """Explicit mask payload bound to an authenticated absolute position."""

    absolute_position: int
    values: np.ndarray
    values_content_sha256: str
    source_sha256: str

    def validate(self, *, expected_absolute_position: int) -> None:
        if (
            isinstance(self.absolute_position, bool)
            or not isinstance(self.absolute_position, int)
            or self.absolute_position < 0
        ):
            raise ValueError("attention-mask absolute position must be nonnegative")
        if self.absolute_position != expected_absolute_position:
            raise ReplayError(
                "authenticated attention-mask position differs from cache context"
            )
        _require_sha256(self.source_sha256, name="attention mask source_sha256")
        raw = np.asarray(self.values)
        if not np.issubdtype(raw.dtype, np.floating) or raw.size == 0:
            raise ValueError("authenticated attention mask must be a nonempty float array")
        if np.any(np.isnan(raw)) or np.any(raw == np.inf):
            raise ValueError("authenticated attention mask may contain finite values or -inf")
        _require_sha256(
            self.values_content_sha256,
            name="attention-mask content SHA-256",
        )
        if replay_array_content_sha256(raw) != self.values_content_sha256:
            raise ReplayError("authenticated attention-mask content hash mismatch")


def _explicit_attention_mask(
    additive_mask: object,
    *,
    query_heads: int,
    cache_capacity: int,
    active_cache_indices: tuple[int, ...] | None = None,
) -> np.ndarray:
    if additive_mask is None:
        raise MissingReplayBoundaryError(
            "genuine attention replay requires an authenticated additive mask"
        )
    raw_mask = np.asarray(additive_mask, dtype=np.float64)
    if raw_mask.shape == (cache_capacity,):
        mask = np.broadcast_to(raw_mask, (query_heads, cache_capacity))
    elif raw_mask.shape == (query_heads, cache_capacity):
        mask = raw_mask
    else:
        raise ValueError("attention mask has the wrong shape")
    if np.any(np.isnan(mask)) or np.any(mask == np.inf):
        raise ValueError("attention mask may contain finite values or -inf only")
    if active_cache_indices is not None:
        active = np.zeros(cache_capacity, dtype=bool)
        active[np.asarray(active_cache_indices, dtype=np.int64)] = True
        if np.any(~np.isneginf(mask[:, ~active])):
            raise ReplayError(
                "authenticated attention mask does not hide every inactive cache slot"
            )
        if np.any(~np.isfinite(mask[:, active])):
            raise ReplayError(
                "authenticated attention mask hides an active one-token cache slot"
            )
    return mask


def _full_attention_from_cache_float64(
    query_post_norm_rope: object,
    key_cache: object,
    value_cache: object,
    *,
    scale: float,
    additive_mask: object,
    active_cache_indices: tuple[int, ...] | None,
    query_gate: object | None,
    output_weight: object | None,
) -> FullAttentionStepResult:
    q = _matrix(query_post_norm_rope, name="post-RoPE query")
    keys = _array(key_cache, name="post-update key cache", ndim=3)
    values = _array(value_cache, name="post-update value cache", ndim=3)
    if keys.shape != values.shape:
        raise ValueError("attention K/V cache shapes differ")
    if q.shape[1] != keys.shape[2] or q.shape[0] % keys.shape[0] != 0:
        raise ValueError("query heads must be an integer multiple of KV heads")
    attention_scale = float(scale)
    if not np.isfinite(attention_scale) or attention_scale <= 0.0:
        raise ValueError("attention scale must be finite and positive")
    sequence_length = keys.shape[1]
    mask = _explicit_attention_mask(
        additive_mask,
        query_heads=q.shape[0],
        cache_capacity=sequence_length,
        active_cache_indices=active_cache_indices,
    )
    group_size = q.shape[0] // keys.shape[0]
    probabilities = np.empty((q.shape[0], sequence_length), dtype=np.float64)
    pregate = np.empty_like(q)
    for query_head in range(q.shape[0]):
        kv_head = query_head // group_size
        logits = keys[kv_head] @ q[query_head] * attention_scale + mask[query_head]
        if np.all(np.isneginf(logits)):
            raise ReplayError("attention row is fully masked")
        finite_logits = logits[np.isfinite(logits)]
        if finite_logits.size == 0:
            raise ReplayError("attention row has no finite unmasked logit")
        exponentials = np.exp(logits - np.max(finite_logits))
        denominator = float(np.sum(exponentials, dtype=np.float64))
        if not np.isfinite(denominator) or denominator <= 0.0:
            raise ReplayError("attention softmax denominator is invalid")
        probabilities[query_head] = exponentials / denominator
        pregate[query_head] = probabilities[query_head] @ values[kv_head]
    if query_gate is None:
        gated = pregate.copy()
    else:
        gate = _matrix(query_gate, name="query gate")
        if gate.shape != pregate.shape:
            raise ValueError("query gate must match attention head output")
        gated = pregate * sigmoid_float64(gate)
    projected: np.ndarray | None = None
    if output_weight is not None:
        projected = linear_float64(output_weight, gated.reshape(-1))
    require_finite(
        keys,
        values,
        probabilities,
        pregate,
        gated,
        *(tuple() if projected is None else (projected,)),
        what="full attention result",
    )
    return FullAttentionStepResult(
        key_cache=keys,
        value_cache=values,
        probabilities=probabilities,
        pregate_heads=pregate,
        gated_heads=gated,
        projected_output=projected,
    )


def full_attention_kv_step_float64(
    query_post_norm_rope: object,
    key_post_norm_rope: object,
    value_current: object,
    key_cache_before: object,
    value_cache_before: object,
    *,
    scale: float,
    query_gate: object | None = None,
    additive_mask: object | None = None,
    output_weight: object | None = None,
) -> FullAttentionStepResult:
    """Controlled pre-update-cache GQA primitive.

    This helper is retained for small deterministic math tests.  It does not
    match layer 39's captured graph and is never called by the genuine trace
    entry point; in particular, its optional zero mask is not scientific
    evidence.  Genuine trace replay uses
    :func:`full_attention_post_update_kv_float64` with an explicit mask and
    authenticated context.
    """

    q = _matrix(query_post_norm_rope, name="post-RoPE query")
    k = _matrix(key_post_norm_rope, name="post-RoPE key")
    v = _matrix(value_current, name="current value")
    past_k = _array(key_cache_before, name="key cache before", ndim=3)
    past_v = _array(value_cache_before, name="value cache before", ndim=3)
    if k.shape != v.shape or past_k.shape != past_v.shape:
        raise ValueError("attention K/V shapes differ")
    if past_k.shape[0] != k.shape[0] or past_k.shape[2] != k.shape[1]:
        raise ValueError("current K/V do not match cache geometry")
    if q.shape[1] != k.shape[1] or q.shape[0] % k.shape[0] != 0:
        raise ValueError("query heads must be an integer multiple of KV heads")
    attention_scale = float(scale)
    if not np.isfinite(attention_scale) or attention_scale <= 0.0:
        raise ValueError("attention scale must be finite and positive")
    key_cache = np.concatenate([past_k, k[:, None, :]], axis=1)
    value_cache = np.concatenate([past_v, v[:, None, :]], axis=1)
    sequence_length = key_cache.shape[1]
    if additive_mask is None:
        mask = np.zeros((q.shape[0], sequence_length), dtype=np.float64)
    else:
        raw_mask = np.asarray(additive_mask, dtype=np.float64)
        if raw_mask.shape == (sequence_length,):
            mask = np.broadcast_to(raw_mask, (q.shape[0], sequence_length))
        elif raw_mask.shape == (q.shape[0], sequence_length):
            mask = raw_mask
        else:
            raise ValueError("attention mask has the wrong shape")
        if np.any(np.isnan(mask)) or np.any(mask == np.inf):
            raise ValueError("attention mask may contain finite values or -inf only")
    group_size = q.shape[0] // k.shape[0]
    probabilities = np.empty((q.shape[0], sequence_length), dtype=np.float64)
    pregate = np.empty_like(q)
    for query_head in range(q.shape[0]):
        kv_head = query_head // group_size
        logits = key_cache[kv_head] @ q[query_head] * attention_scale + mask[query_head]
        if np.all(np.isneginf(logits)):
            raise ReplayError("attention row is fully masked")
        finite_logits = logits[np.isfinite(logits)]
        if finite_logits.size == 0:
            raise ReplayError("attention row has no finite unmasked logit")
        exponentials = np.exp(logits - np.max(finite_logits))
        denominator = float(np.sum(exponentials, dtype=np.float64))
        if not np.isfinite(denominator) or denominator <= 0.0:
            raise ReplayError("attention softmax denominator is invalid")
        probs = exponentials / denominator
        probabilities[query_head] = probs
        pregate[query_head] = probs @ value_cache[kv_head]
    if query_gate is None:
        gated = pregate.copy()
    else:
        gate = _matrix(query_gate, name="query gate")
        if gate.shape != pregate.shape:
            raise ValueError("query gate must match attention head output")
        gated = pregate * sigmoid_float64(gate)
    projected: np.ndarray | None = None
    if output_weight is not None:
        projected = linear_float64(output_weight, gated.reshape(-1))
    require_finite(
        key_cache, value_cache, probabilities, pregate, gated,
        *(tuple() if projected is None else (projected,)),
        what="full attention result",
    )
    return FullAttentionStepResult(
        key_cache=key_cache,
        value_cache=value_cache,
        probabilities=probabilities,
        pregate_heads=pregate,
        gated_heads=gated,
        projected_output=projected,
    )


def full_attention_post_update_kv_float64(
    query_post_norm_rope: object,
    key_current: object,
    value_current: object,
    key_cache_after: object,
    value_cache_after: object,
    *,
    context: AuthenticatedAttentionContext,
    scale: float,
    additive_mask: AuthenticatedAttentionMask,
    query_gate: object | None = None,
    output_weight: object | None = None,
) -> FullAttentionStepResult:
    """Replay the observed layer-39 attention over already-updated K/V caches.

    The captured graph performs ``SET_ROWS`` before the attention cache views.
    Therefore this function never appends K/V.  It instead authenticates that
    the declared physical write row contains the current K/V after conversion
    to the captured cache dtype, and then consumes the cache unchanged.
    """

    if not isinstance(context, AuthenticatedAttentionContext):
        raise TypeError("post-update attention requires AuthenticatedAttentionContext")
    if additive_mask is None:
        raise MissingReplayBoundaryError(
            "post-update attention requires an authenticated additive mask"
        )
    if not isinstance(additive_mask, AuthenticatedAttentionMask):
        raise TypeError("post-update attention requires AuthenticatedAttentionMask")
    additive_mask.validate(expected_absolute_position=context.absolute_position)
    raw_key = np.asarray(key_cache_after)
    raw_value = np.asarray(value_cache_after)
    if raw_key.ndim != 3 or raw_value.ndim != 3:
        raise ValueError("post-update K/V caches must be three-dimensional")
    if raw_key.shape != raw_value.shape:
        raise ValueError("post-update K/V cache shapes differ")
    if not np.issubdtype(raw_key.dtype, np.floating) or not np.issubdtype(
        raw_value.dtype, np.floating
    ):
        raise ValueError("post-update K/V caches must use floating dtypes")
    context.validate(
        observed_cache_capacity=raw_key.shape[1],
        observed_kv_feature_count=raw_key.shape[0] * raw_key.shape[2],
    )
    current_key = _matrix(key_current, name="current post-RoPE key")
    current_value = _matrix(value_current, name="current value")
    if current_key.shape != current_value.shape:
        raise ValueError("current attention K/V shapes differ")
    if (
        current_key.shape[0] != raw_key.shape[0]
        or current_key.shape[1] != raw_key.shape[2]
    ):
        raise ValueError("current K/V do not match post-update cache geometry")
    # SET_ROWS stores using the cache dtype (f16 in the authenticated graph).
    # Compare in that dtype so expected rounding is checked rather than hidden.
    expected_key_row = current_key.astype(raw_key.dtype)
    expected_value_row = current_value.astype(raw_value.dtype)
    actual_key_row = np.ascontiguousarray(raw_key[:, context.write_index, :])
    actual_value_row = np.ascontiguousarray(raw_value[:, context.write_index, :])
    if actual_key_row.tobytes(order="C") != expected_key_row.tobytes(order="C"):
        raise ReplayError(
            "post-update key cache does not contain current K at authenticated write index"
        )
    if actual_value_row.tobytes(order="C") != expected_value_row.tobytes(order="C"):
        raise ReplayError(
            "post-update value cache does not contain current V at authenticated write index"
        )
    return _full_attention_from_cache_float64(
        query_post_norm_rope,
        raw_key,
        raw_value,
        scale=scale,
        additive_mask=additive_mask.values,
        active_cache_indices=context.active_cache_indices,
        query_gate=query_gate,
        output_weight=output_weight,
    )


@dataclass(frozen=True)
class RouterResult:
    logits: np.ndarray
    probabilities: np.ndarray
    selected_experts: np.ndarray
    selected_weights: np.ndarray
    evidence: str = CONTROLLED_EVIDENCE


def router_topk_float64(
    hidden: object,
    router_weight: object,
    *,
    selected_count: int,
    expert_weight_scale: float = 1.0,
) -> RouterResult:
    x = _vector(hidden, name="router input")
    weight = _matrix(router_weight, name="router weight")
    if weight.shape[1] != x.size:
        raise ValueError("router weight must have shape [experts, hidden]")
    if isinstance(selected_count, bool) or not isinstance(selected_count, int) or not 1 <= selected_count <= weight.shape[0]:
        raise ValueError("selected_count is outside expert inventory")
    scale = float(expert_weight_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("expert weight scale must be finite and positive")
    logits = weight @ x
    probabilities = softmax_float64(logits)
    expert_ids = np.arange(weight.shape[0], dtype=np.int64)
    order = np.lexsort((expert_ids, -probabilities))
    selected = order[:selected_count].astype(np.int64)
    selected_probabilities = probabilities[selected]
    denominator = max(
        float(np.sum(selected_probabilities, dtype=np.float64)),
        6.103515625e-5,
    )
    selected_weights = selected_probabilities / denominator * scale
    require_finite(logits, probabilities, selected_weights, what="router result")
    return RouterResult(logits, probabilities, selected, selected_weights)


class ExpertProjectionLoader(Protocol):
    def __call__(self, expert: int, projection: str) -> np.ndarray: ...


class SharedProjectionLoader(Protocol):
    def __call__(self, projection: str) -> np.ndarray: ...


@dataclass(frozen=True)
class RoutedMoEResult:
    selected_experts: np.ndarray
    routing_weights: np.ndarray
    router_logits: np.ndarray | None
    router_probabilities: np.ndarray | None
    gate_outputs: np.ndarray
    up_outputs: np.ndarray
    swiglu_inputs: np.ndarray
    down_outputs: np.ndarray
    aggregate: np.ndarray
    arithmetic_contract: ArithmeticContract = ArithmeticContract.CONTINUOUS_FLOAT64
    evidence: str = CONTROLLED_EVIDENCE


def routed_moe_float64(
    hidden: object,
    projection_loader: ExpertProjectionLoader,
    *,
    router_weight: object | None = None,
    selected_experts: object | None = None,
    routing_weights: object | None = None,
    selected_count: int = 8,
    expert_weight_scale: float = 1.0,
) -> RoutedMoEResult:
    x = _vector(hidden, name="routed MoE input")
    router: RouterResult | None = None
    if selected_experts is None or routing_weights is None:
        if selected_experts is not None or routing_weights is not None:
            raise ValueError("selected experts and routing weights must be supplied together")
        if router_weight is None:
            raise MissingReplayBoundaryError(
                "routed MoE requires either authenticated route/weights or router weight"
            )
        router = router_topk_float64(
            x,
            router_weight,
            selected_count=selected_count,
            expert_weight_scale=expert_weight_scale,
        )
        ids = router.selected_experts
        weights = router.selected_weights
    else:
        ids = np.asarray(selected_experts)
        weights = np.asarray(routing_weights, dtype=np.float64)
        if ids.ndim != 1 or weights.ndim != 1 or ids.size != weights.size or ids.size == 0:
            raise ValueError("authenticated route IDs/weights must be equal nonempty vectors")
        if not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0):
            raise ValueError("expert IDs must be nonnegative integers")
        ids = ids.astype(np.int64)
        if len(set(int(value) for value in ids)) != ids.size:
            raise ValueError("selected expert IDs must be unique")
        require_finite(weights, what="routing weights")
    gate_values: list[np.ndarray] = []
    up_values: list[np.ndarray] = []
    swiglu_values: list[np.ndarray] = []
    down_values: list[np.ndarray] = []
    aggregate = np.zeros_like(x)
    for expert_id, route_weight in zip(ids, weights):
        gate_matrix = _matrix(
            projection_loader(int(expert_id), "gate"), name="expert gate matrix"
        )
        if gate_matrix.shape[1] != x.size:
            raise ValueError("expert gate matrix input width differs from hidden width")
        gate = gate_matrix @ x
        del gate_matrix
        up_matrix = _matrix(
            projection_loader(int(expert_id), "up"), name="expert up matrix"
        )
        if up_matrix.shape != (gate.size, x.size):
            raise ValueError("expert up matrix shape differs from gate geometry")
        up = up_matrix @ x
        del up_matrix
        swiglu = silu_value(gate) * up
        down_matrix = _matrix(
            projection_loader(int(expert_id), "down"), name="expert down matrix"
        )
        if down_matrix.shape != (x.size, swiglu.size):
            raise ValueError("expert down matrix shape differs from SwiGLU geometry")
        down = down_matrix @ swiglu
        del down_matrix
        aggregate += float(route_weight) * down
        gate_values.append(gate)
        up_values.append(up)
        swiglu_values.append(swiglu)
        down_values.append(down)
    result_arrays = tuple(
        np.stack(values, axis=0)
        for values in (gate_values, up_values, swiglu_values, down_values)
    )
    require_finite(aggregate, *result_arrays, what="routed MoE result")
    return RoutedMoEResult(
        selected_experts=ids.copy(),
        routing_weights=weights.copy(),
        router_logits=None if router is None else router.logits,
        router_probabilities=None if router is None else router.probabilities,
        gate_outputs=result_arrays[0],
        up_outputs=result_arrays[1],
        swiglu_inputs=result_arrays[2],
        down_outputs=result_arrays[3],
        aggregate=aggregate,
    )


@dataclass(frozen=True)
class SharedMoEResult:
    gate_scalar: float
    gate_output: np.ndarray
    up_output: np.ndarray
    swiglu_input: np.ndarray
    down_output: np.ndarray
    gated_output: np.ndarray
    evidence: str = CONTROLLED_EVIDENCE


def shared_moe_float64(
    hidden: object,
    shared_router_weight: object,
    gate_weight: object,
    up_weight: object,
    down_weight: object,
) -> SharedMoEResult:
    x = _vector(hidden, name="shared MoE input")
    router = _vector(shared_router_weight, name="shared expert router weight")
    if router.shape != x.shape:
        raise ValueError("shared expert router weight must match hidden width")
    gate_scalar = float(sigmoid_float64(np.asarray([router @ x]))[0])
    gate = linear_float64(gate_weight, x)
    up = linear_float64(up_weight, x)
    if gate.shape != up.shape:
        raise ValueError("shared gate/up output shapes differ")
    swiglu = silu_value(gate) * up
    down = linear_float64(down_weight, swiglu)
    if down.shape != x.shape:
        raise ValueError("shared down output must match hidden width")
    gated = gate_scalar * down
    require_finite(gated, what="shared expert result")
    return SharedMoEResult(gate_scalar, gate, up, swiglu, down, gated)


def shared_moe_from_loader_float64(
    hidden: object,
    shared_router_weight: object,
    projection_loader: SharedProjectionLoader,
) -> SharedMoEResult:
    """Evaluate a shared expert while retaining only one weight matrix at a time."""

    x = _vector(hidden, name="shared MoE input")
    router = _vector(shared_router_weight, name="shared expert router weight")
    if router.shape != x.shape:
        raise ValueError("shared expert router weight must match hidden width")
    gate_scalar = float(sigmoid_float64(np.asarray([router @ x]))[0])
    gate_matrix = _matrix(projection_loader("gate"), name="shared gate matrix")
    gate = linear_float64(gate_matrix, x)
    del gate_matrix
    up_matrix = _matrix(projection_loader("up"), name="shared up matrix")
    up = linear_float64(up_matrix, x)
    del up_matrix
    if gate.shape != up.shape:
        raise ValueError("shared gate/up output shapes differ")
    swiglu = silu_value(gate) * up
    down_matrix = _matrix(projection_loader("down"), name="shared down matrix")
    down = linear_float64(down_matrix, swiglu)
    del down_matrix
    if down.shape != x.shape:
        raise ValueError("shared down output must match hidden width")
    gated = gate_scalar * down
    require_finite(gated, what="shared expert result")
    return SharedMoEResult(gate_scalar, gate, up, swiglu, down, gated)


@dataclass(frozen=True)
class CompleteMoEResult:
    routed: RoutedMoEResult
    shared: SharedMoEResult
    output: np.ndarray
    evidence: str = CONTROLLED_EVIDENCE


def complete_moe_float64(
    routed: RoutedMoEResult, shared: SharedMoEResult
) -> CompleteMoEResult:
    output = residual_add_float64(routed.aggregate, shared.gated_output)
    return CompleteMoEResult(routed, shared, output)


@dataclass(frozen=True, order=True)
class TraceBoundaryRef:
    token_position: int
    layer: int | None
    semantic_role: str
    local_graph_ordinal: int

    def validate(self) -> None:
        if isinstance(self.token_position, bool) or not isinstance(self.token_position, int) or self.token_position < 0:
            raise ValueError("trace token position must be a nonnegative integer")
        if self.layer is not None and self.layer not in (38, 39):
            raise ValueError("suffix trace boundary layer must be 38, 39, or final-head None")
        if not isinstance(self.semantic_role, str) or not self.semantic_role:
            raise ValueError("semantic role cannot be empty")
        if isinstance(self.local_graph_ordinal, bool) or not isinstance(self.local_graph_ordinal, int) or self.local_graph_ordinal < 0:
            raise ValueError("local graph ordinal must be a nonnegative integer")


@dataclass(frozen=True)
class TraceBoundaryValue:
    ref: TraceBoundaryRef
    callback_ask_ordinal: int
    name: str
    operation: str
    value: np.ndarray
    arithmetic_contract: ArithmeticContract = ArithmeticContract.CAPTURED_EMPIRICAL_BACKEND


class TraceBoundaryStore:
    """Exact lookup by token, layer, semantic role, and graph ordinal."""

    def __init__(
        self,
        values: Iterable[TraceBoundaryValue],
        *,
        graph_node_count: int,
    ) -> None:
        if isinstance(graph_node_count, bool) or not isinstance(graph_node_count, int) or graph_node_count <= 0:
            raise ValueError("graph_node_count must be a positive integer")
        self.graph_node_count = graph_node_count
        records: dict[TraceBoundaryRef, TraceBoundaryValue] = {}
        for record in values:
            if not isinstance(record, TraceBoundaryValue):
                raise TypeError("trace store accepts TraceBoundaryValue records only")
            record.ref.validate()
            if record.ref.local_graph_ordinal >= graph_node_count:
                raise ValueError("local graph ordinal exceeds graph-node count")
            if (
                isinstance(record.callback_ask_ordinal, bool)
                or not isinstance(record.callback_ask_ordinal, int)
                or record.callback_ask_ordinal < 0
                or record.callback_ask_ordinal % graph_node_count
                != record.ref.local_graph_ordinal
            ):
                raise ValueError("callback/local graph ordinals are inconsistent")
            if not record.name or not record.operation:
                raise ValueError("trace tensor name/operation cannot be empty")
            array = np.asarray(record.value)
            if array.size == 0 or not np.issubdtype(array.dtype, np.number):
                raise ValueError("trace boundary value must be a nonempty numeric array")
            if not np.all(np.isfinite(array)):
                raise ValueError("trace boundary value is nonfinite")
            if record.ref in records:
                raise ValueError(f"duplicate ordinal-qualified boundary {record.ref}")
            records[record.ref] = record
        self._records = records

    def require(self, ref: TraceBoundaryRef) -> np.ndarray:
        ref.validate()
        record = self._records.get(ref)
        if record is None:
            raise MissingReplayBoundaryError(
                f"missing ordinal-qualified trace boundary {ref}"
            )
        result = np.asarray(record.value)
        result.setflags(write=False)
        return result


LAYER38_GDN_ROLES = (
    "query_predelta",
    "key_predelta",
    "value_predelta",
    "log_decay",
    "beta_sigmoid",
    "state_before",
)
LAYER39_ATTN_ROLES = (
    "query_pre_rope",
    "key_pre_rope",
    "value_current",
    "key_cache_after",
    "value_cache_after",
)


def _required_role_values(
    store: TraceBoundaryStore,
    refs: Mapping[str, TraceBoundaryRef],
    required_roles: tuple[str, ...],
    *,
    layer: int,
) -> dict[str, np.ndarray]:
    if set(refs) != set(required_roles):
        missing = sorted(set(required_roles) - set(refs))
        unexpected = sorted(set(refs) - set(required_roles))
        raise MissingReplayBoundaryError(
            f"trace role map mismatch: missing={missing}, unexpected={unexpected}"
        )
    values: dict[str, np.ndarray] = {}
    for role in required_roles:
        ref = refs[role]
        if ref.layer != layer or ref.semantic_role != role:
            raise ValueError(f"trace ref for {role!r} has inconsistent layer/role")
        values[role] = store.require(ref)
    return values


def replay_layer38_gdn_from_trace(
    store: TraceBoundaryStore,
    refs: Mapping[str, TraceBoundaryRef],
    *,
    snapshot_count: int = 1,
) -> GatedDeltaNetResult:
    """Replay GDN after converting pinned captured state into logical order.

    ``GatedDeltaNetResult.final_state`` remains in logical ``[head,i,j]``
    order.  Call :func:`gdn_logical_state_to_captured_float64` before an
    empirical comparison with a captured recurrent-state output.
    """

    values = _required_role_values(store, refs, LAYER38_GDN_ROLES, layer=38)
    return gated_delta_net_float64(
        values["query_predelta"],
        values["key_predelta"],
        values["value_predelta"],
        values["log_decay"],
        values["beta_sigmoid"],
        gdn_captured_state_to_logical_float64(values["state_before"]),
        snapshot_count=snapshot_count,
    )


def replay_layer39_attention_from_trace(
    store: TraceBoundaryStore,
    refs: Mapping[str, TraceBoundaryRef],
    *,
    scale: float,
    rope_inputs: AuthenticatedRoPEInputs,
    context: AuthenticatedAttentionContext,
    additive_mask: AuthenticatedAttentionMask,
    query_gate: object | None = None,
    output_weight: object | None = None,
) -> FullAttentionStepResult:
    """Fail-closed trace path matching layer 39's observed post-update cache graph."""

    values = _required_role_values(store, refs, LAYER39_ATTN_ROLES, layer=39)
    if not isinstance(context, AuthenticatedAttentionContext):
        raise TypeError("genuine trace replay requires authenticated attention context")
    query_post_rope = apply_authenticated_rope_inputs_float64(
        values["query_pre_rope"],
        rope_inputs,
        expected_absolute_position=context.absolute_position,
    )
    key_post_rope = apply_authenticated_rope_inputs_float64(
        values["key_pre_rope"],
        rope_inputs,
        expected_absolute_position=context.absolute_position,
    )
    return full_attention_post_update_kv_float64(
        query_post_rope,
        key_post_rope,
        values["value_current"],
        values["key_cache_after"],
        values["value_cache_after"],
        context=context,
        scale=scale,
        query_gate=query_gate,
        additive_mask=additive_mask,
        output_weight=output_weight,
    )


@dataclass(frozen=True)
class BoundaryComparison:
    replay_contract: ArithmeticContract
    element_count: int
    captured_absolute_max: float
    replayed_absolute_max: float
    captured_l2_norm: float
    replayed_l2_norm: float
    error_l2_norm: float
    captured_root_mean_square: float
    replayed_root_mean_square: float
    error_root_mean_square: float
    normalized_root_mean_square_error: float
    relative_l2_error: float | None
    relative_l2_error_defined: bool
    max_error_over_max_one_captured_absolute_max: float
    exact_match_fraction: float
    absolute_error_mean: float
    absolute_error_p50: float
    absolute_error_p90: float
    absolute_error_p99: float
    absolute_error_max: float
    relative_error_mean: float
    relative_error_p50: float
    relative_error_p90: float
    relative_error_p99: float
    relative_error_max: float
    float32_ulp_p50: float
    float32_ulp_p90: float
    float32_ulp_p99: float
    float32_ulp_max: int
    evidence: str = "empirical_boundary_comparison_not_universal_bound"

    @property
    def max_absolute_error(self) -> float:
        """Backward-compatible alias for the original controlled foundation."""

        return self.absolute_error_max

    @property
    def max_relative_error(self) -> float:
        """Backward-compatible alias for the original controlled foundation."""

        return self.relative_error_max

    def to_mapping(self) -> dict[str, object]:
        result = asdict(self)
        result["replay_contract"] = self.replay_contract.value
        return {
            "comparison_schema": BOUNDARY_COMPARISON_SCHEMA,
            "scale_aware_telemetry_schema": SCALE_AWARE_TELEMETRY_SCHEMA,
            **result,
        }


def _ordered_float32_keys(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if not np.all(np.isfinite(array)):
        raise ValueError("float32 ULP comparison overflowed or became nonfinite")
    raw = array.view(np.uint32)
    sign_mask = np.uint32(0x80000000)
    ordered = np.where(
        (raw & sign_mask) != 0,
        np.uint32(0xFFFFFFFF) - raw,
        raw + sign_mask,
    )
    # IEEE -0 and +0 compare equal and should be zero ULPs apart.
    return np.where(array == 0, sign_mask, ordered)


def _float32_ulp_distances(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lhs = _ordered_float32_keys(left).astype(np.int64)
    rhs = _ordered_float32_keys(right).astype(np.int64)
    return np.abs(lhs - rhs).astype(np.uint64)


def _percentile(values: np.ndarray, probability: float) -> float:
    return float(np.percentile(values, probability))


def _stable_l2_norm(value: np.ndarray) -> float:
    """Compute an L2 norm without avoidable intermediate square overflow."""

    flat = np.abs(np.asarray(value, dtype=np.float64).reshape(-1))
    scale = float(np.max(flat))
    if scale == 0.0:
        return 0.0
    scaled = flat / scale
    result = float(scale * sqrt(float(np.sum(scaled * scaled, dtype=np.float64))))
    if not np.isfinite(result):
        raise ValueError("captured/replayed boundary L2 telemetry overflowed")
    return result


def compare_captured_boundary(
    captured: object,
    replayed: object,
    *,
    replay_contract: ArithmeticContract,
) -> BoundaryComparison:
    observed = np.asarray(captured)
    computed = np.asarray(replayed)
    if observed.shape != computed.shape or observed.size == 0:
        raise ValueError("captured/replayed boundary shapes differ or are empty")
    if not np.issubdtype(observed.dtype, np.floating) or not np.issubdtype(
        computed.dtype, np.floating
    ):
        raise ValueError("captured/replayed boundary ULP audit requires floating arrays")
    if not isinstance(replay_contract, ArithmeticContract):
        raise TypeError("replay_contract must be an ArithmeticContract")
    if not np.all(np.isfinite(observed)) or not np.all(np.isfinite(computed)):
        raise ValueError("captured/replayed boundary contains nonfinite values")
    observed64 = observed.astype(np.float64)
    computed64 = computed.astype(np.float64)
    difference = np.abs(observed64 - computed64)
    if not np.all(np.isfinite(difference)):
        raise ValueError("captured/replayed boundary difference overflowed")
    denominator = np.maximum.reduce(
        (
            np.abs(observed64),
            np.abs(computed64),
            np.full(observed.shape, np.finfo(np.float64).tiny),
        )
    )
    relative = difference / denominator
    ulps = _float32_ulp_distances(observed, computed)
    element_count = int(observed.size)
    root_element_count = sqrt(float(element_count))
    captured_absolute_max = float(np.max(np.abs(observed64)))
    replayed_absolute_max = float(np.max(np.abs(computed64)))
    captured_l2_norm = _stable_l2_norm(observed64)
    replayed_l2_norm = _stable_l2_norm(computed64)
    error_l2_norm = _stable_l2_norm(difference)
    captured_root_mean_square = captured_l2_norm / root_element_count
    replayed_root_mean_square = replayed_l2_norm / root_element_count
    error_root_mean_square = error_l2_norm / root_element_count
    normalized_root_mean_square_error = error_root_mean_square / max(
        1.0, captured_root_mean_square
    )
    relative_l2_error_defined = captured_l2_norm > 0.0
    relative_l2_error = (
        error_l2_norm / captured_l2_norm
        if relative_l2_error_defined
        else None
    )
    absolute_error_max = float(np.max(difference))
    return BoundaryComparison(
        replay_contract=replay_contract,
        element_count=element_count,
        captured_absolute_max=captured_absolute_max,
        replayed_absolute_max=replayed_absolute_max,
        captured_l2_norm=captured_l2_norm,
        replayed_l2_norm=replayed_l2_norm,
        error_l2_norm=error_l2_norm,
        captured_root_mean_square=captured_root_mean_square,
        replayed_root_mean_square=replayed_root_mean_square,
        error_root_mean_square=error_root_mean_square,
        normalized_root_mean_square_error=normalized_root_mean_square_error,
        relative_l2_error=relative_l2_error,
        relative_l2_error_defined=relative_l2_error_defined,
        max_error_over_max_one_captured_absolute_max=(
            absolute_error_max / max(1.0, captured_absolute_max)
        ),
        exact_match_fraction=float(np.mean(observed == computed)),
        absolute_error_mean=float(np.mean(difference)),
        absolute_error_p50=_percentile(difference, 50),
        absolute_error_p90=_percentile(difference, 90),
        absolute_error_p99=_percentile(difference, 99),
        absolute_error_max=absolute_error_max,
        relative_error_mean=float(np.mean(relative)),
        relative_error_p50=_percentile(relative, 50),
        relative_error_p90=_percentile(relative, 90),
        relative_error_p99=_percentile(relative, 99),
        relative_error_max=float(np.max(relative)),
        float32_ulp_p50=_percentile(ulps, 50),
        float32_ulp_p90=_percentile(ulps, 90),
        float32_ulp_p99=_percentile(ulps, 99),
        float32_ulp_max=int(np.max(ulps)),
    )


@dataclass(frozen=True)
class ControlledOperationComparison:
    """Small deterministic arithmetic-contract comparison, never genuine evidence."""

    operation: str
    fixture: str
    comparison: BoundaryComparison

    def to_mapping(self) -> dict[str, object]:
        return {
            "schema": CONTROLLED_OPERATION_TELEMETRY_SCHEMA,
            "operation": self.operation,
            "fixture": self.fixture,
            "captured_contract": ArithmeticContract.SCALAR_ORDER_FLOAT32_REFERENCE.value,
            "replay_contract": ArithmeticContract.CONTINUOUS_FLOAT64.value,
            "evidence": CONTROLLED_EVIDENCE,
            "gate_a_threshold_selected": False,
            "used_for_gate_a": False,
            **self.comparison.to_mapping(),
        }


def _scalar_order_matvec_float32(weight: np.ndarray, value: np.ndarray) -> np.ndarray:
    matrix = np.asarray(weight, dtype=np.float32)
    vector = np.asarray(value, dtype=np.float32)
    result = np.empty(matrix.shape[0], dtype=np.float32)
    for row in range(matrix.shape[0]):
        accumulator = np.float32(0.0)
        for column in range(matrix.shape[1]):
            product = np.float32(matrix[row, column] * vector[column])
            accumulator = np.float32(accumulator + product)
        result[row] = accumulator
    return result


def _scalar_order_rmsnorm_float32(
    value: np.ndarray, weight: np.ndarray, *, epsilon: float
) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float32)
    gain = np.asarray(weight, dtype=np.float32)
    accumulator = np.float32(0.0)
    for item in vector:
        accumulator = np.float32(accumulator + np.float32(item * item))
    mean_square = np.float32(accumulator / np.float32(vector.size))
    denominator = np.float32(np.sqrt(np.float32(mean_square + np.float32(epsilon))))
    return np.asarray(
        [np.float32(np.float32(item / denominator) * scale) for item, scale in zip(vector, gain)],
        dtype=np.float32,
    )


def _scalar_order_softmax_float32(value: np.ndarray) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float32)
    shifted = np.asarray(vector - np.max(vector), dtype=np.float32)
    exponentials = np.asarray(np.exp(shifted), dtype=np.float32)
    denominator = np.float32(0.0)
    for item in exponentials:
        denominator = np.float32(denominator + item)
    return np.asarray(
        [np.float32(item / denominator) for item in exponentials], dtype=np.float32
    )


def _scalar_order_swiglu_float32(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    gate32 = np.asarray(gate, dtype=np.float32)
    up32 = np.asarray(up, dtype=np.float32)
    sigmoid = np.asarray(
        np.float32(1.0) / (np.float32(1.0) + np.exp(-gate32)), dtype=np.float32
    )
    return np.asarray(np.float32(np.float32(gate32 * sigmoid) * up32), dtype=np.float32)


def controlled_float32_float64_operation_metrics() -> tuple[ControlledOperationComparison, ...]:
    """Return deterministic small-operation telemetry without selecting thresholds."""

    weight = np.array(
        [[1.25, -0.75, 0.03125, 4.0], [-3.0, 0.2, 1.5, -0.0625]],
        dtype=np.float32,
    )
    vector = np.array([0.125, -2.0, 3.5, 0.015625], dtype=np.float32)
    rms_weight = np.array([0.75, -1.25, 0.5, 2.0], dtype=np.float32)
    logits = np.array([-8.0, -0.25, 0.0, 3.5, 7.0], dtype=np.float32)
    gate = np.array([-5.0, -1.25, 0.0, 1.5, 6.0], dtype=np.float32)
    up = np.array([0.25, -3.0, 2.0, 0.75, -0.125], dtype=np.float32)

    fixtures: tuple[tuple[str, str, np.ndarray, np.ndarray], ...] = (
        (
            "scalar_order_matvec",
            "2x4 signed matvec with float32 scalar accumulation",
            _scalar_order_matvec_float32(weight, vector),
            linear_float64(weight, vector),
        ),
        (
            "rmsnorm",
            "width-4 signed RMSNorm with epsilon 1e-6",
            _scalar_order_rmsnorm_float32(vector, rms_weight, epsilon=1e-6),
            rmsnorm_float64(vector, rms_weight, epsilon=1e-6),
        ),
        (
            "softmax",
            "width-5 shifted softmax spanning logits -8 through 7",
            _scalar_order_softmax_float32(logits),
            softmax_float64(logits),
        ),
        (
            "swiglu",
            "width-5 signed SwiGLU spanning the negative and positive SiLU regions",
            _scalar_order_swiglu_float32(gate, up),
            silu_value(gate) * up.astype(np.float64),
        ),
    )
    return tuple(
        ControlledOperationComparison(
            operation=operation,
            fixture=fixture,
            comparison=replace(
                compare_captured_boundary(
                    captured,
                    replayed,
                    replay_contract=ArithmeticContract.CONTINUOUS_FLOAT64,
                ),
                evidence=CONTROLLED_EVIDENCE,
            ),
        )
        for operation, fixture, captured, replayed in fixtures
    )


@dataclass(frozen=True)
class TransformerBlockResult:
    attention_residual: np.ndarray
    normalized_moe_input: np.ndarray
    moe_output: np.ndarray
    layer_output: np.ndarray
    evidence: str = CONTROLLED_EVIDENCE


def transformer_block_from_attention_float64(
    layer_input: object,
    attention_output: object,
    post_attention_norm_weight: object,
    moe: Callable[[np.ndarray], np.ndarray],
    *,
    epsilon: float,
) -> TransformerBlockResult:
    residual = residual_add_float64(layer_input, attention_output)
    normalized = rmsnorm_float64(
        residual, post_attention_norm_weight, epsilon=epsilon
    )
    moe_output = _vector(moe(normalized), name="complete MoE output")
    if moe_output.shape != residual.shape:
        raise ValueError("complete MoE output must match residual width")
    layer_output = residual_add_float64(residual, moe_output)
    return TransformerBlockResult(residual, normalized, moe_output, layer_output)


def final_head_logits_float64(
    hidden: object,
    final_norm_weight: object,
    output_row_loader: Callable[[int, int], np.ndarray],
    *,
    vocabulary_rows: int,
    rows_per_chunk: int,
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray]:
    x = _vector(hidden, name="final hidden")
    normalized = rmsnorm_float64(x, final_norm_weight, epsilon=epsilon)
    if (
        isinstance(vocabulary_rows, bool)
        or not isinstance(vocabulary_rows, int)
        or vocabulary_rows <= 0
        or isinstance(rows_per_chunk, bool)
        or not isinstance(rows_per_chunk, int)
        or rows_per_chunk <= 0
    ):
        raise ValueError("vocabulary_rows/rows_per_chunk must be positive integers")
    logits = np.empty(vocabulary_rows, dtype=np.float64)
    for start in range(0, vocabulary_rows, rows_per_chunk):
        stop = min(vocabulary_rows, start + rows_per_chunk)
        rows = _matrix(output_row_loader(start, stop), name="output-head row chunk")
        if rows.shape != (stop - start, x.size):
            raise ValueError("output-head row chunk has the wrong shape")
        logits[start:stop] = rows @ normalized
    require_finite(logits, what="final logits")
    return normalized, logits


__all__ = [
    "ArithmeticContract",
    "AuthenticatedAttentionContext",
    "AuthenticatedAttentionMask",
    "AuthenticatedRoPEInputs",
    "BOUNDARY_COMPARISON_SCHEMA",
    "BoundaryComparison",
    "CompleteMoEResult",
    "CONTROLLED_EVIDENCE",
    "CONTROLLED_OPERATION_TELEMETRY_SCHEMA",
    "ControlledOperationComparison",
    "FullAttentionStepResult",
    "GatedDeltaPostprocessResult",
    "GatedDeltaNetResult",
    "LAYER38_GDN_ROLES",
    "LAYER39_ATTN_ROLES",
    "MissingReplayBoundaryError",
    "PreparedFullAttentionInputs",
    "PreparedGatedDeltaInputs",
    "ReplayError",
    "RouterResult",
    "RoutedMoEResult",
    "SCALE_AWARE_TELEMETRY_SCHEMA",
    "SharedMoEResult",
    "TraceBoundaryRef",
    "TraceBoundaryStore",
    "TraceBoundaryValue",
    "TransformerBlockResult",
    "compare_captured_boundary",
    "complete_moe_float64",
    "controlled_float32_float64_operation_metrics",
    "depthwise_causal_conv1d_float64",
    "apply_authenticated_rope_float64",
    "apply_authenticated_rope_inputs_float64",
    "final_head_logits_float64",
    "full_attention_kv_step_float64",
    "full_attention_post_update_kv_float64",
    "gdn_captured_state_to_logical_float64",
    "gated_delta_net_float64",
    "gated_delta_net_scalar_float32_reference",
    "gated_delta_postprocess_float64",
    "gdn_logical_state_to_captured_float64",
    "prepare_full_attention_inputs_float64",
    "prepare_gated_delta_inputs_float64",
    "l2_normalize_float64",
    "linear_float64",
    "replay_layer38_gdn_from_trace",
    "replay_layer39_attention_from_trace",
    "replay_array_content_sha256",
    "residual_add_float64",
    "rmsnorm_float64",
    "routed_moe_float64",
    "router_topk_float64",
    "shared_moe_float64",
    "shared_moe_from_loader_float64",
    "sigmoid_float64",
    "softmax_float64",
    "softplus_float64",
    "transformer_block_from_attention_float64",
]
