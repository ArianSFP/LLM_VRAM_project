from __future__ import annotations

"""Authenticated F0/F1/F2 cache-forward alignment.

F0 is the differentiable continuous-current suffix used by the manual VJP.
F1 differs from F0 only by round-to-nearest-even conversion of the current K/V
row through binary16. F2 is the captured empirical backend. This module never
defines a derivative of the F1 cast and never uses a straight-through estimator.

The pure comparison and controlled-forward functions are intentionally
independent of the genuine trace. The genuine accessor verifies the pre-existing
Gate-A1 freeze *before* opening the sealed source harness or capture payloads.
"""

import importlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from common import (
    CAPTURE_MAP_SHA256,
    EXPECTED_TESTED_COMMIT,
    GRAPH_SHA256,
    LLAMA_CPP_COMMIT,
    MODEL_SHA256,
    RESOLVED_SOURCE_COMMIT,
    SOURCE_DIR,
    TRACE_DIR,
    TRACE_MANIFEST_SHA256,
    ContractError,
    canonical_json_sha256,
    read_json,
    sha256_bytes,
    sha256_file,
)


SCHEMA = "rankbounds-vjp-empirical-cache-forward-alignment-v1"
EVIDENCE_GRADE = "GRADE A"
F0_CONTRACT = (
    "authenticated_prior_float16_cache_constants;"
    "current_kv_unrounded_continuous_float64"
)
F1_CONTRACT = (
    "authenticated_prior_float16_cache_constants;"
    "current_kv_round_to_nearest_even_binary16_then_float64"
)
F2_CONTRACT = "captured_llama_cpp_empirical_backend_float16_cache"
DERIVATIVE_CONTRACT = (
    "VJP_is_derivative_of_F0_only;no_derivative_through_literal_float16_cast;"
    "no_straight_through_estimator"
)
AXIS_CONTRACT = "kv_head,token,head_width"

SOURCE_HARNESS_PATH = (
    SOURCE_DIR
    / "runs"
    / "k2_vjp"
    / "genuine-pre-gate-a-20260802-02"
    / "harness.json"
)
SOURCE_HARNESS_SHA256 = (
    "1df937d45aaae7ec848bb0397a8e61c7a0544d9f1b9f85687a55627f3383c536"
)
SOURCE_REPLAY_SUMMARY_PATH = (
    SOURCE_DIR / "runs" / "k2_replay" / "genuine-20260802-07" / "summary.json"
)
SOURCE_REPLAY_SUMMARY_SHA256 = (
    "8d652f89d11524b35682a0b94e66b98f3b35f4cadc2ecdd86beaa2352012a089"
)
TRACE_REPLAY_INPUTS_JSONL_PATH = TRACE_DIR / "replay_inputs.jsonl"
TRACE_REPLAY_INPUTS_JSONL_SHA256 = (
    "fd04e19f1578f9bc7f9cfe94a6276c7f97aab191281bf35e7eda9cb48bf3757c"
)

REQUIRED_BOUNDARIES = (
    "current_k_cache_row",
    "current_v_cache_row",
    "q_dot_k_scores",
    "masked_scaled_scores",
    "softmax_probabilities",
    "probability_times_v",
    "attention_output",
    "layer39_residual_output",
    "layer39_moe_input",
    "final_hidden",
    "selected_output_head_margin",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _array(value: object, *, name: str) -> np.ndarray:
    array = np.asarray(value)
    _require(
        np.issubdtype(array.dtype, np.floating),
        f"{name} must use a floating dtype",
    )
    _require(array.size > 0, f"{name} is empty")
    _require(np.all(np.isfinite(array)), f"{name} contains a nonfinite value")
    return np.ascontiguousarray(array)


def array_record(value: object) -> dict[str, Any]:
    """Bind dtype, shape, and C-order bytes rather than bytes alone."""

    array = _array(value, name="bound array")
    dtype = array.dtype.str
    shape = [int(item) for item in array.shape]
    header = f"{dtype}|{','.join(str(item) for item in shape)}|C\0".encode("ascii")
    return {
        "dtype": dtype,
        "shape": shape,
        "element_count": int(array.size),
        "content_sha256": sha256_bytes(header + array.tobytes(order="C")),
    }


def round_current_through_float16(value: object) -> np.ndarray:
    """IEEE binary16 RNE conversion followed by exact promotion to float64."""

    array = _array(value, name="continuous current cache row").astype(
        np.float64, copy=False
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        rounded16 = array.astype(np.float16)
    _require(
        np.all(np.isfinite(rounded16)),
        "current cache row overflows or becomes nonfinite in float16",
    )
    return rounded16.astype(np.float64)


def _bit_exact_float16(actual: object, expected: object) -> bool:
    left = np.ascontiguousarray(np.asarray(actual, dtype=np.float16))
    right = np.ascontiguousarray(np.asarray(expected, dtype=np.float16))
    return left.shape == right.shape and left.tobytes() == right.tobytes()


@dataclass(frozen=True)
class CacheState:
    key_cache_after: np.ndarray
    value_cache_after: np.ndarray
    current_key: np.ndarray
    current_value: np.ndarray
    write_index: int
    active_cache_indices: tuple[int, ...]
    axis_contract: str = AXIS_CONTRACT


def validate_post_update_cache(state: CacheState) -> None:
    """Authenticate cache axes, active slots, and the post-SET_ROWS contract."""

    _require(
        isinstance(state, CacheState), "post-update cache requires CacheState"
    )
    _require(state.axis_contract == AXIS_CONTRACT, "cache axis mapping differs")
    key = np.asarray(state.key_cache_after)
    value = np.asarray(state.value_cache_after)
    _require(key.ndim == value.ndim == 3, "K/V cache must be three-dimensional")
    _require(key.shape == value.shape, "K/V cache shapes differ")
    _require(
        key.dtype == np.dtype(np.float16)
        and value.dtype == np.dtype(np.float16),
        "authenticated cache storage must be float16",
    )
    _require(
        np.all(np.isfinite(key)) and np.all(np.isfinite(value)),
        "K/V cache contains a nonfinite value",
    )
    current_key = _array(state.current_key, name="current key")
    current_value = _array(state.current_value, name="current value")
    expected_shape = (key.shape[0], key.shape[2])
    _require(
        current_key.shape == current_value.shape == expected_shape,
        "current K/V geometry does not match [kv_head,head_width] cache axes",
    )
    _require(
        isinstance(state.write_index, int)
        and not isinstance(state.write_index, bool)
        and 0 <= state.write_index < key.shape[1],
        "cache write index is invalid",
    )
    active = tuple(int(item) for item in state.active_cache_indices)
    _require(active, "active cache index set is empty")
    _require(len(active) == len(set(active)), "active cache indices are duplicated")
    _require(
        all(0 <= item < key.shape[1] for item in active),
        "active cache index lies outside capacity",
    )
    _require(state.write_index in active, "current cache write row is inactive")
    _require(
        _bit_exact_float16(key[:, state.write_index, :], current_key),
        "post-update key cache does not contain RNE-rounded current K",
    )
    _require(
        _bit_exact_float16(value[:, state.write_index, :], current_value),
        "post-update value cache does not contain RNE-rounded current V",
    )


@dataclass(frozen=True)
class ForwardSnapshot:
    name: str
    boundaries: Mapping[str, np.ndarray]
    contract: str

    def validated(self) -> "ForwardSnapshot":
        _require(self.name in {"F0", "F1", "F2"}, "forward name is invalid")
        missing = sorted(set(REQUIRED_BOUNDARIES) - set(self.boundaries))
        _require(not missing, f"{self.name} is missing boundaries: {missing}")
        normalized = {
            role: _array(self.boundaries[role], name=f"{self.name}.{role}")
            for role in REQUIRED_BOUNDARIES
        }
        _require(
            normalized["selected_output_head_margin"].size == 1,
            f"{self.name} selected margin must be scalar",
        )
        return ForwardSnapshot(self.name, normalized, self.contract)


@dataclass(frozen=True)
class AlignmentBinding:
    sequence_id: str
    token_position: int
    absolute_position: int
    context_length: int
    candidate: int
    competitor: int
    cache_row_hashes: Mapping[str, Mapping[str, Any]]
    gate_a1_freeze_sha256: str
    gate_a1_freeze_content_sha256: str
    source_harness_sha256: str
    source_harness_binding_sha256: str
    implementation_sha256: str
    model_sha256: str = MODEL_SHA256
    trace_manifest_sha256: str = TRACE_MANIFEST_SHA256
    graph_sha256: str = GRAPH_SHA256
    capture_map_sha256: str = CAPTURE_MAP_SHA256
    llama_cpp_commit: str = LLAMA_CPP_COMMIT
    resolved_source_commit: str = RESOLVED_SOURCE_COMMIT
    tested_implementation_commit: str = EXPECTED_TESTED_COMMIT

    def to_mapping(self) -> dict[str, Any]:
        result = dict(self.__dict__)
        result["cache_row_hashes"] = {
            str(key): dict(value) for key, value in self.cache_row_hashes.items()
        }
        return result


def _quantile(array: np.ndarray, quantile: float) -> float:
    try:
        return float(np.quantile(array, quantile, method="linear"))
    except TypeError:  # NumPy < 1.22
        return float(np.quantile(array, quantile, interpolation="linear"))


def _float32_ulp_distance(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(left.astype(np.float32)).view(np.uint32)
    b = np.ascontiguousarray(right.astype(np.float32)).view(np.uint32)

    def ordered(bits: np.ndarray) -> np.ndarray:
        sign = (bits & np.uint32(0x80000000)) != 0
        return np.where(
            sign,
            np.uint32(0xFFFFFFFF) - bits,
            bits + np.uint32(0x80000000),
        ).astype(np.uint64)

    oa = ordered(a)
    ob = ordered(b)
    return np.where(oa >= ob, oa - ob, ob - oa).astype(np.uint64)


def comparison_metrics(reference: object, compared: object) -> dict[str, Any]:
    """Scale-aware descriptive metrics; observed errors are not bounds."""

    ref = _array(reference, name="comparison reference").astype(np.float64)
    got = _array(compared, name="comparison value").astype(np.float64)
    _require(ref.shape == got.shape, "comparison boundary shapes differ")
    error = np.abs(got - ref).reshape(-1)
    ref_flat = np.abs(ref).reshape(-1)
    relative = np.empty_like(error)
    nonzero_reference = ref_flat != 0.0
    relative[nonzero_reference] = (
        error[nonzero_reference] / ref_flat[nonzero_reference]
    )
    relative[~nonzero_reference] = np.where(
        error[~nonzero_reference] == 0.0, 0.0, np.finfo(np.float64).max
    )
    error_l2 = float(np.linalg.norm(error))
    ref_l2 = float(np.linalg.norm(ref_flat))
    rms = error_l2 / math.sqrt(error.size)
    ref_rms = ref_l2 / math.sqrt(ref_flat.size)
    ulp = _float32_ulp_distance(ref.reshape(-1), got.reshape(-1))
    return {
        "element_count": int(error.size),
        "absolute_error_mean": float(np.mean(error)),
        "absolute_error_p50": _quantile(error, 0.50),
        "absolute_error_p90": _quantile(error, 0.90),
        "absolute_error_p99": _quantile(error, 0.99),
        "absolute_error_max": float(np.max(error)),
        "relative_error_mean": float(np.mean(relative)),
        "relative_error_p50": _quantile(relative, 0.50),
        "relative_error_p90": _quantile(relative, 0.90),
        "relative_error_p99": _quantile(relative, 0.99),
        "relative_error_max": float(np.max(relative)),
        "relative_l2_error": (
            error_l2 / ref_l2
            if ref_l2 != 0.0
            else (0.0 if error_l2 == 0.0 else np.finfo(np.float64).max)
        ),
        "relative_error_undefined_nonzero_count": int(
            np.count_nonzero((ref_flat == 0.0) & (error != 0.0))
        ),
        "normalized_rms_error": rms / max(1.0, ref_rms),
        "float32_ulp_p50": _quantile(ulp.astype(np.float64), 0.50),
        "float32_ulp_p90": _quantile(ulp.astype(np.float64), 0.90),
        "float32_ulp_p99": _quantile(ulp.astype(np.float64), 0.99),
        "float32_ulp_max": int(np.max(ulp)),
        "reference_absolute_max": float(np.max(ref_flat)),
        "compared_absolute_max": float(np.max(np.abs(got))),
    }


def _validate_binding(binding: AlignmentBinding) -> None:
    _require(isinstance(binding, AlignmentBinding), "alignment binding is invalid")
    expected = {
        "model_sha256": MODEL_SHA256,
        "trace_manifest_sha256": TRACE_MANIFEST_SHA256,
        "graph_sha256": GRAPH_SHA256,
        "capture_map_sha256": CAPTURE_MAP_SHA256,
        "llama_cpp_commit": LLAMA_CPP_COMMIT,
        "resolved_source_commit": RESOLVED_SOURCE_COMMIT,
        "tested_implementation_commit": EXPECTED_TESTED_COMMIT,
    }
    for field, value in expected.items():
        _require(getattr(binding, field) == value, f"binding {field} differs")
    _require(binding.sequence_id != "", "sequence ID is empty")
    _require(binding.token_position >= 0, "token position is invalid")
    _require(binding.absolute_position >= 0, "absolute position is invalid")
    _require(binding.context_length > 0, "context length is invalid")
    _require(
        binding.absolute_position + 1 == binding.context_length,
        "one-token absolute-position/context contract differs",
    )
    _require(binding.candidate != binding.competitor, "candidate equals competitor")
    for name in (
        "gate_a1_freeze_sha256",
        "gate_a1_freeze_content_sha256",
        "source_harness_sha256",
        "source_harness_binding_sha256",
        "implementation_sha256",
    ):
        value = getattr(binding, name)
        _require(
            isinstance(value, str)
            and len(value) == 64
            and all(char in "0123456789abcdef" for char in value),
            f"binding {name} is not a lowercase SHA-256",
        )
    _require(bool(binding.cache_row_hashes), "cache-row hashes are absent")


def build_alignment_artifact(
    f0: ForwardSnapshot,
    f1: ForwardSnapshot,
    f2: ForwardSnapshot,
    binding: AlignmentBinding,
) -> dict[str, Any]:
    """Compare F0-F1 and F1-F2 without conflating their causes."""

    _validate_binding(binding)
    f0 = f0.validated()
    f1 = f1.validated()
    f2 = f2.validated()
    _require(f0.contract == F0_CONTRACT, "F0 contract differs")
    _require(f1.contract == F1_CONTRACT, "F1 contract differs")
    _require(f2.contract == F2_CONTRACT, "F2 contract differs")

    for role in REQUIRED_BOUNDARIES:
        shape = f0.boundaries[role].shape
        _require(
            f1.boundaries[role].shape == shape
            and f2.boundaries[role].shape == shape,
            f"{role} shapes differ across F0/F1/F2",
        )

    for role in ("current_k_cache_row", "current_v_cache_row"):
        expected = round_current_through_float16(f0.boundaries[role])
        _require(
            np.array_equal(expected, f1.boundaries[role].astype(np.float64)),
            f"F1 {role} is not the RNE binary16 conversion of F0",
        )

    rows: list[dict[str, Any]] = []
    decomposition_rows: list[dict[str, Any]] = []
    array_hashes: dict[str, dict[str, Any]] = {}
    for role in REQUIRED_BOUNDARIES:
        raw_a = f0.boundaries[role]
        raw_b = f1.boundaries[role]
        raw_c = f2.boundaries[role]
        a = raw_a.astype(np.float64)
        b = raw_b.astype(np.float64)
        c = raw_c.astype(np.float64)
        array_hashes[role] = {
            "F0": array_record(raw_a),
            "F1": array_record(raw_b),
            "F2": array_record(raw_c),
        }
        for comparison, reference, compared, cause in (
            ("F0_minus_F1", b, a, "current_row_binary16_rounding_only"),
            ("F1_minus_F2", c, b, "remaining_empirical_backend_alignment"),
        ):
            rows.append(
                {
                    "boundary": role,
                    "comparison": comparison,
                    "signed_difference_convention": "compared_minus_reference",
                    "isolated_cause": cause,
                    **comparison_metrics(reference, compared),
                }
            )
        decomposition = (a - b) + (b - c) - (a - c)
        decomposition_max = float(np.max(np.abs(decomposition)))
        decomposition_scale = max(
            1.0,
            float(np.max(np.abs(a))),
            float(np.max(np.abs(b))),
            float(np.max(np.abs(c))),
        )
        decomposition_tolerance = (
            8.0 * np.finfo(np.float64).eps * decomposition_scale
        )
        decomposition_rows.append(
            {
                "boundary": role,
                "identity": "(F0-F1)+(F1-F2)=F0-F2",
                "maximum_absolute_closure_error": decomposition_max,
                "rounding_tolerance": decomposition_tolerance,
                "status": (
                    "pass"
                    if decomposition_max <= decomposition_tolerance
                    else "fail"
                ),
            }
        )
    _require(
        all(row["status"] == "pass" for row in decomposition_rows),
        "F0/F1/F2 decomposition did not close exactly",
    )

    margin_role = "selected_output_head_margin"
    margin_f0 = float(f0.boundaries[margin_role].reshape(-1)[0])
    margin_f1 = float(f1.boundaries[margin_role].reshape(-1)[0])
    margin_f2 = float(f2.boundaries[margin_role].reshape(-1)[0])
    artifact: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "measured_not_yet_authorizing_vjp",
        "evidence_grade": EVIDENCE_GRADE,
        "scientific_use_authorized": False,
        "heldout_opened": False,
        "binding": binding.to_mapping(),
        "binding_sha256": canonical_json_sha256(binding.to_mapping()),
        "forward_contracts": {
            "F0": F0_CONTRACT,
            "F1": F1_CONTRACT,
            "F2": F2_CONTRACT,
        },
        "derivative_contract": DERIVATIVE_CONTRACT,
        "literal_float16_cast_derivative_claimed": False,
        "straight_through_estimator_used": False,
        "comparison_rows": rows,
        "decomposition_rows": decomposition_rows,
        "array_hashes": array_hashes,
        "margin_effect": {
            "candidate": binding.candidate,
            "competitor": binding.competitor,
            "F0_margin": margin_f0,
            "F1_margin": margin_f1,
            "F2_margin": margin_f2,
            "current_row_rounding_effect_F0_minus_F1": margin_f0 - margin_f1,
            "remaining_effect_F1_minus_F2": margin_f1 - margin_f2,
            "total_effect_F0_minus_F2": margin_f0 - margin_f2,
            "cast_materiality_requires_prefrozen_decision_rule": True,
        },
        "interpretation": {
            "F0_minus_F1": "effect caused solely by current-row FP16 rounding",
            "F1_minus_F2": "discrepancy remaining after matching current-cache semantics",
            "observed_errors_are_universal_bounds": False,
            "authorizes_backend_certificate": False,
        },
    }
    artifact["artifact_content_sha256"] = canonical_json_sha256(artifact)
    return artifact


def _softmax(value: np.ndarray) -> np.ndarray:
    maximum = np.max(value, axis=-1, keepdims=True)
    exponential = np.exp(value - maximum)
    return exponential / np.sum(exponential, axis=-1, keepdims=True)


def _rmsnorm(value: np.ndarray, weight: np.ndarray, epsilon: float) -> np.ndarray:
    x = np.asarray(value, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    _require(x.shape == w.shape, "RMSNorm value/weight shapes differ")
    return x * (1.0 / math.sqrt(float(np.mean(x * x)) + float(epsilon))) * w


@dataclass(frozen=True)
class ControlledForwardInputs:
    prior_key_cache: np.ndarray
    prior_value_cache: np.ndarray
    current_key: np.ndarray
    current_value: np.ndarray
    query_heads: np.ndarray
    additive_mask: np.ndarray
    attention_scale: float
    query_gate_sigmoid: np.ndarray
    output_weight: np.ndarray
    residual_input: np.ndarray
    post_attention_norm_weight: np.ndarray
    moe_weight: np.ndarray
    final_norm_weight: np.ndarray
    candidate_row: np.ndarray
    competitor_row: np.ndarray
    write_index: int
    active_cache_indices: tuple[int, ...]
    rms_epsilon: float = 1e-6


def _controlled_snapshot(
    inputs: ControlledForwardInputs, *, name: str, round_current: bool
) -> ForwardSnapshot:
    key_cache = np.asarray(inputs.prior_key_cache).copy()
    value_cache = np.asarray(inputs.prior_value_cache).copy()
    _require(
        key_cache.dtype == value_cache.dtype == np.dtype(np.float16),
        "controlled prior caches must be float16",
    )
    current_key = _array(inputs.current_key, name="controlled current key").astype(
        np.float64
    )
    current_value = _array(
        inputs.current_value, name="controlled current value"
    ).astype(np.float64)
    stored_key = (
        round_current_through_float16(current_key) if round_current else current_key
    )
    stored_value = (
        round_current_through_float16(current_value) if round_current else current_value
    )
    _require(
        key_cache.shape == value_cache.shape
        and key_cache.ndim == 3
        and stored_key.shape == stored_value.shape == (key_cache.shape[0], key_cache.shape[2]),
        "controlled K/V geometry differs",
    )
    _require(
        0 <= inputs.write_index < key_cache.shape[1],
        "controlled write index is invalid",
    )
    if round_current:
        key_cache[:, inputs.write_index, :] = stored_key.astype(np.float16)
        value_cache[:, inputs.write_index, :] = stored_value.astype(np.float16)
        validate_post_update_cache(
            CacheState(
                key_cache,
                value_cache,
                current_key,
                current_value,
                inputs.write_index,
                inputs.active_cache_indices,
            )
        )
    active = np.asarray(inputs.active_cache_indices, dtype=np.int64)
    _require(
        active.size > 0
        and len(set(int(item) for item in active)) == active.size
        and inputs.write_index in set(int(item) for item in active),
        "controlled active cache contract differs",
    )
    key_active = key_cache.astype(np.float64)[:, active, :]
    value_active = value_cache.astype(np.float64)[:, active, :]
    write_active = tuple(int(item) for item in active).index(inputs.write_index)
    key_active[:, write_active, :] = stored_key
    value_active[:, write_active, :] = stored_value
    query = _array(inputs.query_heads, name="controlled query heads").astype(
        np.float64
    )
    _require(query.ndim == 2, "controlled query must be [query_head,width]")
    _require(
        query.shape[1] == key_active.shape[2]
        and query.shape[0] % key_active.shape[0] == 0,
        "controlled grouped-query geometry differs",
    )
    group = query.shape[0] // key_active.shape[0]
    scores = np.stack(
        [key_active[head // group] @ query[head] for head in range(query.shape[0])]
    )
    mask = np.asarray(inputs.additive_mask, dtype=np.float64)
    if mask.shape == (active.size,):
        mask = np.broadcast_to(mask, scores.shape)
    _require(mask.shape == scores.shape, "controlled attention mask shape differs")
    masked = scores * float(inputs.attention_scale) + mask
    probabilities = _softmax(masked)
    pregate = np.stack(
        [
            probabilities[head] @ value_active[head // group]
            for head in range(query.shape[0])
        ]
    )
    gate = _array(
        inputs.query_gate_sigmoid, name="controlled query gate sigmoid"
    ).astype(np.float64)
    _require(gate.shape == pregate.shape, "controlled gate shape differs")
    gated = pregate * gate
    output_weight = np.asarray(inputs.output_weight, dtype=np.float64)
    attention_output = output_weight @ gated.reshape(-1)
    residual = np.asarray(inputs.residual_input, dtype=np.float64) + attention_output
    moe_input = _rmsnorm(
        residual,
        np.asarray(inputs.post_attention_norm_weight, dtype=np.float64),
        inputs.rms_epsilon,
    )
    moe_output = np.asarray(inputs.moe_weight, dtype=np.float64) @ moe_input
    final_hidden = residual + moe_output
    final_normalized = _rmsnorm(
        final_hidden,
        np.asarray(inputs.final_norm_weight, dtype=np.float64),
        inputs.rms_epsilon,
    )
    candidate = float(np.asarray(inputs.candidate_row, dtype=np.float64) @ final_normalized)
    competitor = float(
        np.asarray(inputs.competitor_row, dtype=np.float64) @ final_normalized
    )
    contract = F1_CONTRACT if round_current else F0_CONTRACT
    return ForwardSnapshot(
        name,
        {
            "current_k_cache_row": stored_key,
            "current_v_cache_row": stored_value,
            "q_dot_k_scores": scores,
            "masked_scaled_scores": masked,
            "softmax_probabilities": probabilities,
            "probability_times_v": pregate,
            "attention_output": attention_output,
            "layer39_residual_output": residual,
            "layer39_moe_input": moe_input,
            "final_hidden": final_hidden,
            "selected_output_head_margin": np.asarray([candidate - competitor]),
        },
        contract,
    ).validated()


def controlled_forward_triplet(
    inputs: ControlledForwardInputs,
    *,
    f2_boundary_offsets: Mapping[str, object] | None = None,
) -> tuple[ForwardSnapshot, ForwardSnapshot, ForwardSnapshot]:
    """Deterministic fixture with F2 equal to F1 plus declared perturbations."""

    f0 = _controlled_snapshot(inputs, name="F0", round_current=False)
    f1 = _controlled_snapshot(inputs, name="F1", round_current=True)
    offsets = dict(f2_boundary_offsets or {})
    unknown = sorted(set(offsets) - set(REQUIRED_BOUNDARIES))
    _require(not unknown, f"unknown F2 fixture boundaries: {unknown}")
    f2_arrays: dict[str, np.ndarray] = {}
    for role in REQUIRED_BOUNDARIES:
        base = f1.boundaries[role].astype(np.float64)
        offset = np.asarray(offsets.get(role, 0.0), dtype=np.float64)
        try:
            f2_arrays[role] = np.ascontiguousarray(base + offset)
        except ValueError as error:
            raise ContractError(f"F2 fixture offset shape differs for {role}") from error
    return f0, f1, ForwardSnapshot("F2", f2_arrays, F2_CONTRACT).validated()


def authenticate_genuine_source_metadata(
    freeze_path: Path,
    *,
    harness_path: Path = SOURCE_HARNESS_PATH,
    replay_summary_path: Path = SOURCE_REPLAY_SUMMARY_PATH,
) -> dict[str, Any]:
    """Verify the Gate-A1 freeze before any genuine source-artifact access."""

    # This ordering is a scientific contract and is covered by a negative test.
    from gate_a1 import verify_freeze

    freeze = read_json(freeze_path)
    verify_freeze(freeze)
    _require(
        harness_path.resolve() == SOURCE_HARNESS_PATH.resolve(),
        "genuine harness path is not the authenticated source harness",
    )
    _require(
        replay_summary_path.resolve() == SOURCE_REPLAY_SUMMARY_PATH.resolve(),
        "genuine replay path is not authenticated run-07",
    )
    _require(
        sha256_file(harness_path) == SOURCE_HARNESS_SHA256,
        "source harness SHA-256 differs",
    )
    _require(
        sha256_file(replay_summary_path) == SOURCE_REPLAY_SUMMARY_SHA256,
        "source replay summary SHA-256 differs",
    )
    harness = read_json(harness_path)
    replay = read_json(replay_summary_path)
    _require(
        sha256_file(TRACE_REPLAY_INPUTS_JSONL_PATH)
        == TRACE_REPLAY_INPUTS_JSONL_SHA256,
        "trace replay-input metadata SHA-256 differs",
    )
    replay_input_records: list[dict[str, Any]] = []
    with TRACE_REPLAY_INPUTS_JSONL_PATH.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                value = json.loads(line)
                _require(
                    isinstance(value, dict),
                    f"replay-input metadata line {line_number} is not an object",
                )
                replay_input_records.append(value)
    _require(len(replay_input_records) == 5, "trace replay-input count differs")
    sequence_ids = {row.get("sequence_id") for row in replay_input_records}
    token_positions = {row.get("token_position") for row in replay_input_records}
    absolute_positions = {row.get("absolute_position") for row in replay_input_records}
    context_lengths = {row.get("context_length") for row in replay_input_records}
    _require(len(sequence_ids) == 1, "trace sequence ID is inconsistent")
    _require(token_positions == {0}, "trace token position is inconsistent")
    _require(absolute_positions == {22}, "trace absolute position differs")
    _require(context_lengths == {23}, "trace context length differs")
    _require(
        all(
            row.get("graph_sha256") == GRAPH_SHA256
            and row.get("capture_map_sha256") == CAPTURE_MAP_SHA256
            for row in replay_input_records
        ),
        "trace replay-input graph binding differs",
    )
    evidence = harness.get("evidence_binding")
    _require(isinstance(evidence, Mapping), "source harness evidence binding is absent")
    expected_identities = {
        "model_sha256": MODEL_SHA256,
        "capture_manifest_sha256": TRACE_MANIFEST_SHA256,
        "graph_sha256": GRAPH_SHA256,
        "capture_map_sha256": CAPTURE_MAP_SHA256,
        "llama_cpp_commit": LLAMA_CPP_COMMIT,
    }
    for field, expected in expected_identities.items():
        _require(evidence.get(field) == expected, f"source harness {field} differs")
    _require(
        replay.get("model_sha256") == MODEL_SHA256
        and replay.get("manifest_sha256") == TRACE_MANIFEST_SHA256
        and replay.get("graph_sha256") == GRAPH_SHA256
        and replay.get("capture_map_sha256") == CAPTURE_MAP_SHA256
        and replay.get("llama_cpp_commit") == LLAMA_CPP_COMMIT,
        "source replay identities differ",
    )
    _require(
        replay.get("input_authentication_passed") is True,
        "source replay input authentication is false",
    )
    _require(
        replay.get("token_position") == 0,
        "source replay token position differs",
    )
    return {
        "freeze": freeze,
        "freeze_file_sha256": sha256_file(freeze_path),
        "harness": harness,
        "harness_sha256": SOURCE_HARNESS_SHA256,
        "replay": replay,
        "replay_sha256": SOURCE_REPLAY_SUMMARY_SHA256,
        "trace_replay_inputs_jsonl_sha256": TRACE_REPLAY_INPUTS_JSONL_SHA256,
        "trace_position": {
            "sequence_id": next(iter(sequence_ids)),
            "token_position": next(iter(token_positions)),
            "absolute_position": next(iter(absolute_positions)),
            "context_length": next(iter(context_lengths)),
        },
    }


def _source_module(name: str) -> Any:
    repo_root = SOURCE_DIR.parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    return importlib.import_module(
        f"experiments.rankbounds_k2_signed_directional_v1.src.{name}"
    )


def _retained_field_class(role: str) -> str:
    """Classify a pinned tape role; the default is exact-content-required.

    The retained harness was evaluated on Linux, while a local preflight may
    rebuild the same pinned graph on Windows. BLAS and libm are not required to
    produce byte-identical float64 intermediates across those environments.
    Only the arithmetic leaves enumerated here may differ. Every unlisted
    field—including all model/capture inputs and structural semantics—remains
    exact by default, so a new source-schema field cannot silently pass.
    """

    if role in {
        "suffix.static.attention_static.rope_cosine",
        "suffix.static.attention_static.rope_sine",
        "suffix.attention.static.rope_cosine",
        "suffix.attention.static.rope_sine",
    }:
        # These are derived with libm from an authenticated integer position
        # and frequency payload. Their effect is separately audited at RoPE.
        return "derived_from_authenticated_rope_position"

    if role in {
        "suffix.l39_attention_norm",
        "suffix.l39_attention_residual",
        "suffix.l39_moe_input",
        "suffix.final_hidden",
        "suffix.final_normalized",
        "suffix.requested_logits",
    }:
        return "runtime_derived_arithmetic"

    attention_arithmetic = {
        "input_value",
        "joint_q_gate",
        "query_heads_raw",
        "query_gate",
        "query_pre_rope",
        "query_post_rope",
        "key_flat",
        "key_pre_rope",
        "key_post_rope",
        "value_current",
        "active_key_cache",
        "active_value_cache",
        "probabilities",
        "pregate_heads",
        "gate_sigmoid",
        "gated_heads",
        "output",
    }
    if role.startswith("suffix.attention.") and role.removeprefix(
        "suffix.attention."
    ) in attention_arithmetic:
        return "runtime_derived_arithmetic"

    moe_arithmetic = {
        "router_logits",
        "routing_weights",
        "continuous_route_weight_sum",
        "authenticated_route_weight_sum",
        "route_weight_max_absolute_discrepancy",
        "route_weight_l2_discrepancy",
        "authenticated_x_down_max_absolute_discrepancy",
        "routed_aggregate",
        "shared_gate_scalar",
        "shared_gate_output",
        "shared_up_output",
        "shared_swiglu_output",
        "shared_down_output",
        "shared_gated_output",
        "output",
    }
    for prefix in ("layer38_moe.", "suffix.l39_moe."):
        if not role.startswith(prefix):
            continue
        suffix = role.removeprefix(prefix)
        if prefix == "suffix.l39_moe." and suffix == "input_value":
            return "runtime_derived_arithmetic"
        if suffix in moe_arithmetic:
            return "runtime_derived_arithmetic"
        if suffix.startswith("experts[") and suffix.endswith(
            (".gate_output", ".up_output", ".swiglu_output", ".down_output")
        ):
            return "runtime_derived_arithmetic"
        break
    return "exact_content_required"


def audit_runtime_against_retained_harness_fields(
    runtime_fields: Sequence[Mapping[str, Any]],
    retained_fields: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Fail closed on graph/input drift while reporting numerical leaf drift.

    A fresh sealed harness authenticates and re-hashes the trace and GGUF. The
    retained harness additionally fixes the expected tape inventory and direct
    scientific-input bytes. Environment-dependent *derived* float64 leaves are
    measured here but are authorized only by the separately frozen Gate-A1 and
    VJP checks; their historical byte hashes are never used as a tolerance.
    """

    def normalized(item: Mapping[str, Any]) -> dict[str, str]:
        result = {
            "role": str(item.get("role", "")),
            "type_tag": str(item.get("type_tag", "")),
            "content_sha256": str(item.get("content_sha256", "")),
        }
        _require(result["role"] != "", "harness tape field role is empty")
        _require(result["type_tag"] != "", "harness tape field type is empty")
        _require(
            len(result["content_sha256"]) == 64
            and all(
                character in "0123456789abcdef"
                for character in result["content_sha256"]
            ),
            f"harness tape field hash is invalid for {result['role']}",
        )
        return result

    runtime = [normalized(item) for item in runtime_fields]
    retained = [normalized(item) for item in retained_fields]
    _require(runtime and retained, "harness tape field inventory is empty")
    _require(
        len({item["role"] for item in runtime}) == len(runtime)
        and len({item["role"] for item in retained}) == len(retained),
        "harness tape field roles are duplicated",
    )
    runtime_inventory = [(item["role"], item["type_tag"]) for item in runtime]
    retained_inventory = [(item["role"], item["type_tag"]) for item in retained]
    _require(
        runtime_inventory == retained_inventory,
        "runtime harness tape role/type inventory differs from the retained harness",
    )

    runtime_by_role = {item["role"]: item for item in runtime}
    retained_by_role = {item["role"]: item for item in retained}
    classes = {item["role"]: _retained_field_class(item["role"]) for item in runtime}
    exact_input_roles = [
        item["role"]
        for item in runtime
        if classes[item["role"]] == "exact_content_required"
    ]
    _require(
        exact_input_roles,
        "retained authenticated-input tape projection is empty",
    )
    input_mismatches = [
        role
        for role in exact_input_roles
        if retained_by_role[role]["content_sha256"]
        != runtime_by_role[role]["content_sha256"]
    ]
    _require(
        not input_mismatches,
        "runtime harness authenticated input fields differ from the retained "
        f"harness: {input_mismatches[:8]}",
    )
    numerical_mismatches = [
        item["role"]
        for item in runtime
        if item["content_sha256"]
        != retained_by_role[item["role"]]["content_sha256"]
    ]
    exact_input_role_set = set(exact_input_roles)
    derived_mismatches = [
        role for role in numerical_mismatches if role not in exact_input_role_set
    ]
    _require(
        len(derived_mismatches) == len(numerical_mismatches),
        "an authenticated input mismatch was misclassified as derived numerical drift",
    )
    return {
        "field_count": len(runtime),
        "field_inventory_exact": True,
        "exact_content_required_field_count": len(exact_input_roles),
        "exact_content_required_fields_exact": True,
        "field_class_counts": {
            name: sum(field_class == name for field_class in classes.values())
            for name in (
                "exact_content_required",
                "derived_from_authenticated_rope_position",
                "runtime_derived_arithmetic",
            )
        },
        "all_numerical_leaf_fields_byte_exact": not numerical_mismatches,
        "derived_numerical_leaf_mismatch_count": len(derived_mismatches),
        "derived_numerical_leaf_mismatch_roles": derived_mismatches,
        "derived_numerical_leaf_byte_equality_required": False,
        "derived_numerical_authorization": (
            "separate_prefrozen_gate_a1_cache_alignment_and_gate_a2"
        ),
    }


def _active_mask(attention: Any) -> np.ndarray:
    static = attention.static
    active = np.asarray(static.active_cache_indices, dtype=np.int64)
    raw = np.asarray(static.additive_mask, dtype=np.float64)
    if raw.ndim == 1:
        return np.broadcast_to(raw[active], (static.query_heads, active.size))
    return raw[:, active]


def _margin_from_requested_logits(
    row_ids: object, logits: object, candidate: int, competitor: int
) -> np.ndarray:
    ids = np.asarray(row_ids, dtype=np.int64).reshape(-1)
    values = np.asarray(logits, dtype=np.float64).reshape(-1)
    _require(ids.shape == values.shape, "requested output rows/logits shapes differ")
    _require(candidate in ids and competitor in ids, "candidate/competitor rows are absent")
    candidate_value = values[int(np.flatnonzero(ids == candidate)[0])]
    competitor_value = values[int(np.flatnonzero(ids == competitor)[0])]
    return np.asarray([candidate_value - competitor_value], dtype=np.float64)


def f0_from_genuine_suffix_tape(
    tape: Any, *, candidate: int, competitor: int
) -> ForwardSnapshot:
    """Extract F0 boundaries from a validated sealed suffix tape."""

    attention = tape.attention
    key_cache = np.asarray(attention.active_key_cache, dtype=np.float64)
    value_cache = np.asarray(attention.active_value_cache, dtype=np.float64)
    query = np.asarray(attention.query_post_rope, dtype=np.float64)
    group = query.shape[0] // key_cache.shape[0]
    scores = np.stack(
        [key_cache[head // group] @ query[head] for head in range(query.shape[0])]
    )
    masked = scores * float(attention.static.scale) + _active_mask(attention)
    margin = _margin_from_requested_logits(
        tape.static.output_row_ids,
        tape.requested_logits,
        candidate,
        competitor,
    )
    return ForwardSnapshot(
        "F0",
        {
            "current_k_cache_row": attention.key_post_rope,
            "current_v_cache_row": attention.value_current,
            "q_dot_k_scores": scores,
            "masked_scaled_scores": masked,
            "softmax_probabilities": attention.probabilities,
            "probability_times_v": attention.pregate_heads,
            "attention_output": attention.output,
            "layer39_residual_output": tape.l39_attention_residual,
            "layer39_moe_input": tape.l39_moe_input,
            "final_hidden": tape.final_hidden,
            "selected_output_head_margin": margin,
        },
        F0_CONTRACT,
    ).validated()


def f1_from_genuine_suffix_tape(
    tape: Any, *, candidate: int, competitor: int
) -> ForwardSnapshot:
    """Rebuild the suffix with only the current K/V edge rounded to FP16."""

    source_vjp = _source_module("genuine_suffix_vjp")
    attention = tape.attention
    static = attention.static
    active = np.asarray(static.active_cache_indices, dtype=np.int64)
    write_active = tuple(int(item) for item in active).index(int(static.write_index))
    key_cache = np.asarray(static.captured_key_cache_after, dtype=np.float16)[
        :, active, :
    ].astype(np.float64)
    value_cache = np.asarray(static.captured_value_cache_after, dtype=np.float16)[
        :, active, :
    ].astype(np.float64)
    key_current = round_current_through_float16(attention.key_post_rope)
    value_current = round_current_through_float16(attention.value_current)
    key_cache[:, write_active, :] = key_current
    value_cache[:, write_active, :] = value_current
    query = np.asarray(attention.query_post_rope, dtype=np.float64)
    group = query.shape[0] // key_cache.shape[0]
    scores = np.stack(
        [key_cache[head // group] @ query[head] for head in range(query.shape[0])]
    )
    masked = scores * float(static.scale) + _active_mask(attention)
    probabilities = _softmax(masked)
    pregate = np.stack(
        [
            probabilities[head] @ value_cache[head // group]
            for head in range(query.shape[0])
        ]
    )
    gated = pregate * np.asarray(attention.gate_sigmoid, dtype=np.float64)
    attention_output = (
        np.asarray(attention.weights.output, dtype=np.float64) @ gated.reshape(-1)
    )
    residual = np.asarray(tape.l38_output, dtype=np.float64) + attention_output
    moe_input = _rmsnorm(
        residual,
        np.asarray(tape.static.l39_post_attention_norm_weight, dtype=np.float64),
        float(tape.static.rms_epsilon),
    )
    moe = source_vjp.build_moe_tape(
        moe_input,
        tape.static.l39_moe_weights,
        layer=39,
        authenticated_route_weights=tape.static.l39_authenticated_route_weights,
        authenticated_x_down=tape.static.l39_authenticated_x_down,
        authenticated_x_down_source=tape.static.l39_authenticated_x_down_source,
    )
    final_hidden = residual + np.asarray(moe.output, dtype=np.float64)
    final_normalized = _rmsnorm(
        final_hidden,
        np.asarray(tape.static.final_norm_weight, dtype=np.float64),
        float(tape.static.rms_epsilon),
    )
    logits = np.asarray(tape.static.output_weight_rows, dtype=np.float64) @ final_normalized
    margin = _margin_from_requested_logits(
        tape.static.output_row_ids, logits, candidate, competitor
    )
    return ForwardSnapshot(
        "F1",
        {
            "current_k_cache_row": key_current,
            "current_v_cache_row": value_current,
            "q_dot_k_scores": scores,
            "masked_scaled_scores": masked,
            "softmax_probabilities": probabilities,
            "probability_times_v": pregate,
            "attention_output": attention_output,
            "layer39_residual_output": residual,
            "layer39_moe_input": moe_input,
            "final_hidden": final_hidden,
            "selected_output_head_margin": margin,
        },
        F1_CONTRACT,
    ).validated()


def f2_from_authenticated_capture(
    capture: Any,
    tape: Any,
    *,
    candidate: int,
    competitor: int,
) -> ForwardSnapshot:
    """Read F2 boundaries from the authenticated capture without mutation."""

    replay = _source_module("genuine_two_layer_replay")
    roles = replay.ORDINAL_ROLES
    token = 0

    def load(role: str) -> Any:
        return capture.load_ordinal(token, roles[role].ordinal)

    attention = tape.attention
    static = attention.static
    active = np.asarray(static.active_cache_indices, dtype=np.int64)
    key_record = capture.require_ordinal(token, roles["l39_key_cache_after"].ordinal)
    value_record = capture.require_ordinal(
        token, roles["l39_value_cache_after"].ordinal
    )
    key_cache = replay.ggml_layer39_key_cache(
        key_record.load(),
        role="l39_key_cache_after",
        byte_strides=key_record.byte_strides,
    )
    value_cache = replay.ggml_layer39_value_cache(
        value_record.load(),
        role="l39_value_cache_after",
        byte_strides=value_record.byte_strides,
    )
    current_key_raw = replay.ggml_heads(
        load("l39_key_post_rope"), role="l39_key_post_rope"
    )
    current_value_raw = replay.ggml_vector(load("l39_value"), role="l39_value").reshape(
        static.kv_heads, static.head_width
    )
    validate_post_update_cache(
        CacheState(
            key_cache,
            value_cache,
            current_key_raw,
            current_value_raw,
            int(static.write_index),
            tuple(int(item) for item in static.active_cache_indices),
        )
    )
    scores_full = replay.ggml_attention_scores(
        load("l39_attention_scores"), role="l39_attention_scores"
    )
    probabilities_full = replay.ggml_attention_probabilities(
        load("l39_attention_probs"), role="l39_attention_probs"
    )
    scores = np.asarray(scores_full, dtype=np.float64)[:, active]
    probabilities = np.asarray(probabilities_full, dtype=np.float64)[:, active]
    masked = scores * float(static.scale) + _active_mask(attention)
    logits_all = replay.ggml_vector(load("final_logits"), role="final_logits")
    _require(
        0 <= candidate < logits_all.size and 0 <= competitor < logits_all.size,
        "candidate/competitor is outside captured vocabulary",
    )
    margin = np.asarray(
        [float(logits_all[candidate]) - float(logits_all[competitor])],
        dtype=np.float64,
    )
    return ForwardSnapshot(
        "F2",
        {
            "current_k_cache_row": np.ascontiguousarray(
                key_cache[:, int(static.write_index), :]
            ),
            "current_v_cache_row": np.ascontiguousarray(
                value_cache[:, int(static.write_index), :]
            ),
            "q_dot_k_scores": scores,
            "masked_scaled_scores": masked,
            "softmax_probabilities": probabilities,
            "probability_times_v": replay.ggml_vector(
                load("l39_attention_pregate"), role="l39_attention_pregate"
            ).reshape(static.query_heads, static.head_width),
            "attention_output": replay.ggml_vector(
                load("l39_attention_output"), role="l39_attention_output"
            ),
            "layer39_residual_output": replay.ggml_vector(
                load("l39_attention_residual"), role="l39_attention_residual"
            ),
            "layer39_moe_input": replay.ggml_vector(
                load("l39_moe_input"), role="l39_moe_input"
            ),
            "final_hidden": replay.ggml_vector(
                load("final_hidden"), role="final_hidden"
            ),
            "selected_output_head_margin": margin,
        },
        F2_CONTRACT,
    ).validated()


def build_genuine_alignment_from_sealed_objects(
    harness: Any,
    capture: Any,
    freeze_path: Path,
    *,
    candidate: int = 11,
    competitor: int = 1528,
) -> dict[str, Any]:
    """Build the genuine alignment after authenticating freeze, harness, trace."""

    metadata = authenticate_genuine_source_metadata(freeze_path)
    source_vjp = _source_module("genuine_suffix_vjp")
    raw_capture = _source_module("raw_capture_assembler")
    source_vjp.validate_harness_binding(harness)
    _require(
        isinstance(harness, source_vjp.GenuineSuffixVJPHarness),
        "cache alignment requires the genuine sealed harness factory",
    )
    evidence = harness.evidence_binding
    source_binding = metadata["harness"]["evidence_binding"]
    # The retained harness was sealed at the tested implementation checkpoint,
    # whereas the runtime harness is sealed at this experiment's descendant
    # commit.  The commit triad therefore changes the aggregate binding hash by
    # construction.  Authenticate every tape field and implementation
    # dependency instead of incorrectly requiring those two aggregate hashes
    # to be equal.
    # Importing the same pinned source as a namespace package changes only the
    # Python ``__module__`` spelling embedded in dataclass type tags (``src``
    # versus ``experiments....src``).  Those container-only hashes are not data
    # hashes.  Compare every leaf/scalar/array/sequence record exactly and bind
    # the implementation dependency bytes independently.
    runtime_fields = [
        asdict(item)
        for item in evidence.field_hashes
        if not item.type_tag.startswith("dataclass:")
    ]
    retained_fields = [
        dict(item)
        for item in source_binding.get("field_hashes", [])
        if not str(item.get("type_tag", "")).startswith("dataclass:")
    ]
    runtime_dependencies = [asdict(item) for item in evidence.dependency_hashes]
    retained_field_audit = audit_runtime_against_retained_harness_fields(
        runtime_fields, retained_fields
    )
    _require(
        runtime_dependencies == source_binding.get("dependency_hashes"),
        "runtime harness dependencies differ from the retained sealed harness",
    )
    _require(
        evidence.implementation_sha256 == source_binding.get("implementation_sha256"),
        "runtime suffix implementation differs from the retained sealed harness",
    )
    authenticated_capture = raw_capture.assemble_raw_capture(
        Path(capture.root),
        expected_manifest_sha256=TRACE_MANIFEST_SHA256,
        expected_model_sha256=MODEL_SHA256,
        expected_llama_cpp_commit=LLAMA_CPP_COMMIT,
        expected_capture_map_sha256=CAPTURE_MAP_SHA256,
        expected_graph_sha256=GRAPH_SHA256,
    )
    tape = harness.suffix_tape
    f0 = f0_from_genuine_suffix_tape(
        tape, candidate=candidate, competitor=competitor
    )
    f1 = f1_from_genuine_suffix_tape(
        tape, candidate=candidate, competitor=competitor
    )
    f2 = f2_from_authenticated_capture(
        authenticated_capture,
        tape,
        candidate=candidate,
        competitor=competitor,
    )
    static = tape.attention.static
    key_cache = np.asarray(static.captured_key_cache_after)
    value_cache = np.asarray(static.captured_value_cache_after)
    cache_hashes = {
        "captured_key_cache_after": array_record(key_cache),
        "captured_value_cache_after": array_record(value_cache),
        "F0_current_key": array_record(f0.boundaries["current_k_cache_row"]),
        "F0_current_value": array_record(f0.boundaries["current_v_cache_row"]),
        "F1_current_key": array_record(f1.boundaries["current_k_cache_row"]),
        "F1_current_value": array_record(f1.boundaries["current_v_cache_row"]),
        "F2_current_key": array_record(f2.boundaries["current_k_cache_row"]),
        "F2_current_value": array_record(f2.boundaries["current_v_cache_row"]),
    }
    trace_position = metadata["trace_position"]
    _require(
        int(static.write_index) == int(trace_position["absolute_position"])
        and len(static.active_cache_indices) == int(trace_position["context_length"]),
        "sealed suffix cache position differs from authenticated replay inputs",
    )
    binding = AlignmentBinding(
        sequence_id=str(trace_position["sequence_id"]),
        token_position=int(trace_position["token_position"]),
        absolute_position=int(trace_position["absolute_position"]),
        context_length=int(trace_position["context_length"]),
        candidate=candidate,
        competitor=competitor,
        cache_row_hashes=cache_hashes,
        gate_a1_freeze_sha256=metadata["freeze_file_sha256"],
        gate_a1_freeze_content_sha256=metadata["freeze"][
            "freeze_content_sha256"
        ],
        source_harness_sha256=metadata["harness_sha256"],
        source_harness_binding_sha256=evidence.binding_sha256,
        implementation_sha256=sha256_file(Path(__file__)),
    )
    artifact = build_alignment_artifact(f0, f1, f2, binding)
    artifact.pop("artifact_content_sha256", None)
    artifact["runtime_harness_binding_sha256"] = evidence.binding_sha256
    artifact["runtime_harness_commit_triad"] = asdict(evidence.commit_triad)
    artifact["retained_harness_binding_sha256"] = source_binding.get(
        "binding_sha256"
    )
    artifact["runtime_retained_harness_field_audit"] = retained_field_audit
    artifact["runtime_and_retained_tape_field_inventory_exact"] = True
    artifact["runtime_and_retained_exact_required_fields_exact"] = True
    artifact["runtime_and_retained_all_numerical_leaf_fields_byte_exact"] = (
        retained_field_audit["all_numerical_leaf_fields_byte_exact"]
    )
    artifact["runtime_and_retained_dependencies_exact"] = True
    artifact["artifact_content_sha256"] = canonical_json_sha256(artifact)
    return artifact


def build_genuine_alignment_from_reader(
    reader: Any,
    freeze_path: Path,
    *,
    candidate: int = 11,
    competitor: int = 1528,
    new_experiment_head: str | None = None,
) -> dict[str, Any]:
    """Construct the sealed source harness and alignment from a read-only reader.

    This is intentionally an explicit, potentially expensive accessor. It does
    no remote orchestration and is not called by controlled tests. The Gate-A1
    freeze and retained metadata are authenticated before trace payload or GGUF
    tensor access begins.
    """

    authenticate_genuine_source_metadata(freeze_path)
    replay = _source_module("genuine_two_layer_replay")
    source_vjp = _source_module("genuine_suffix_vjp")
    raw_capture = _source_module("raw_capture_assembler")
    capture = raw_capture.assemble_raw_capture(
        TRACE_DIR,
        expected_manifest_sha256=TRACE_MANIFEST_SHA256,
        expected_model_sha256=MODEL_SHA256,
        expected_llama_cpp_commit=LLAMA_CPP_COMMIT,
        expected_capture_map_sha256=CAPTURE_MAP_SHA256,
        expected_graph_sha256=GRAPH_SHA256,
    )
    model_binding = replay.authenticate_model_reader(reader)
    harness = source_vjp.build_genuine_suffix_vjp_harness(
        capture,
        reader,
        model_binding=model_binding,
        expected_capture_manifest_sha256=TRACE_MANIFEST_SHA256,
        token_position=0,
        requested_output_rows=(candidate, competitor),
        new_experiment_head=new_experiment_head,
    )
    return build_genuine_alignment_from_sealed_objects(
        harness,
        capture,
        freeze_path,
        candidate=candidate,
        competitor=competitor,
    )


__all__ = [
    "AXIS_CONTRACT",
    "AlignmentBinding",
    "CacheState",
    "ControlledForwardInputs",
    "DERIVATIVE_CONTRACT",
    "F0_CONTRACT",
    "F1_CONTRACT",
    "F2_CONTRACT",
    "ForwardSnapshot",
    "REQUIRED_BOUNDARIES",
    "SCHEMA",
    "array_record",
    "audit_runtime_against_retained_harness_fields",
    "authenticate_genuine_source_metadata",
    "build_alignment_artifact",
    "build_genuine_alignment_from_reader",
    "build_genuine_alignment_from_sealed_objects",
    "comparison_metrics",
    "controlled_forward_triplet",
    "f0_from_genuine_suffix_tape",
    "f1_from_genuine_suffix_tape",
    "f2_from_authenticated_capture",
    "round_current_through_float16",
    "validate_post_update_cache",
]
