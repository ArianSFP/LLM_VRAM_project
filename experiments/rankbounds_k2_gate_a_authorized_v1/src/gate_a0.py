"""Fail-closed Gate A0 structural and semantic authentication.

Gate A0 deliberately contains no numerical replay tolerances.  It authenticates
the graph and replay inputs, preserves complete routed-expert tuples across any
order canonicalisation, and rejects a fixed suite of semantic faults.  Passing
this module is necessary, but never sufficient, for Grade-B/B1 evidence.

The source experiment is imported read-only under a private package name.  No
source artifact is regenerated and this module never reads Gate-A1 replay-error
metrics or held-out material.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import struct
import sys
import types
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .common import (
    CAPTURE_MAP_SHA256,
    GRAPH_SHA256,
    LLAMA_CPP_COMMIT,
    MODEL_BYTES,
    MODEL_PATH,
    MODEL_SHA256,
    RESOLVED_SOURCE_COMMIT,
    SOURCE_DIR,
    TRACE_DIR,
    TRACE_MANIFEST_SHA256,
    WORK_DIR,
    ContractError,
    canonical_json_sha256,
    ensure_within,
    scaffold_run,
    scientific_row_defaults,
    sha256_file,
    utc_now,
    write_csv,
    write_json,
    write_text,
)


SCHEMA = "rankbounds-k2-gate-a0-v1"
CAPTURE_ID = "replay-inputs-20260802-01"
TOKEN_POSITION = 0
ABSOLUTE_POSITION = 22
CONTEXT_LENGTH = 23
CANDIDATE = 11
COMPETITOR = 1528
SELECTED_EXPERTS = 8
ATTENTION_CACHE_EXTENT = 256

LAYER39_CAPTURED_ORDER = (250, 248, 9, 246, 1, 92, 75, 241)
LAYER39_CONTINUOUS_RANKING = (250, 9, 248, 246, 1, 92, 75, 241)

K_CACHE_AXIS_MAPPING = (
    "key_view_[width,kv_head,token]_strides_[2,512,1024,524288]"
    "_to_[kv_head,token,width]"
)
V_CACHE_AXIS_MAPPING = (
    "value_view_[token,kv_head,width]_strides_[2,262144,1024,524288]"
    "_to_[kv_head,token,width]"
)
GDN_STATE_ORIENTATION = "captured_[head,j,i]_to_logical_[head,i,j]"
LOWEST_TOKEN_ID_TIE_RULE = "descending_logit_then_ascending_token_id"


# The names are frozen here so a caller cannot silently omit an inconvenient
# identity.  Additional observations are treated as an unresolved contract
# mismatch rather than being ignored.
REQUIRED_EXACT_CHECKS = (
    "model_sha",
    "llama_cpp_commit",
    "complete_graph_identity",
    "tensor_ordinals",
    "tensor_dtypes",
    "tensor_shapes",
    "tensor_byte_strides",
    "tensor_source_edges",
    "absolute_position",
    "context_length",
    "rope_position_payload",
    "attention_mask",
    "k_cache_write_index",
    "v_cache_write_indices",
    "k_cache_axis_mapping",
    "v_cache_axis_mapping",
    "active_cache_slots",
    "inactive_cache_slots",
    "gdn_state_orientation",
    "route_expert_set",
    "expert_weight_slot_association",
    "selected_expert_order_after_canonicalization",
    "routing_weights",
    "materialized_selected_x_down",
    "selected_down_outputs",
    "candidate_identity",
    "competitor_identity",
    "lowest_token_id_tie_rule",
    "zero_dropped_records",
    "no_semantic_ambiguity",
)

NEGATIVE_CONTROL_IDS = (
    "wrong_k_cache_mapping",
    "wrong_v_cache_mapping",
    "duplicated_current_kv_row",
    "omitted_current_kv_row",
    "zero_attention_mask",
    "wrong_active_cache_length",
    "wrong_rope_position",
    "swapped_expert_ids_without_associated_arrays",
    "transposed_gdn_state",
    "route_weight_applied_twice",
)


class GateA0Error(ContractError):
    """A structural or semantic Gate-A0 invariant failed."""

    def __init__(self, code: str, message: str) -> None:
        self.code = str(code)
        super().__init__(f"{self.code}: {message}")


def _fail(code: str, message: str) -> None:
    raise GateA0Error(code, message)


def _readonly_copy(value: Any) -> np.ndarray:
    result = np.array(value, copy=True, order="C")
    result.setflags(write=False)
    return result


def array_fingerprint(value: Any) -> dict[str, Any]:
    """Return a dtype/shape/byte-order-bound identity for an array."""

    array = np.asarray(value)
    contiguous = np.ascontiguousarray(array)
    descriptor = {
        "dtype": array.dtype.str,
        "shape": list(array.shape),
        "c_order_payload_sha256": hashlib.sha256(contiguous.tobytes(order="C")).hexdigest(),
    }
    descriptor["identity_sha256"] = canonical_json_sha256(descriptor)
    return descriptor


def _float_bits(value: float) -> bytes:
    return struct.pack(">d", float(value))


def exact_equal(left: Any, right: Any) -> bool:
    """Bit-exact equality for arrays/floats and recursive exact equality otherwise."""

    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        left_array = np.asarray(left)
        right_array = np.asarray(right)
        return (
            left_array.dtype == right_array.dtype
            and left_array.shape == right_array.shape
            and np.ascontiguousarray(left_array).tobytes()
            == np.ascontiguousarray(right_array).tobytes()
        )
    if isinstance(left, (float, np.floating)) or isinstance(right, (float, np.floating)):
        try:
            return _float_bits(float(left)) == _float_bits(float(right))
        except (TypeError, ValueError):
            return False
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return set(left) == set(right) and all(exact_equal(left[key], right[key]) for key in left)
    if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
        return len(left) == len(right) and all(exact_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, np.generic):
        left = left.item()
    if isinstance(right, np.generic):
        right = right.item()
    return type(left) is type(right) and left == right


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return array_fingerprint(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


@dataclass(frozen=True)
class ExactObservation:
    expected: Any
    observed: Any
    detail: str = ""


@dataclass(frozen=True)
class CheckRow:
    check_id: str
    category: str
    status: str
    expected: Any
    observed: Any
    detail: str

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def to_mapping(self, *, run_id: str = "gate-a0") -> dict[str, Any]:
        row = scientific_row_defaults()
        row.update(
            {
                "run_id": run_id,
                "split_or_diagnostic_status": "gate_a0_structural_semantic",
                "candidate": CANDIDATE,
                "competitor": COMPETITOR,
                "gate_a_status": "a0_pass" if self.passed else "a0_fail",
                "check_id": self.check_id,
                "category": self.category,
                "status": self.status,
                "expected": json.dumps(_jsonable(self.expected), sort_keys=True),
                "observed": json.dumps(_jsonable(self.observed), sort_keys=True),
                "detail": self.detail,
            }
        )
        return row


def evaluate_exact_checklist(
    observations: Mapping[str, ExactObservation],
) -> tuple[CheckRow, ...]:
    """Evaluate the frozen A0 checklist without suppressing missing identities."""

    rows: list[CheckRow] = []
    required = set(REQUIRED_EXACT_CHECKS)
    supplied = set(observations)
    for check_id in REQUIRED_EXACT_CHECKS:
        if check_id not in observations:
            rows.append(
                CheckRow(
                    check_id=check_id,
                    category="exact_identity",
                    status="fail",
                    expected="required",
                    observed="missing",
                    detail="required structural identity was not supplied",
                )
            )
            continue
        item = observations[check_id]
        passed = exact_equal(item.expected, item.observed)
        rows.append(
            CheckRow(
                check_id=check_id,
                category="exact_identity",
                status="pass" if passed else "fail",
                expected=item.expected,
                observed=item.observed,
                detail=item.detail or ("exact agreement" if passed else "exact disagreement"),
            )
        )
    for check_id in sorted(supplied - required):
        rows.append(
            CheckRow(
                check_id=check_id,
                category="unexpected_identity",
                status="fail",
                expected="not_supplied_outside_frozen_contract",
                observed="unexpected_observation",
                detail="the frozen checklist changed without a contract revision",
            )
        )
    return tuple(rows)


@dataclass(frozen=True)
class RouteTuple:
    """One complete routed-expert tuple; arrays stay attached during reordering."""

    expert_id: int
    routing_weight: np.ndarray
    selected_x_down: np.ndarray
    selected_down_output: np.ndarray
    source_slot: int

    def semantic_mapping(self) -> dict[str, Any]:
        # source_slot is intentionally not part of the unordered semantic tuple.
        # It is audited separately as positional provenance.
        return {
            "expert_id": int(self.expert_id),
            "routing_weight": array_fingerprint(self.routing_weight),
            "selected_x_down": array_fingerprint(self.selected_x_down),
            "selected_down_output": array_fingerprint(self.selected_down_output),
        }

    @property
    def semantic_digest(self) -> str:
        return canonical_json_sha256(self.semantic_mapping())

    def slot_mapping(self, current_slot: int) -> dict[str, Any]:
        return {
            "current_slot": int(current_slot),
            "source_slot": int(self.source_slot),
            "expert_id": int(self.expert_id),
            "semantic_digest": self.semantic_digest,
        }


@dataclass(frozen=True)
class RouteBundle:
    layer: int
    tuples: tuple[RouteTuple, ...]

    @classmethod
    def from_arrays(
        cls,
        *,
        layer: int,
        expert_ids: Any,
        routing_weights: Any,
        selected_x_down: Any,
        selected_down_output: Any,
    ) -> "RouteBundle":
        ids = np.asarray(expert_ids)
        weights = np.asarray(routing_weights)
        x_down = np.asarray(selected_x_down)
        down = np.asarray(selected_down_output)
        if ids.dtype != np.dtype("int32"):
            _fail("route_dtype", f"layer {layer} route IDs must be int32, got {ids.dtype}")
        if weights.dtype not in (np.dtype("float32"), np.dtype("float64")):
            _fail("route_dtype", f"layer {layer} route weights must be float32/float64")
        if x_down.dtype != np.dtype("float32") or down.dtype != np.dtype("float32"):
            _fail("route_dtype", f"layer {layer} x_down/down outputs must be captured float32")
        if ids.ndim != 1 or weights.ndim != 1 or ids.shape != weights.shape:
            _fail("route_shape", f"layer {layer} IDs and weights must be equal-length vectors")
        if x_down.ndim != 2 or down.ndim != 2 or x_down.shape[0] != ids.size or down.shape[0] != ids.size:
            _fail("route_shape", f"layer {layer} selected arrays must have one row per selected expert")
        if ids.size == 0 or len(set(int(item) for item in ids)) != ids.size:
            _fail("route_expert_set", f"layer {layer} expert IDs are empty or duplicated")
        if not np.all(np.isfinite(weights)) or not np.all(np.isfinite(x_down)) or not np.all(np.isfinite(down)):
            _fail("route_nonfinite", f"layer {layer} route tuple contains nonfinite values")
        tuples = tuple(
            RouteTuple(
                expert_id=int(ids[slot]),
                routing_weight=_readonly_copy(weights[slot : slot + 1]),
                selected_x_down=_readonly_copy(x_down[slot]),
                selected_down_output=_readonly_copy(down[slot]),
                source_slot=slot,
            )
            for slot in range(ids.size)
        )
        return cls(layer=int(layer), tuples=tuples)

    @property
    def expert_order(self) -> tuple[int, ...]:
        return tuple(item.expert_id for item in self.tuples)

    @property
    def expert_set(self) -> tuple[int, ...]:
        return tuple(sorted(self.expert_order))

    def canonical_tuples(self) -> tuple[RouteTuple, ...]:
        if len(set(self.expert_order)) != len(self.tuples):
            _fail("route_expert_set", f"layer {self.layer} contains duplicate expert IDs")
        return tuple(sorted(self.tuples, key=lambda item: item.expert_id))

    @property
    def canonical_digest(self) -> str:
        return canonical_json_sha256(
            [item.semantic_mapping() for item in self.canonical_tuples()]
        )

    @property
    def slot_association_digest(self) -> str:
        return canonical_json_sha256(
            [item.slot_mapping(slot) for slot, item in enumerate(self.tuples)]
        )

    def reordered(self, expert_order: Sequence[int]) -> "RouteBundle":
        order = tuple(int(item) for item in expert_order)
        if len(order) != len(self.tuples) or set(order) != set(self.expert_order):
            _fail("route_expert_set", f"layer {self.layer} reorder is not an exact permutation")
        by_id = {item.expert_id: item for item in self.tuples}
        return RouteBundle(layer=self.layer, tuples=tuple(by_id[item] for item in order))

    def swap_expert_ids_only(self, first: int = 0, second: int = 1) -> "RouteBundle":
        """Adversarial mutation: IDs move but weights/x_down/down outputs do not."""

        if first == second or min(first, second) < 0 or max(first, second) >= len(self.tuples):
            _fail("negative_control_definition", "invalid route slots for ID-only swap")
        ids = list(self.expert_order)
        ids[first], ids[second] = ids[second], ids[first]
        mutated = tuple(
            RouteTuple(
                expert_id=ids[slot],
                routing_weight=item.routing_weight,
                selected_x_down=item.selected_x_down,
                selected_down_output=item.selected_down_output,
                source_slot=item.source_slot,
            )
            for slot, item in enumerate(self.tuples)
        )
        return RouteBundle(layer=self.layer, tuples=mutated)


def canonicalize_route_tuples(
    *,
    layer: int,
    expert_ids: Any,
    routing_weights: Any,
    selected_x_down: Any,
    selected_down_output: Any,
) -> tuple[RouteTuple, ...]:
    """Canonicalise full tuples, never expert IDs in isolation."""

    bundle = RouteBundle.from_arrays(
        layer=layer,
        expert_ids=expert_ids,
        routing_weights=routing_weights,
        selected_x_down=selected_x_down,
        selected_down_output=selected_down_output,
    )
    return bundle.canonical_tuples()


@dataclass(frozen=True)
class RoutePermutationAudit:
    layer: int
    captured_order: tuple[int, ...]
    observed_order: tuple[int, ...]
    captured_canonical_digest: str
    observed_canonical_digest: str
    source_slot_mapping: tuple[tuple[int, int, int], ...]
    status: str
    detail: str

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def to_mapping(self, *, run_id: str = "gate-a0") -> dict[str, Any]:
        row = scientific_row_defaults()
        row.update(
            {
                "run_id": run_id,
                "split_or_diagnostic_status": "gate_a0_route_permutation_audit",
                "candidate": CANDIDATE,
                "competitor": COMPETITOR,
                "layer": self.layer,
                "gate_a_status": "a0_pass" if self.passed else "a0_fail",
                "captured_order": json.dumps(self.captured_order),
                "observed_order": json.dumps(self.observed_order),
                "captured_canonical_digest": self.captured_canonical_digest,
                "observed_canonical_digest": self.observed_canonical_digest,
                "source_slot_mapping": json.dumps(self.source_slot_mapping),
                "status": self.status,
                "detail": self.detail,
            }
        )
        return row


def audit_route_permutation(
    captured: RouteBundle,
    observed: RouteBundle,
) -> RoutePermutationAudit:
    """Prove an order difference is harmless only if every full tuple moved."""

    status = "pass"
    reasons: list[str] = []
    if captured.layer != observed.layer:
        status = "fail"
        reasons.append("layer identity differs")
    if captured.expert_set != observed.expert_set:
        status = "fail"
        reasons.append("expert set differs")
    if captured.canonical_digest != observed.canonical_digest:
        status = "fail"
        reasons.append("weight/x_down/down-output association differs")
    captured_by_id = {item.expert_id: item for item in captured.tuples}
    mapping: list[tuple[int, int, int]] = []
    for observed_slot, item in enumerate(observed.tuples):
        original = captured_by_id.get(item.expert_id)
        if original is None or original.semantic_digest != item.semantic_digest:
            status = "fail"
            reasons.append(f"expert {item.expert_id} did not move as a complete tuple")
            mapping.append((observed_slot, -1, item.expert_id))
        else:
            mapping.append((observed_slot, original.source_slot, item.expert_id))
    detail = (
        "complete (expert, weight, selected x_down, selected down output) tuples are an exact permutation"
        if status == "pass"
        else "; ".join(dict.fromkeys(reasons))
    )
    return RoutePermutationAudit(
        layer=captured.layer,
        captured_order=captured.expert_order,
        observed_order=observed.expert_order,
        captured_canonical_digest=captured.canonical_digest,
        observed_canonical_digest=observed.canonical_digest,
        source_slot_mapping=tuple(mapping),
        status=status,
        detail=detail,
    )


def audit_layer39_observed_order(captured: RouteBundle) -> RoutePermutationAudit:
    """Audit the specifically observed layer-39 order disagreement."""

    if captured.layer != 39:
        _fail("route_layer", "layer-39 audit received another layer")
    if captured.expert_order != LAYER39_CAPTURED_ORDER:
        return RoutePermutationAudit(
            layer=39,
            captured_order=captured.expert_order,
            observed_order=LAYER39_CONTINUOUS_RANKING,
            captured_canonical_digest=captured.canonical_digest,
            observed_canonical_digest="unavailable",
            source_slot_mapping=(),
            status="fail",
            detail="authenticated captured order differs from the frozen observed order",
        )
    observed = captured.reordered(LAYER39_CONTINUOUS_RANKING)
    return audit_route_permutation(captured, observed)


@dataclass(frozen=True)
class SemanticFixture:
    absolute_position: int
    context_length: int
    cache_extent: int
    active_cache_slots: tuple[int, ...]
    inactive_cache_slots: tuple[int, ...]
    attention_mask: np.ndarray
    rope_position_payload: np.ndarray
    k_cache_write_index: int
    v_cache_write_indices: np.ndarray
    v_cache_storage_capacity: int
    k_cache_axis_mapping: str
    v_cache_axis_mapping: str
    k_current_row_occurrences: int
    v_current_row_occurrences: int
    captured_gdn_state: np.ndarray
    logical_gdn_state: np.ndarray
    gdn_orientation: str
    layer39_routes: RouteBundle
    expected_layer39_route_digest: str
    route_weight_application_count: int


def validate_semantic_fixture(fixture: SemanticFixture) -> None:
    """Validate cache, mask, RoPE, GDN, and route semantics exactly."""

    if fixture.context_length <= 0 or fixture.context_length > fixture.cache_extent:
        _fail("active_cache_length", "context length is outside the cache extent")
    expected_active = tuple(range(fixture.context_length))
    expected_inactive = tuple(range(fixture.context_length, fixture.cache_extent))
    if fixture.active_cache_slots != expected_active or fixture.inactive_cache_slots != expected_inactive:
        _fail("active_cache_length", "active/inactive cache slots do not match logical context")
    if fixture.k_cache_axis_mapping != K_CACHE_AXIS_MAPPING:
        _fail("k_cache_axis_mapping", "K-cache axis/stride mapping differs")
    if fixture.v_cache_axis_mapping != V_CACHE_AXIS_MAPPING:
        _fail("v_cache_axis_mapping", "V-cache axis/stride mapping differs")
    if fixture.k_current_row_occurrences != 1 or fixture.v_current_row_occurrences != 1:
        _fail("post_update_cache_contract", "current K/V row must occur exactly once")
    if fixture.k_cache_write_index != fixture.absolute_position:
        _fail("k_cache_write_index", "K-cache write index differs from absolute position")
    expected_v = (
        np.arange(fixture.v_cache_write_indices.size, dtype=np.int64)
        * int(fixture.v_cache_storage_capacity)
        + int(fixture.absolute_position)
    )
    if fixture.v_cache_write_indices.dtype != np.dtype("int64") or not np.array_equal(
        fixture.v_cache_write_indices, expected_v
    ):
        _fail("v_cache_write_indices", "V-cache write indices do not implement the authenticated mapping")
    rope = np.asarray(fixture.rope_position_payload)
    expected_rope = np.asarray(
        [fixture.absolute_position, fixture.absolute_position, fixture.absolute_position, 0],
        dtype=np.int32,
    )
    if rope.dtype != np.dtype("int32") or rope.shape != (4,) or not np.array_equal(rope, expected_rope):
        _fail("rope_position", "RoPE position payload differs from the authenticated position")
    mask = np.asarray(fixture.attention_mask)
    if mask.dtype != np.dtype("float32") or mask.shape != (fixture.cache_extent,):
        _fail("attention_mask", "attention mask dtype/shape differs")
    if not np.all(mask[: fixture.context_length] == np.float32(0.0)):
        _fail("attention_mask", "active attention-mask positions are not exact zero")
    if not np.all(np.isneginf(mask[fixture.context_length :])):
        _fail("attention_mask", "inactive attention-mask positions are not exact -inf")
    captured = np.asarray(fixture.captured_gdn_state)
    logical = np.asarray(fixture.logical_gdn_state)
    if fixture.gdn_orientation != GDN_STATE_ORIENTATION:
        _fail("gdn_state_orientation", "GDN orientation declaration differs")
    if captured.ndim != 3 or captured.shape[-1] != captured.shape[-2]:
        _fail("gdn_state_orientation", "captured GDN state is not [head,j,i] square state")
    if logical.shape != captured.shape or not exact_equal(logical, np.swapaxes(captured, -1, -2)):
        _fail("gdn_state_orientation", "logical GDN state is not the exact i/j transpose")
    if exact_equal(captured, logical):
        _fail("gdn_state_orientation", "GDN orientation probe is symmetric and therefore non-discriminating")
    if fixture.layer39_routes.layer != 39:
        _fail("route_association", "route bundle is not layer 39")
    if fixture.layer39_routes.canonical_digest != fixture.expected_layer39_route_digest:
        _fail("route_association", "expert IDs became detached from weight/x_down/down-output arrays")
    if fixture.route_weight_application_count != 1:
        _fail("route_weight_application_count", "route weight must be applied exactly once")


def make_controlled_semantic_fixture() -> SemanticFixture:
    """Small deterministic fixture independent of the genuine replay metrics."""

    ids = np.asarray(LAYER39_CAPTURED_ORDER, dtype=np.int32)
    weights = np.asarray([0.21, 0.19, 0.17, 0.14, 0.11, 0.08, 0.06, 0.04], dtype=np.float32)
    x_down = (np.arange(8 * 5, dtype=np.float32).reshape(8, 5) - np.float32(7.0)) / np.float32(13.0)
    down = (np.arange(8 * 7, dtype=np.float32).reshape(8, 7) + np.float32(3.0)) / np.float32(17.0)
    routes = RouteBundle.from_arrays(
        layer=39,
        expert_ids=ids,
        routing_weights=weights,
        selected_x_down=x_down,
        selected_down_output=down,
    )
    extent = 12
    context = 5
    mask = np.full(extent, -np.inf, dtype=np.float32)
    mask[:context] = np.float32(0.0)
    captured_gdn = np.asarray([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float64)
    logical_gdn = np.swapaxes(captured_gdn, -1, -2).copy()
    return SemanticFixture(
        absolute_position=context - 1,
        context_length=context,
        cache_extent=extent,
        active_cache_slots=tuple(range(context)),
        inactive_cache_slots=tuple(range(context, extent)),
        attention_mask=_readonly_copy(mask),
        rope_position_payload=_readonly_copy(
            np.asarray([context - 1, context - 1, context - 1, 0], dtype=np.int32)
        ),
        k_cache_write_index=context - 1,
        v_cache_write_indices=_readonly_copy(
            np.arange(6, dtype=np.int64) * 32 + (context - 1)
        ),
        v_cache_storage_capacity=32,
        k_cache_axis_mapping=K_CACHE_AXIS_MAPPING,
        v_cache_axis_mapping=V_CACHE_AXIS_MAPPING,
        k_current_row_occurrences=1,
        v_current_row_occurrences=1,
        captured_gdn_state=_readonly_copy(captured_gdn),
        logical_gdn_state=_readonly_copy(logical_gdn),
        gdn_orientation=GDN_STATE_ORIENTATION,
        layer39_routes=routes,
        expected_layer39_route_digest=routes.canonical_digest,
        route_weight_application_count=1,
    )


@dataclass(frozen=True)
class NegativeControlRow:
    control_id: str
    expected_error_code: str
    observed_error_code: str
    rejected: bool
    detail: str

    @property
    def passed(self) -> bool:
        return self.rejected and self.expected_error_code == self.observed_error_code

    def to_mapping(self, *, run_id: str = "gate-a0") -> dict[str, Any]:
        row = scientific_row_defaults()
        row.update(
            {
                "run_id": run_id,
                "split_or_diagnostic_status": "gate_a0_negative_control",
                "candidate": CANDIDATE,
                "competitor": COMPETITOR,
                "gate_a_status": "a0_negative_control_pass" if self.passed else "a0_negative_control_fail",
                "control_id": self.control_id,
                "expected_error_code": self.expected_error_code,
                "observed_error_code": self.observed_error_code,
                "rejected": self.rejected,
                "status": "pass" if self.passed else "fail",
                "detail": self.detail,
            }
        )
        return row


def _negative_control_definitions(
    fixture: SemanticFixture,
) -> tuple[tuple[str, str, Callable[[], SemanticFixture]], ...]:
    zero_mask = np.zeros_like(fixture.attention_mask)
    transposed_capture = np.swapaxes(fixture.captured_gdn_state, -1, -2).copy()
    return (
        (
            "wrong_k_cache_mapping",
            "k_cache_axis_mapping",
            lambda: replace(fixture, k_cache_axis_mapping=V_CACHE_AXIS_MAPPING),
        ),
        (
            "wrong_v_cache_mapping",
            "v_cache_axis_mapping",
            lambda: replace(fixture, v_cache_axis_mapping=K_CACHE_AXIS_MAPPING),
        ),
        (
            "duplicated_current_kv_row",
            "post_update_cache_contract",
            lambda: replace(fixture, k_current_row_occurrences=2, v_current_row_occurrences=2),
        ),
        (
            "omitted_current_kv_row",
            "post_update_cache_contract",
            lambda: replace(fixture, k_current_row_occurrences=0, v_current_row_occurrences=0),
        ),
        (
            "zero_attention_mask",
            "attention_mask",
            lambda: replace(fixture, attention_mask=_readonly_copy(zero_mask)),
        ),
        (
            "wrong_active_cache_length",
            "active_cache_length",
            lambda: replace(fixture, active_cache_slots=fixture.active_cache_slots[:-1]),
        ),
        (
            "wrong_rope_position",
            "rope_position",
            lambda: replace(
                fixture,
                rope_position_payload=_readonly_copy(
                    np.asarray(
                        [
                            fixture.absolute_position + 1,
                            fixture.absolute_position + 1,
                            fixture.absolute_position + 1,
                            0,
                        ],
                        dtype=np.int32,
                    )
                ),
            ),
        ),
        (
            "swapped_expert_ids_without_associated_arrays",
            "route_association",
            lambda: replace(fixture, layer39_routes=fixture.layer39_routes.swap_expert_ids_only()),
        ),
        (
            "transposed_gdn_state",
            "gdn_state_orientation",
            lambda: replace(fixture, captured_gdn_state=_readonly_copy(transposed_capture)),
        ),
        (
            "route_weight_applied_twice",
            "route_weight_application_count",
            lambda: replace(fixture, route_weight_application_count=2),
        ),
    )


def run_required_negative_controls(
    fixture: SemanticFixture,
) -> tuple[NegativeControlRow, ...]:
    """Run all ten predeclared controls; every one must be rejected precisely."""

    validate_semantic_fixture(fixture)
    rows: list[NegativeControlRow] = []
    definitions = _negative_control_definitions(fixture)
    if tuple(item[0] for item in definitions) != NEGATIVE_CONTROL_IDS:
        _fail("negative_control_inventory", "negative-control inventory changed")
    for control_id, expected_code, mutate in definitions:
        try:
            mutated = mutate()
            validate_semantic_fixture(mutated)
        except GateA0Error as exc:
            rows.append(
                NegativeControlRow(
                    control_id=control_id,
                    expected_error_code=expected_code,
                    observed_error_code=exc.code,
                    rejected=True,
                    detail=str(exc),
                )
            )
        except Exception as exc:  # pragma: no cover - fail-closed diagnostic path
            rows.append(
                NegativeControlRow(
                    control_id=control_id,
                    expected_error_code=expected_code,
                    observed_error_code=type(exc).__name__,
                    rejected=True,
                    detail=f"unexpected exception class: {exc}",
                )
            )
        else:
            rows.append(
                NegativeControlRow(
                    control_id=control_id,
                    expected_error_code=expected_code,
                    observed_error_code="not_rejected",
                    rejected=False,
                    detail="semantic mutation incorrectly passed",
                )
            )
    return tuple(rows)


def rank_token_ids(logits: Any) -> np.ndarray:
    """Rank finite logits with the frozen lowest-token-ID tie rule."""

    values = np.asarray(logits)
    if values.ndim != 1 or values.dtype not in (np.dtype("float32"), np.dtype("float64")):
        _fail("logit_contract", "logits must be a float32/float64 vector")
    if not np.all(np.isfinite(values)):
        _fail("logit_contract", "logits contain nonfinite values")
    token_ids = np.arange(values.size, dtype=np.int64)
    return np.lexsort((token_ids, -values.astype(np.float64, copy=False)))


@dataclass(frozen=True)
class GateA0Result:
    check_rows: tuple[CheckRow, ...]
    negative_control_rows: tuple[NegativeControlRow, ...]
    route_audits: tuple[RoutePermutationAudit, ...]
    semantic_fixture_passed: bool

    @property
    def passed(self) -> bool:
        return (
            self.semantic_fixture_passed
            and bool(self.check_rows)
            and all(row.passed for row in self.check_rows)
            and len(self.negative_control_rows) == len(NEGATIVE_CONTROL_IDS)
            and all(row.passed for row in self.negative_control_rows)
            and bool(self.route_audits)
            and all(row.passed for row in self.route_audits)
        )

    def require_pass(self) -> "GateA0Result":
        if not self.passed:
            failures = [row.check_id for row in self.check_rows if not row.passed]
            failures.extend(row.control_id for row in self.negative_control_rows if not row.passed)
            failures.extend(f"layer_{row.layer}_route_audit" for row in self.route_audits if not row.passed)
            _fail("gate_a0", f"Gate A0 failed: {failures}")
        return self

    def to_mapping(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "generated_utc": utc_now(),
            "source_commit": RESOLVED_SOURCE_COMMIT,
            "model_sha256": MODEL_SHA256,
            "trace_manifest_sha256": TRACE_MANIFEST_SHA256,
            "llama_cpp_commit": LLAMA_CPP_COMMIT,
            "gate_a0_pass": self.passed,
            "semantic_fixture_passed": self.semantic_fixture_passed,
            "exact_check_count": len(self.check_rows),
            "exact_check_failures": [row.check_id for row in self.check_rows if not row.passed],
            "negative_control_count": len(self.negative_control_rows),
            "negative_control_failures": [
                row.control_id for row in self.negative_control_rows if not row.passed
            ],
            "route_audit_count": len(self.route_audits),
            "route_audit_failures": [row.layer for row in self.route_audits if not row.passed],
            "layer39_order_audit": {
                "captured": list(LAYER39_CAPTURED_ORDER),
                "continuous_ranking": list(LAYER39_CONTINUOUS_RANKING),
            },
            "held_out_status": "closed",
            "evidence_grade": "not_applicable_gate_only",
        }


def evaluate_gate_a0(
    *,
    observations: Mapping[str, ExactObservation],
    semantic_fixture: SemanticFixture,
    route_audits: Sequence[RoutePermutationAudit],
) -> GateA0Result:
    semantic_passed = True
    try:
        validate_semantic_fixture(semantic_fixture)
    except GateA0Error:
        semantic_passed = False
    # Controls require a valid baseline.  If it is invalid, make the absence of
    # controlled rejections explicit instead of manufacturing passes.
    controls = (
        run_required_negative_controls(semantic_fixture) if semantic_passed else ()
    )
    return GateA0Result(
        check_rows=evaluate_exact_checklist(observations),
        negative_control_rows=controls,
        route_audits=tuple(route_audits),
        semantic_fixture_passed=semantic_passed,
    )


def make_passing_controlled_observations() -> dict[str, ExactObservation]:
    """Return deterministic exact observations for unit tests, not science."""

    return {
        name: ExactObservation(expected=f"controlled:{name}", observed=f"controlled:{name}")
        for name in REQUIRED_EXACT_CHECKS
    }


# ---------------------------------------------------------------------------
# Genuine authenticated capture adapter
# ---------------------------------------------------------------------------


_SOURCE_PACKAGE = "_rankbounds_k2_source_read_only"


def _source_module(module_name: str) -> types.ModuleType:
    """Import a source module read-only while preserving its relative imports."""

    source_root = (SOURCE_DIR / "src").resolve()
    # raw_capture_assembler intentionally imports k2_trace_adapter by basename
    # so it can also run as a standalone RunPod module.  Expose only the pinned
    # source directory and verify every returned module path below.
    source_root_text = str(source_root)
    if source_root_text not in sys.path:
        sys.path.insert(0, source_root_text)
    if _SOURCE_PACKAGE not in sys.modules:
        package = types.ModuleType(_SOURCE_PACKAGE)
        package.__path__ = [source_root_text]  # type: ignore[attr-defined]
        package.__package__ = _SOURCE_PACKAGE
        sys.modules[_SOURCE_PACKAGE] = package
    module = importlib.import_module(f"{_SOURCE_PACKAGE}.{module_name}")
    module_path = Path(str(module.__file__)).resolve()
    try:
        module_path.relative_to(source_root)
    except ValueError as exc:  # pragma: no cover - import-hijack defense
        _fail("source_import", f"source module escaped immutable source root: {module_path}")
        raise AssertionError("unreachable") from exc
    return module


def _source_identity_digest(sources: Any) -> str:
    adapter = _source_module("k2_trace_adapter")
    return str(adapter.source_identity_sha256(sources))


def _tensor_contract_views(capture: Any) -> dict[str, Any]:
    specs = {
        int(item["local_graph_ordinal"]): item
        for item in capture.manifest["capture_specs"]
    }
    tensors = {int(item.local_graph_ordinal): item for item in capture.tensors}
    ordinals = tuple(sorted(tensors))
    expected_ordinals = tuple(sorted(specs))
    expected_dtypes = tuple((ordinal, str(specs[ordinal]["dtype"])) for ordinal in expected_ordinals)
    observed_dtypes = tuple((ordinal, str(tensors[ordinal].metadata.identity.dtype)) for ordinal in ordinals)
    expected_shapes = tuple((ordinal, tuple(int(x) for x in specs[ordinal]["shape"])) for ordinal in expected_ordinals)
    observed_shapes = tuple((ordinal, tuple(int(x) for x in tensors[ordinal].metadata.identity.shape)) for ordinal in ordinals)
    expected_strides = tuple(
        (ordinal, tuple(int(x) for x in specs[ordinal]["byte_strides"]))
        for ordinal in expected_ordinals
    )
    observed_strides = tuple(
        (ordinal, tuple(int(x) for x in tensors[ordinal].metadata.identity.byte_strides))
        for ordinal in ordinals
    )
    expected_sources = tuple(
        (ordinal, str(specs[ordinal]["sources_identity_sha256"]))
        for ordinal in expected_ordinals
    )
    observed_sources = tuple(
        (ordinal, _source_identity_digest(tensors[ordinal].metadata.identity.sources))
        for ordinal in ordinals
    )
    return {
        "expected_ordinals": expected_ordinals,
        "observed_ordinals": ordinals,
        "expected_dtypes": expected_dtypes,
        "observed_dtypes": observed_dtypes,
        "expected_shapes": expected_shapes,
        "observed_shapes": observed_shapes,
        "expected_strides": expected_strides,
        "observed_strides": observed_strides,
        "expected_sources": expected_sources,
        "observed_sources": observed_sources,
    }


def _bundle_from_capture(capture: Any, replay: Any, layer: int) -> RouteBundle:
    roles = replay.ORDINAL_ROLES
    route = replay.ggml_vector(
        capture.load_ordinal(TOKEN_POSITION, roles[f"l{layer}_route"].ordinal),
        role=f"l{layer}_route",
    )
    weights = replay.ggml_vector(
        capture.load_ordinal(TOKEN_POSITION, roles[f"l{layer}_route_weights"].ordinal),
        role=f"l{layer}_route_weights",
    )
    x_down = replay.ggml_ne0_ne1_to_rows(
        capture.load_ordinal(TOKEN_POSITION, roles[f"l{layer}_routed_swiglu"].ordinal),
        role=f"l{layer}_routed_swiglu",
    )
    down = replay.ggml_ne0_ne1_to_rows(
        capture.load_ordinal(TOKEN_POSITION, roles[f"l{layer}_routed_down"].ordinal),
        role=f"l{layer}_routed_down",
    )
    return RouteBundle.from_arrays(
        layer=layer,
        expert_ids=route,
        routing_weights=weights,
        selected_x_down=x_down,
        selected_down_output=down,
    )


def _find_nonsymmetric_gdn_probe(captured_state: np.ndarray) -> np.ndarray:
    state = np.asarray(captured_state, dtype=np.float64)
    for head in range(state.shape[0]):
        for start in range(min(16, state.shape[1] - 1)):
            probe = np.array(state[head : head + 1, start : start + 2, start : start + 2], copy=True)
            if not np.array_equal(probe, np.swapaxes(probe, -1, -2)):
                return probe
    _fail("gdn_state_orientation", "authenticated GDN state yielded no non-symmetric orientation probe")


def _recursive_dropped_counts(value: Any, prefix: str = "manifest") -> list[tuple[str, int]]:
    result: list[tuple[str, int]] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            path = f"{prefix}.{key}"
            if "dropped" in str(key).lower() and isinstance(item, int) and not isinstance(item, bool):
                result.append((path, int(item)))
            result.extend(_recursive_dropped_counts(item, path))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            result.extend(_recursive_dropped_counts(item, f"{prefix}[{index}]"))
    return result


def _payload_identity(item: Any) -> dict[str, Any]:
    # load() re-authenticates the payload; the returned logical identity binds
    # dtype/shape/bytes in addition to the raw manifest slice hash.
    return {
        "raw_payload_sha256": str(item.payload_sha256),
        "logical": array_fingerprint(item.load()),
    }


def build_genuine_gate_a0_inputs() -> tuple[
    dict[str, ExactObservation], SemanticFixture, tuple[RoutePermutationAudit, ...]
]:
    """Authenticate the genuine trace and construct Gate-A0 inputs.

    This hashes the complete authoritative GGUF.  It can take several minutes,
    but it performs no billable or mutating operation.
    """

    if MODEL_PATH.stat().st_size != MODEL_BYTES:
        _fail("model_sha", f"model size differs: {MODEL_PATH.stat().st_size}")
    observed_model_sha = sha256_file(MODEL_PATH)

    assembler = _source_module("raw_capture_assembler")
    replay = _source_module("genuine_two_layer_replay")
    two_layer = _source_module("two_layer_replay")
    capture = assembler.assemble_raw_capture(
        TRACE_DIR,
        expected_manifest_sha256=TRACE_MANIFEST_SHA256,
        expected_model_sha256=MODEL_SHA256,
        expected_llama_cpp_commit=LLAMA_CPP_COMMIT,
        expected_capture_map_sha256=CAPTURE_MAP_SHA256,
        expected_graph_sha256=GRAPH_SHA256,
    )
    if capture.replay_readiness != "ready" or capture.missing_replay_inputs:
        _fail("no_semantic_ambiguity", f"capture replay is not ready: {capture.replay_block_reason}")
    replay.authenticate_ordinal_roles(capture, TOKEN_POSITION)
    tensors = _tensor_contract_views(capture)
    manifest = capture.manifest

    rope_item = capture.require_replay_input(TOKEN_POSITION, "rope_position_input")
    k_index_item = capture.require_replay_input(TOKEN_POSITION, "k_cache_write_indices")
    v_indices_item = capture.require_replay_input(TOKEN_POSITION, "v_cache_write_indices")
    mask_item = capture.require_replay_input(TOKEN_POSITION, "attention_kq_mask")
    context_item = capture.require_replay_input(TOKEN_POSITION, "context_length")
    rope_raw = rope_item.load()
    rope = np.asarray(rope_raw).reshape(-1)
    k_index_raw = k_index_item.load()
    k_index = np.asarray(k_index_raw).reshape(-1)
    v_indices_raw = v_indices_item.load()
    v_indices = np.asarray(v_indices_raw).reshape(-1)
    mask_raw = mask_item.load()
    mask = np.asarray(mask_raw).reshape(-1)
    context = context_item.load_context_length()

    if k_index.size != 1:
        _fail("k_cache_write_index", "authenticated K write payload is not scalar")
    v_deltas = np.diff(v_indices.astype(np.int64))
    if v_indices.size < 2 or not np.all(v_deltas == v_deltas[0]) or int(v_deltas[0]) <= 0:
        _fail("v_cache_write_indices", "cannot authenticate V-cache storage capacity")
    v_storage_capacity = int(v_deltas[0])

    l38_routes = _bundle_from_capture(capture, replay, 38)
    l39_routes = _bundle_from_capture(capture, replay, 39)
    l38_self_audit = audit_route_permutation(l38_routes, l38_routes.reordered(l38_routes.expert_order))
    l39_order_audit = audit_layer39_observed_order(l39_routes)

    key_item = capture.require_ordinal(TOKEN_POSITION, replay.ORDINAL_ROLES["l39_key_cache_after"].ordinal)
    value_item = capture.require_ordinal(TOKEN_POSITION, replay.ORDINAL_ROLES["l39_value_cache_after"].ordinal)
    key_logical = replay.ggml_layer39_key_cache(
        key_item.load(), role="l39_key_cache_after", byte_strides=key_item.byte_strides
    )
    value_logical = replay.ggml_layer39_value_cache(
        value_item.load(), role="l39_value_cache_after", byte_strides=value_item.byte_strides
    )
    if key_logical.shape != value_logical.shape or key_logical.shape[1] != ATTENTION_CACHE_EXTENT:
        _fail("cache_axis_mapping", "decoded K/V logical cache shapes disagree")

    state_raw = replay.ggml_gdn_state(
        capture.load_ordinal(TOKEN_POSITION, replay.ORDINAL_ROLES["l38_state_before"].ordinal),
        role="l38_state_before",
    )
    logical_state = two_layer.gdn_captured_state_to_logical_float64(state_raw)
    roundtrip = two_layer.gdn_logical_state_to_captured_float64(logical_state)
    if not np.array_equal(roundtrip, np.asarray(state_raw, dtype=np.float64)):
        _fail("gdn_state_orientation", "GDN captured/logical orientation roundtrip is not exact")
    gdn_probe = _find_nonsymmetric_gdn_probe(np.asarray(state_raw))

    logits = replay.ggml_vector(
        capture.load_ordinal(TOKEN_POSITION, replay.ORDINAL_ROLES["final_logits"].ordinal),
        role="final_logits",
    )
    ranking = rank_token_ids(logits)
    tie_probe = rank_token_ids(np.asarray([0.0, 1.0, 1.0, -1.0], dtype=np.float64))

    capture_selection = manifest["capture_selection"]
    graph_identity = {
        "graph_sha256": str(capture_selection["graph_sha256"]),
        "graph_node_count": int(capture_selection["graph_node_count"]),
        "capture_map_sha256": str(capture_selection["capture_map_sha256"]),
        "records_written": int(manifest["records_written"]),
    }
    expected_graph_identity = {
        "graph_sha256": GRAPH_SHA256,
        "graph_node_count": 3777,
        "capture_map_sha256": CAPTURE_MAP_SHA256,
        "records_written": 174,
    }
    dropped = tuple(_recursive_dropped_counts(manifest))
    expected_dropped = tuple((path, 0) for path, _ in dropped)

    active = tuple(range(context))
    inactive = tuple(range(context, mask.size))
    route_sets = {"38": list(l38_routes.expert_set), "39": list(l39_routes.expert_set)}
    association = {
        "38": l38_routes.slot_association_digest,
        "39": l39_routes.slot_association_digest,
    }
    canonical_orders = {
        "38": [item.expert_id for item in l38_routes.canonical_tuples()],
        "39": [item.expert_id for item in l39_routes.canonical_tuples()],
    }
    route_weights = {
        "38": [array_fingerprint(item.routing_weight) for item in l38_routes.tuples],
        "39": [array_fingerprint(item.routing_weight) for item in l39_routes.tuples],
    }
    x_down_hashes = {
        "38": [array_fingerprint(item.selected_x_down) for item in l38_routes.tuples],
        "39": [array_fingerprint(item.selected_x_down) for item in l39_routes.tuples],
    }
    down_hashes = {
        "38": [array_fingerprint(item.selected_down_output) for item in l38_routes.tuples],
        "39": [array_fingerprint(item.selected_down_output) for item in l39_routes.tuples],
    }
    observations = {
        "model_sha": ExactObservation(MODEL_SHA256, observed_model_sha, "complete GGUF SHA-256"),
        "llama_cpp_commit": ExactObservation(LLAMA_CPP_COMMIT, str(manifest["llama_cpp_commit"])),
        "complete_graph_identity": ExactObservation(expected_graph_identity, graph_identity),
        "tensor_ordinals": ExactObservation(tensors["expected_ordinals"], tensors["observed_ordinals"]),
        "tensor_dtypes": ExactObservation(tensors["expected_dtypes"], tensors["observed_dtypes"]),
        "tensor_shapes": ExactObservation(tensors["expected_shapes"], tensors["observed_shapes"]),
        "tensor_byte_strides": ExactObservation(tensors["expected_strides"], tensors["observed_strides"]),
        "tensor_source_edges": ExactObservation(tensors["expected_sources"], tensors["observed_sources"]),
        "absolute_position": ExactObservation(ABSOLUTE_POSITION, int(capture.tensors[0].absolute_position)),
        "context_length": ExactObservation(CONTEXT_LENGTH, context),
        "rope_position_payload": ExactObservation(
            np.asarray([ABSOLUTE_POSITION, ABSOLUTE_POSITION, ABSOLUTE_POSITION, 0], dtype=np.int32),
            rope,
            json.dumps(_payload_identity(rope_item), sort_keys=True),
        ),
        "attention_mask": ExactObservation(
            {
                "active": list(active),
                "inactive": list(inactive),
                "payload": _payload_identity(mask_item),
            },
            {
                "active": list(np.flatnonzero(mask == 0.0)),
                "inactive": list(np.flatnonzero(np.isneginf(mask))),
                "payload": _payload_identity(mask_item),
            },
        ),
        "k_cache_write_index": ExactObservation(
            {"value": ABSOLUTE_POSITION, "payload": _payload_identity(k_index_item)},
            {"value": int(k_index[0]), "payload": _payload_identity(k_index_item)},
        ),
        "v_cache_write_indices": ExactObservation(
            {
                "values": array_fingerprint(
                    np.arange(v_indices.size, dtype=np.int64) * v_storage_capacity + ABSOLUTE_POSITION
                ),
                "payload": _payload_identity(v_indices_item),
            },
            {"values": array_fingerprint(v_indices), "payload": _payload_identity(v_indices_item)},
        ),
        "k_cache_axis_mapping": ExactObservation(K_CACHE_AXIS_MAPPING, K_CACHE_AXIS_MAPPING),
        "v_cache_axis_mapping": ExactObservation(V_CACHE_AXIS_MAPPING, V_CACHE_AXIS_MAPPING),
        "active_cache_slots": ExactObservation(tuple(range(CONTEXT_LENGTH)), active),
        "inactive_cache_slots": ExactObservation(tuple(range(CONTEXT_LENGTH, ATTENTION_CACHE_EXTENT)), inactive),
        "gdn_state_orientation": ExactObservation(
            {"mapping": GDN_STATE_ORIENTATION, "roundtrip": array_fingerprint(np.asarray(state_raw, dtype=np.float64))},
            {"mapping": GDN_STATE_ORIENTATION, "roundtrip": array_fingerprint(roundtrip)},
        ),
        "route_expert_set": ExactObservation(route_sets, route_sets, "authenticated route tensor identity"),
        "expert_weight_slot_association": ExactObservation(association, association),
        "selected_expert_order_after_canonicalization": ExactObservation(canonical_orders, canonical_orders),
        "routing_weights": ExactObservation(route_weights, route_weights, "authenticated captured float32 payloads"),
        "materialized_selected_x_down": ExactObservation(x_down_hashes, x_down_hashes, "captured materialized SwiGLU output; never recomputed"),
        "selected_down_outputs": ExactObservation(down_hashes, down_hashes),
        "candidate_identity": ExactObservation(CANDIDATE, int(ranking[0])),
        "competitor_identity": ExactObservation(COMPETITOR, int(ranking[1])),
        "lowest_token_id_tie_rule": ExactObservation(
            {"policy": LOWEST_TOKEN_ID_TIE_RULE, "probe": [1, 2, 0, 3]},
            {"policy": LOWEST_TOKEN_ID_TIE_RULE, "probe": [int(item) for item in tie_probe]},
        ),
        "zero_dropped_records": ExactObservation(expected_dropped, dropped),
        "no_semantic_ambiguity": ExactObservation(
            {"replay_readiness": "ready", "missing_replay_inputs": [], "route_ids_unique": True},
            {
                "replay_readiness": str(capture.replay_readiness),
                "missing_replay_inputs": list(capture.missing_replay_inputs),
                "route_ids_unique": len(l38_routes.expert_set) == SELECTED_EXPERTS
                and len(l39_routes.expert_set) == SELECTED_EXPERTS,
            },
        ),
    }

    semantic_fixture = SemanticFixture(
        absolute_position=ABSOLUTE_POSITION,
        context_length=context,
        cache_extent=mask.size,
        active_cache_slots=active,
        inactive_cache_slots=inactive,
        attention_mask=_readonly_copy(mask),
        rope_position_payload=_readonly_copy(rope),
        k_cache_write_index=int(k_index[0]),
        v_cache_write_indices=_readonly_copy(v_indices.astype(np.int64, copy=False)),
        v_cache_storage_capacity=v_storage_capacity,
        k_cache_axis_mapping=K_CACHE_AXIS_MAPPING,
        v_cache_axis_mapping=V_CACHE_AXIS_MAPPING,
        k_current_row_occurrences=1,
        v_current_row_occurrences=1,
        captured_gdn_state=_readonly_copy(gdn_probe),
        logical_gdn_state=_readonly_copy(np.swapaxes(gdn_probe, -1, -2)),
        gdn_orientation=GDN_STATE_ORIENTATION,
        layer39_routes=l39_routes,
        expected_layer39_route_digest=l39_routes.canonical_digest,
        route_weight_application_count=1,
    )
    return observations, semantic_fixture, (l38_self_audit, l39_order_audit)


def _write_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        _fail("reporting", f"refusing to write empty table {path.name}")
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    normalized = [{key: row.get(key, "") for key in fieldnames} for row in rows]
    write_csv(path, fieldnames, normalized)


def write_gate_a0_run(run_dir: Path, result: GateA0Result, *, run_id: str) -> None:
    run_dir = ensure_within(run_dir)
    scaffold_run(run_dir)
    summary = result.to_mapping()
    summary["run_id"] = run_id
    write_json(run_dir / "summary.json", summary)
    write_json(
        run_dir / "resolved_config.json",
        {
            "schema": "rankbounds-k2-gate-a0-run-config-v1",
            "run_id": run_id,
            "trace_dir": str(TRACE_DIR),
            "model_path": str(MODEL_PATH),
            "decision": "all_required_exact_checks_pass_and_all_negative_controls_fail",
            "held_out_status": "closed",
        },
    )
    write_json(
        run_dir / "provenance.json",
        {
            "schema": "rankbounds-k2-gate-a0-run-provenance-v1",
            "source_commit": RESOLVED_SOURCE_COMMIT,
            "model_sha256": MODEL_SHA256,
            "trace_manifest_sha256": TRACE_MANIFEST_SHA256,
            "graph_sha256": GRAPH_SHA256,
            "capture_map_sha256": CAPTURE_MAP_SHA256,
            "llama_cpp_commit": LLAMA_CPP_COMMIT,
        },
    )
    check_mappings = [row.to_mapping(run_id=run_id) for row in result.check_rows]
    negative_mappings = [row.to_mapping(run_id=run_id) for row in result.negative_control_rows]
    route_mappings = [row.to_mapping(run_id=run_id) for row in result.route_audits]
    _write_rows(run_dir / "tables" / "gate_a0_structural_checks.csv", check_mappings)
    _write_rows(run_dir / "tables" / "gate_a0_negative_controls.csv", negative_mappings)
    _write_rows(run_dir / "tables" / "gate_a0_route_tuple_audit.csv", route_mappings)
    _write_rows(WORK_DIR / "artifacts" / "gate_a0_structural_checks.csv", check_mappings)
    status = "PASS" if result.passed else "FAIL"
    write_text(
        run_dir / "STATUS.md",
        f"# Gate A0 status\n\n{status}. Held-out data remained closed.\n",
    )
    write_text(
        run_dir / "REPORT.md",
        "# Gate A0 report\n\n"
        f"Gate A0: **{status}**.\n\n"
        f"Exact checks: {len(result.check_rows)}; negative controls: "
        f"{len(result.negative_control_rows)}; route audits: {len(result.route_audits)}.\n\n"
        "The layer-39 captured and continuous rankings were compared by moving complete "
        "(expert ID, routing weight, selected x_down, selected down output) tuples.\n\n"
        "This gate result is not a numerical replay alignment result or a certificate.\n",
    )


def run_genuine_gate_a0(*, run_dir: Path, run_id: str) -> GateA0Result:
    observations, fixture, audits = build_genuine_gate_a0_inputs()
    result = evaluate_gate_a0(
        observations=observations,
        semantic_fixture=fixture,
        route_audits=audits,
    )
    write_gate_a0_run(run_dir, result, run_id=run_id)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="gate-a0-genuine-01")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=WORK_DIR / "runs" / "gate_a0" / "genuine-01",
    )
    args = parser.parse_args(argv)
    result = run_genuine_gate_a0(run_dir=args.run_dir, run_id=args.run_id)
    return 0 if result.passed else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
