"""Gate-A2 authorization for the sealed continuous-current suffix VJP.

The source VJP remains the derivative of F0: prior cache rows are authenticated
FP16 constants and the current K/V row is unrounded float64.  This module does
not differentiate the literal FP16 cast and does not use a straight-through
estimator.  It adds an external, fail-closed authorization layer which:

* authenticates passed A0, A1, and cache-forward-alignment artifacts;
* checks six frozen derivative boundaries with deterministic directions and
  coordinates over an exact eight-step finite-difference sweep;
* optionally compares against an independent PyTorch float64 forward;
* recomputes Grade-B1 selected-slot adjoints from authenticated captured route
  weights, never the source tape's continuous route weights; and
* emits an A2 pass only for a sealed genuine source harness and scientific
  prerequisite binding.

Controlled fixtures exercise the machinery but can never produce an A2 pass.
No genuine trajectory is executed at import time or by the controlled tests.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .common import (
    CAPTURE_MAP_SHA256,
    GRAPH_SHA256,
    LLAMA_CPP_COMMIT,
    MODEL_SHA256,
    RESOLVED_SOURCE_COMMIT,
    TRACE_MANIFEST_SHA256,
    WORK_DIR,
    ContractError,
    canonical_json_sha256,
    ensure_within,
    read_json,
    run_git,
    scaffold_run,
    scientific_row_defaults,
    sha256_file,
    utc_now,
    write_csv,
    write_json,
    write_text,
)
from .gate_a0 import _source_module


AUTHORIZATION_SCHEMA = "rankbounds-k2-genuine-vjp-authorization-v1"
PREREQUISITE_SCHEMA = "rankbounds-k2-vjp-prerequisite-binding-v1"
FD_RECORD_SCHEMA = "rankbounds-k2-vjp-finite-difference-record-v1"
BOUNDARY_SUMMARY_SCHEMA = "rankbounds-k2-vjp-boundary-summary-v1"
TORCH_AUDIT_SCHEMA = "rankbounds-k2-vjp-torch-audit-v1"
IDENTITY_SCHEMA = "rankbounds-k2-vjp-direct-identity-v1"
ROUTE_WEIGHT_BINDING_SCHEMA = "rankbounds-k2-captured-route-weight-binding-v1"

GATE_A0_SCHEMA = "rankbounds-k2-gate-a0-v1"
GATE_A1_SCHEMA = "rankbounds-gate-a1-genuine-decision-v1"
CACHE_ALIGNMENT_SCHEMA = "rankbounds-vjp-empirical-cache-forward-alignment-v1"
CACHE_AUTHORIZATION_SCHEMA = (
    "rankbounds-k2-cache-forward-vjp-authorization-decision-v1"
)
CACHE_MEASUREMENT_F0_CONTRACT = (
    "authenticated_prior_float16_cache_constants;"
    "current_kv_unrounded_continuous_float64"
)
CACHE_MEASUREMENT_F1_CONTRACT = (
    "authenticated_prior_float16_cache_constants;"
    "current_kv_round_to_nearest_even_binary16_then_float64"
)
CACHE_MEASUREMENT_F2_CONTRACT = (
    "captured_llama_cpp_empirical_backend_float16_cache"
)
CACHE_MEASUREMENT_DERIVATIVE_CONTRACT = (
    "VJP_is_derivative_of_F0_only;no_derivative_through_literal_float16_cast;"
    "no_straight_through_estimator"
)
CACHE_REQUIRED_BOUNDARIES = (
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

CANDIDATE = 11
COMPETITOR = 1528
SEQUENCE_ID = "k2-smoke-replay-inputs-20260802-01"
TOKEN_POSITION = 0

FINITE_DIFFERENCE_STEPS = (
    1.0e-2,
    3.0e-3,
    1.0e-3,
    3.0e-4,
    1.0e-4,
    3.0e-5,
    1.0e-5,
    3.0e-6,
)
BEST_STEP_RULE = (
    "minimum_true_relative_error_then_absolute_error_then_larger_step_"
    "within_roundoff_plateau"
)
RANDOM_DIRECTION_COUNT = 16
SAMPLED_COORDINATE_COUNT = 16
DETERMINISTIC_SEED = 20260802

MANUAL_VS_PYTORCH_MAX_ABSOLUTE_ERROR = 5.0e-10
RANDOM_DIRECTION_MAX_RELATIVE_ERROR = 5.0e-7
SAMPLED_COORDINATE_MAX_RELATIVE_ERROR = 5.0e-6
ZERO_DERIVATIVE_MAX_ABSOLUTE_ERROR = MANUAL_VS_PYTORCH_MAX_ABSOLUTE_ERROR

REQUIRED_BOUNDARIES = (
    "layer39_moe_output",
    "layer39_moe_input",
    "layer38_output",
    "layer38_routed_aggregate",
    "layer38_moe_input",
    "selected_expert_down_output_slots",
)

THRESHOLD_CONTRACT: Mapping[str, Any] = {
    "schema": "rankbounds-k2-enabled-vjp-thresholds-v1",
    "enabled": True,
    "selected_from_genuine_observations": False,
    "manual_vs_pytorch_max_absolute_error": MANUAL_VS_PYTORCH_MAX_ABSOLUTE_ERROR,
    "random_direction_max_relative_error": RANDOM_DIRECTION_MAX_RELATIVE_ERROR,
    "sampled_coordinate_max_relative_error": SAMPLED_COORDINATE_MAX_RELATIVE_ERROR,
    "zero_derivative_max_absolute_error": ZERO_DERIVATIVE_MAX_ABSOLUTE_ERROR,
    "steps": list(FINITE_DIFFERENCE_STEPS),
    "best_step_rule": BEST_STEP_RULE,
    "directions_per_boundary": RANDOM_DIRECTION_COUNT,
    "coordinates_per_boundary": SAMPLED_COORDINATE_COUNT,
    "threshold_loosening_after_genuine_access": False,
}

_SCIENTIFIC_PREREQUISITE_SEAL = object()
_CONTROLLED_PREREQUISITE_SEAL = object()
_SCIENTIFIC_ROUTE_WEIGHT_SEAL = object()
_CONTROLLED_ROUTE_WEIGHT_SEAL = object()


class VJPAuthorizationError(ContractError):
    """A derivative or authorization invariant failed closed."""

    def __init__(self, code: str, message: str) -> None:
        self.code = str(code)
        super().__init__(f"{self.code}: {message}")


def _fail(code: str, message: str) -> None:
    raise VJPAuthorizationError(code, message)


def _sha256_text(value: Any, *, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        _fail("identity", f"{name} is not a lowercase SHA-256")
    return value


def _commit_text(value: Any, *, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 40
        or any(character not in "0123456789abcdef" for character in value)
    ):
        _fail("identity", f"{name} is not a pinned lowercase Git commit")
    return value


def _readonly_array(value: Any, *, dtype: np.dtype[Any] | None = None) -> np.ndarray:
    raw = np.asarray(value)
    if dtype is not None and raw.dtype != dtype:
        _fail("dtype", f"array dtype {raw.dtype} differs from required {dtype}")
    result = np.array(raw, copy=True, order="C")
    result.setflags(write=False)
    return result


def _array_sha256(value: Any) -> str:
    array = np.asarray(value)
    contiguous = np.ascontiguousarray(array)
    header = json.dumps(
        {"dtype": array.dtype.str, "shape": list(array.shape)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(header + b"\0" + contiguous.tobytes(order="C")).hexdigest()


def _exact_array_equal(left: Any, right: Any) -> bool:
    a = np.asarray(left)
    b = np.asarray(right)
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and np.ascontiguousarray(a).tobytes(order="C")
        == np.ascontiguousarray(b).tobytes(order="C")
    )


def _canonical_payload_hash(payload: Mapping[str, Any]) -> str:
    return canonical_json_sha256(payload)


def validate_threshold_contract() -> str:
    """Bind enabled A2 thresholds to the frozen source values and config file."""

    source = _source_module("genuine_suffix_vjp")
    frozen = dict(source.FROZEN_DISABLED_VALIDATION_THRESHOLDS)
    expected_source_values = {
        "manual_vs_torch_max_absolute_error": MANUAL_VS_PYTORCH_MAX_ABSOLUTE_ERROR,
        "random_direction_max_relative_error": RANDOM_DIRECTION_MAX_RELATIVE_ERROR,
        "sampled_coordinate_max_relative_error": SAMPLED_COORDINATE_MAX_RELATIVE_ERROR,
    }
    if frozen.get("enabled") is not False or frozen.get("selected_from_genuine_observations") is not False:
        _fail("threshold_contract", "source VJP thresholds were not frozen disabled a priori")
    for key, expected in expected_source_values.items():
        if frozen.get(key) != expected:
            _fail("threshold_contract", f"source frozen threshold {key} differs")
    config_path = WORK_DIR / "config" / "vjp_authorization.json"
    config = read_json(config_path)
    expected_config = {
        "schema": "rankbounds-k2-vjp-authorization-config-v1",
        "layers": [38, 39],
        "thresholds": {
            "manual_vs_pytorch_max_absolute_error": MANUAL_VS_PYTORCH_MAX_ABSOLUTE_ERROR,
            "random_direction_max_relative_error": RANDOM_DIRECTION_MAX_RELATIVE_ERROR,
            "sampled_coordinate_max_relative_error": SAMPLED_COORDINATE_MAX_RELATIVE_ERROR,
        },
        "directions_per_boundary": RANDOM_DIRECTION_COUNT,
        "coordinates_per_boundary": SAMPLED_COORDINATE_COUNT,
        "finite_difference_steps": list(FINITE_DIFFERENCE_STEPS),
        "best_step_rule": BEST_STEP_RULE,
        "threshold_loosening_after_genuine_access": False,
    }
    if config != expected_config:
        _fail("threshold_contract", "checked-in VJP authorization config differs")
    return sha256_file(config_path)


@dataclass(frozen=True)
class PrerequisiteBinding:
    source_commit: str
    implementation_commit: str
    model_sha256: str
    trace_manifest_sha256: str
    graph_sha256: str
    llama_cpp_commit: str
    sequence_id: str
    token_position: int
    candidate: int
    competitor: int
    gate_a0_artifact_sha256: str
    gate_a1_artifact_sha256: str
    cache_alignment_artifact_sha256: str
    cache_authorization_artifact_sha256: str
    runtime_f0_harness_binding_sha256: str
    cache_edge_contract: str
    scientific: bool
    binding_sha256: str
    _seal: object = field(repr=False, compare=False)

    def payload(self) -> dict[str, Any]:
        return {
            "schema": PREREQUISITE_SCHEMA,
            "source_commit": self.source_commit,
            "implementation_commit": self.implementation_commit,
            "model_sha256": self.model_sha256,
            "trace_manifest_sha256": self.trace_manifest_sha256,
            "graph_sha256": self.graph_sha256,
            "llama_cpp_commit": self.llama_cpp_commit,
            "sequence_id": self.sequence_id,
            "token_position": self.token_position,
            "candidate": self.candidate,
            "competitor": self.competitor,
            "gate_a0_artifact_sha256": self.gate_a0_artifact_sha256,
            "gate_a1_artifact_sha256": self.gate_a1_artifact_sha256,
            "cache_alignment_artifact_sha256": self.cache_alignment_artifact_sha256,
            "cache_authorization_artifact_sha256": (
                self.cache_authorization_artifact_sha256
            ),
            "runtime_f0_harness_binding_sha256": (
                self.runtime_f0_harness_binding_sha256
            ),
            "cache_edge_contract": self.cache_edge_contract,
            "scientific": self.scientific,
        }

    def validate(self, *, require_scientific: bool) -> None:
        if self._seal not in (
            _SCIENTIFIC_PREREQUISITE_SEAL,
            _CONTROLLED_PREREQUISITE_SEAL,
        ):
            _fail("prerequisite_seal", "prerequisite binding was caller-constructed")
        if require_scientific and (
            not self.scientific or self._seal is not _SCIENTIFIC_PREREQUISITE_SEAL
        ):
            _fail("prerequisite_seal", "scientific authorization requires path-authenticated prerequisites")
        _commit_text(self.source_commit, name="source_commit")
        _commit_text(self.implementation_commit, name="implementation_commit")
        for name, value in (
            ("model_sha256", self.model_sha256),
            ("trace_manifest_sha256", self.trace_manifest_sha256),
            ("graph_sha256", self.graph_sha256),
            ("gate_a0_artifact_sha256", self.gate_a0_artifact_sha256),
            ("gate_a1_artifact_sha256", self.gate_a1_artifact_sha256),
            ("cache_alignment_artifact_sha256", self.cache_alignment_artifact_sha256),
            (
                "cache_authorization_artifact_sha256",
                self.cache_authorization_artifact_sha256,
            ),
            (
                "runtime_f0_harness_binding_sha256",
                self.runtime_f0_harness_binding_sha256,
            ),
            ("binding_sha256", self.binding_sha256),
        ):
            _sha256_text(value, name=name)
        if (
            self.source_commit != RESOLVED_SOURCE_COMMIT
            or self.model_sha256 != MODEL_SHA256
            or self.trace_manifest_sha256 != TRACE_MANIFEST_SHA256
            or self.graph_sha256 != GRAPH_SHA256
            or self.llama_cpp_commit != LLAMA_CPP_COMMIT
            or self.sequence_id != SEQUENCE_ID
            or self.token_position != TOKEN_POSITION
            or self.candidate != CANDIDATE
            or self.competitor != COMPETITOR
        ):
            _fail("prerequisite_identity", "prerequisite authoritative identity differs")
        source_vjp = _source_module("genuine_suffix_vjp")
        if self.cache_edge_contract != source_vjp.CACHE_EDGE_CONTRACT:
            _fail("cache_edge_contract", "VJP is not bound to the F0 continuous-current cache edge")
        if _canonical_payload_hash(self.payload()) != self.binding_sha256:
            _fail("prerequisite_binding", "prerequisite binding digest changed")


def require_runtime_f0_harness_binding(
    prerequisites: PrerequisiteBinding, observed_binding_sha256: str
) -> None:
    """Require A2 to differentiate the exact harness measured as cache F0."""

    prerequisites.validate(require_scientific=prerequisites.scientific)
    observed = _sha256_text(
        observed_binding_sha256, name="observed runtime F0 harness binding"
    )
    if observed != prerequisites.runtime_f0_harness_binding_sha256:
        _fail(
            "harness_binding",
            "A2 harness is not byte-identical to the runtime F0 harness measured by cache alignment",
        )


def _identity_from_rows(rows: Sequence[Mapping[str, Any]], key: str) -> set[Any]:
    return {row.get(key) for row in rows}


def _validate_prerequisite_payloads(
    *,
    gate_a0: Mapping[str, Any],
    gate_a1: Mapping[str, Any],
    cache_alignment: Mapping[str, Any],
    cache_authorization: Mapping[str, Any],
    cache_alignment_artifact_sha256: str,
    implementation_commit: str,
) -> tuple[str, str]:
    if gate_a0.get("schema") != GATE_A0_SCHEMA or gate_a0.get("gate_a0_pass") is not True:
        _fail("gate_a0_prerequisite", "authenticated Gate A0 artifact did not pass")
    if gate_a0.get("exact_check_failures") not in ([], ()):
        _fail("gate_a0_prerequisite", "Gate A0 exact checks contain failures")
    if gate_a0.get("negative_control_failures") not in ([], ()):
        _fail("gate_a0_prerequisite", "Gate A0 negative controls contain failures")
    if gate_a0.get("route_audit_failures") not in ([], ()):
        _fail("gate_a0_prerequisite", "Gate A0 route audits contain failures")
    for key, expected in (
        ("source_commit", RESOLVED_SOURCE_COMMIT),
        ("model_sha256", MODEL_SHA256),
        ("trace_manifest_sha256", TRACE_MANIFEST_SHA256),
        ("llama_cpp_commit", LLAMA_CPP_COMMIT),
    ):
        if gate_a0.get(key) != expected:
            _fail("gate_a0_prerequisite", f"Gate A0 {key} differs")

    if gate_a1.get("schema") != GATE_A1_SCHEMA or gate_a1.get("gate_a1_pass") is not True:
        _fail("gate_a1_prerequisite", "authenticated Gate A1 artifact did not pass")
    if gate_a1.get("negative_controls_all_rejected") is not True:
        _fail("gate_a1_prerequisite", "Gate A1 negative controls were not all rejected")
    if int(gate_a1.get("failed_boundary_count", -1)) != 0:
        _fail("gate_a1_prerequisite", "Gate A1 contains failed boundaries")
    rows = gate_a1.get("boundary_rows")
    if not isinstance(rows, list) or not rows or any(row.get("boundary_pass") is not True for row in rows):
        _fail("gate_a1_prerequisite", "Gate A1 boundary inventory is missing or failed")
    if _identity_from_rows(rows, "source_commit") != {RESOLVED_SOURCE_COMMIT}:
        _fail("gate_a1_prerequisite", "Gate A1 row source identity differs")
    if _identity_from_rows(rows, "model_sha") != {MODEL_SHA256}:
        _fail("gate_a1_prerequisite", "Gate A1 row model identity differs")
    if _identity_from_rows(rows, "trace_sha") != {TRACE_MANIFEST_SHA256}:
        _fail("gate_a1_prerequisite", "Gate A1 row trace identity differs")

    # The measurement artifact is intentionally non-authorizing.  A2 accepts
    # its exact producer schema, authenticates its nested binding and closure
    # checks, and then requires a distinct pre-frozen materiality decision.
    if (
        cache_alignment.get("schema") != CACHE_ALIGNMENT_SCHEMA
        or cache_alignment.get("status") != "measured_not_yet_authorizing_vjp"
        or cache_alignment.get("scientific_use_authorized") is not False
        or cache_alignment.get("heldout_opened") is not False
    ):
        _fail("cache_alignment_prerequisite", "cache measurement evidence boundary differs")
    binding = cache_alignment.get("binding")
    if not isinstance(binding, Mapping):
        _fail("cache_alignment_prerequisite", "cache measurement binding is missing")
    if cache_alignment.get("binding_sha256") != canonical_json_sha256(binding):
        _fail("cache_alignment_prerequisite", "cache measurement binding hash differs")
    measurement_without_hash = dict(cache_alignment)
    declared_content_hash = measurement_without_hash.pop("artifact_content_sha256", None)
    if declared_content_hash != canonical_json_sha256(measurement_without_hash):
        _fail("cache_alignment_prerequisite", "cache measurement content hash differs")
    forward_contracts = cache_alignment.get("forward_contracts")
    if forward_contracts != {
        "F0": CACHE_MEASUREMENT_F0_CONTRACT,
        "F1": CACHE_MEASUREMENT_F1_CONTRACT,
        "F2": CACHE_MEASUREMENT_F2_CONTRACT,
    }:
        _fail("cache_alignment_prerequisite", "cache F0/F1/F2 contracts differ")
    if (
        cache_alignment.get("derivative_contract")
        != CACHE_MEASUREMENT_DERIVATIVE_CONTRACT
        or cache_alignment.get("literal_float16_cast_derivative_claimed") is not False
        or cache_alignment.get("straight_through_estimator_used") is not False
    ):
        _fail("cache_alignment_prerequisite", "cache derivative boundary differs")
    decomposition_rows = cache_alignment.get("decomposition_rows")
    if (
        not isinstance(decomposition_rows, list)
        or {row.get("boundary") for row in decomposition_rows}
        != set(CACHE_REQUIRED_BOUNDARIES)
        or any(row.get("status") != "pass" for row in decomposition_rows)
    ):
        _fail("cache_alignment_prerequisite", "cache decomposition inventory did not close")
    comparisons = cache_alignment.get("comparison_rows")
    if not isinstance(comparisons, list):
        _fail("cache_alignment_prerequisite", "cache comparison rows are missing")
    observed_pairs = {
        (row.get("boundary"), row.get("comparison")) for row in comparisons
    }
    expected_pairs = {
        (boundary, comparison)
        for boundary in CACHE_REQUIRED_BOUNDARIES
        for comparison in ("F0_minus_F1", "F1_minus_F2")
    }
    if observed_pairs != expected_pairs:
        _fail("cache_alignment_prerequisite", "cache comparison boundary inventory differs")
    margin = cache_alignment.get("margin_effect")
    if (
        not isinstance(margin, Mapping)
        or margin.get("candidate") != CANDIDATE
        or margin.get("competitor") != COMPETITOR
        or margin.get("cast_materiality_requires_prefrozen_decision_rule") is not True
    ):
        _fail("cache_alignment_prerequisite", "cache margin-effect record differs")
    for key, expected in (
        ("resolved_source_commit", RESOLVED_SOURCE_COMMIT),
        ("model_sha256", MODEL_SHA256),
        ("trace_manifest_sha256", TRACE_MANIFEST_SHA256),
        ("graph_sha256", GRAPH_SHA256),
        ("llama_cpp_commit", LLAMA_CPP_COMMIT),
        ("sequence_id", SEQUENCE_ID),
        ("token_position", TOKEN_POSITION),
        ("candidate", CANDIDATE),
        ("competitor", COMPETITOR),
    ):
        if binding.get(key) != expected:
            _fail("cache_alignment_prerequisite", f"cache measurement binding {key} differs")
    for key in (
        "implementation_sha256",
        "source_harness_sha256",
        "source_harness_binding_sha256",
        "gate_a1_freeze_sha256",
        "gate_a1_freeze_content_sha256",
    ):
        _sha256_text(binding.get(key), name=f"cache measurement {key}")
    if not isinstance(binding.get("cache_row_hashes"), Mapping) or not binding["cache_row_hashes"]:
        _fail("cache_alignment_prerequisite", "cache-row hashes are missing")
    runtime_f0_harness_binding = cache_alignment.get(
        "runtime_harness_binding_sha256"
    )
    _sha256_text(
        runtime_f0_harness_binding,
        name="cache runtime F0 harness binding",
    )
    if runtime_f0_harness_binding != binding.get(
        "source_harness_binding_sha256"
    ):
        _fail(
            "cache_alignment_prerequisite",
            "cache runtime F0 harness binding differs from its sealed measurement binding",
        )

    if (
        cache_authorization.get("schema") != CACHE_AUTHORIZATION_SCHEMA
        or cache_authorization.get("status") != "pass"
        or cache_authorization.get("cache_forward_vjp_authorization_pass") is not True
        or cache_authorization.get("decision_rule_frozen_before_genuine_alignment_access") is not True
        or cache_authorization.get("decision_rule_selected_from_genuine_observations") is not False
        or cache_authorization.get("f0_nominal_surrogate_aligned_for_vjp") is not True
        or cache_authorization.get("literal_float16_cast_derivative_claimed") is not False
        or cache_authorization.get("straight_through_estimator_used") is not False
        or cache_authorization.get("heldout_opened") is not False
    ):
        _fail("cache_authorization_prerequisite", "cache materiality authorization did not pass")
    if (
        cache_authorization.get("cache_alignment_artifact_sha256")
        != cache_alignment_artifact_sha256
        or cache_authorization.get("cache_alignment_content_sha256")
        != declared_content_hash
        or cache_authorization.get("measurement_f0_contract")
        != CACHE_MEASUREMENT_F0_CONTRACT
    ):
        _fail("cache_authorization_prerequisite", "cache decision is not bound to this measurement")
    decision_binding = cache_authorization.get("binding")
    if not isinstance(decision_binding, Mapping):
        _fail("cache_authorization_prerequisite", "cache authorization binding is missing")
    if cache_authorization.get("binding_sha256") != canonical_json_sha256(decision_binding):
        _fail("cache_authorization_prerequisite", "cache authorization binding hash differs")
    for key, expected in (
        ("source_commit", RESOLVED_SOURCE_COMMIT),
        ("implementation_commit", implementation_commit),
        ("model_sha256", MODEL_SHA256),
        ("trace_manifest_sha256", TRACE_MANIFEST_SHA256),
        ("graph_sha256", GRAPH_SHA256),
        ("llama_cpp_commit", LLAMA_CPP_COMMIT),
        ("sequence_id", SEQUENCE_ID),
        ("token_position", TOKEN_POSITION),
        ("candidate", CANDIDATE),
        ("competitor", COMPETITOR),
        ("measurement_binding_sha256", cache_alignment.get("binding_sha256")),
        ("source_harness_binding_sha256", binding.get("source_harness_binding_sha256")),
    ):
        if decision_binding.get(key) != expected:
            _fail("cache_authorization_prerequisite", f"cache authorization binding {key} differs")
    source_vjp = _source_module("genuine_suffix_vjp")
    cache_contract = cache_authorization.get("f0_cache_edge_contract")
    if cache_contract != source_vjp.CACHE_EDGE_CONTRACT:
        _fail("cache_authorization_prerequisite", "authorized F0 contract differs from source VJP")
    return str(cache_contract), str(runtime_f0_harness_binding)


def _make_prerequisite_binding(
    *,
    gate_a0: Mapping[str, Any],
    gate_a1: Mapping[str, Any],
    cache_alignment: Mapping[str, Any],
    cache_authorization: Mapping[str, Any],
    gate_a0_sha256: str,
    gate_a1_sha256: str,
    cache_alignment_sha256: str,
    cache_authorization_sha256: str,
    implementation_commit: str,
    scientific: bool,
) -> PrerequisiteBinding:
    implementation_commit = _commit_text(implementation_commit, name="implementation_commit")
    cache_contract, runtime_f0_harness_binding = _validate_prerequisite_payloads(
        gate_a0=gate_a0,
        gate_a1=gate_a1,
        cache_alignment=cache_alignment,
        cache_authorization=cache_authorization,
        cache_alignment_artifact_sha256=cache_alignment_sha256,
        implementation_commit=implementation_commit,
    )
    provisional = PrerequisiteBinding(
        source_commit=RESOLVED_SOURCE_COMMIT,
        implementation_commit=implementation_commit,
        model_sha256=MODEL_SHA256,
        trace_manifest_sha256=TRACE_MANIFEST_SHA256,
        graph_sha256=GRAPH_SHA256,
        llama_cpp_commit=LLAMA_CPP_COMMIT,
        sequence_id=SEQUENCE_ID,
        token_position=TOKEN_POSITION,
        candidate=CANDIDATE,
        competitor=COMPETITOR,
        gate_a0_artifact_sha256=_sha256_text(gate_a0_sha256, name="gate_a0_artifact_sha256"),
        gate_a1_artifact_sha256=_sha256_text(gate_a1_sha256, name="gate_a1_artifact_sha256"),
        cache_alignment_artifact_sha256=_sha256_text(
            cache_alignment_sha256, name="cache_alignment_artifact_sha256"
        ),
        cache_authorization_artifact_sha256=_sha256_text(
            cache_authorization_sha256,
            name="cache_authorization_artifact_sha256",
        ),
        runtime_f0_harness_binding_sha256=runtime_f0_harness_binding,
        cache_edge_contract=cache_contract,
        scientific=scientific,
        binding_sha256="0" * 64,
        _seal=(
            _SCIENTIFIC_PREREQUISITE_SEAL
            if scientific
            else _CONTROLLED_PREREQUISITE_SEAL
        ),
    )
    result = PrerequisiteBinding(
        **{
            **provisional.__dict__,
            "binding_sha256": _canonical_payload_hash(provisional.payload()),
        }
    )
    result.validate(require_scientific=scientific)
    return result


def bind_controlled_prerequisites(
    *,
    gate_a0: Mapping[str, Any],
    gate_a1: Mapping[str, Any],
    cache_alignment: Mapping[str, Any],
    cache_authorization: Mapping[str, Any],
    implementation_commit: str,
) -> PrerequisiteBinding:
    """Bind in-memory fixture payloads; this can never authorize A2."""

    return _make_prerequisite_binding(
        gate_a0=gate_a0,
        gate_a1=gate_a1,
        cache_alignment=cache_alignment,
        cache_authorization=cache_authorization,
        gate_a0_sha256=_canonical_payload_hash(gate_a0),
        gate_a1_sha256=_canonical_payload_hash(gate_a1),
        cache_alignment_sha256=_canonical_payload_hash(cache_alignment),
        cache_authorization_sha256=_canonical_payload_hash(cache_authorization),
        implementation_commit=implementation_commit,
        scientific=False,
    )


def _read_stable_json(path: Path) -> tuple[Mapping[str, Any], str]:
    resolved = ensure_within(path)
    before = sha256_file(resolved)
    payload = read_json(resolved)
    after = sha256_file(resolved)
    if before != after:
        _fail("artifact_race", f"artifact changed while being authenticated: {resolved}")
    if not isinstance(payload, Mapping):
        _fail("artifact_schema", f"artifact is not a JSON object: {resolved}")
    return payload, before


def authenticate_prerequisite_paths(
    *,
    gate_a0_path: Path,
    gate_a1_path: Path,
    cache_alignment_path: Path,
    cache_authorization_path: Path,
) -> PrerequisiteBinding:
    """Open and authenticate the three prerequisite artifacts fail-closed."""

    a0, a0_sha = _read_stable_json(gate_a0_path)
    a1, a1_sha = _read_stable_json(gate_a1_path)
    cache, cache_sha = _read_stable_json(cache_alignment_path)
    cache_authorization, cache_authorization_sha = _read_stable_json(
        cache_authorization_path
    )
    implementation_commit = run_git("rev-parse", "HEAD").stdout.strip()
    return _make_prerequisite_binding(
        gate_a0=a0,
        gate_a1=a1,
        cache_alignment=cache,
        cache_authorization=cache_authorization,
        gate_a0_sha256=a0_sha,
        gate_a1_sha256=a1_sha,
        cache_alignment_sha256=cache_sha,
        cache_authorization_sha256=cache_authorization_sha,
        implementation_commit=implementation_commit,
        scientific=True,
    )


@dataclass(frozen=True)
class CapturedRouteWeightBinding:
    layer: int
    expert_ids: np.ndarray
    captured_weights: np.ndarray
    source_payload_sha256: str
    logical_content_sha256: str
    trace_manifest_sha256: str
    scientific: bool
    _seal: object = field(repr=False, compare=False)

    def validate(self, *, require_scientific: bool) -> None:
        if self._seal not in (_SCIENTIFIC_ROUTE_WEIGHT_SEAL, _CONTROLLED_ROUTE_WEIGHT_SEAL):
            _fail("route_weight_seal", "route-weight binding was caller-constructed")
        if require_scientific and (
            not self.scientific or self._seal is not _SCIENTIFIC_ROUTE_WEIGHT_SEAL
        ):
            _fail("route_weight_seal", "scientific B1 adjoints require authenticated captured weights")
        if self.layer not in (38, 39):
            _fail("route_weight_binding", "route-weight layer must be 38 or 39")
        if self.expert_ids.dtype != np.dtype("int32") or self.expert_ids.ndim != 1:
            _fail("route_weight_binding", "captured routes must be int32 vector")
        if self.captured_weights.dtype != np.dtype("float32") or self.captured_weights.ndim != 1:
            _fail("route_weight_binding", "captured route weights must retain float32 dtype")
        if self.expert_ids.shape != self.captured_weights.shape or self.expert_ids.size != 8:
            _fail("route_weight_binding", "captured route IDs/weights must have eight aligned slots")
        if len(set(int(item) for item in self.expert_ids)) != self.expert_ids.size:
            _fail("route_weight_binding", "captured route IDs are duplicated")
        if not np.all(np.isfinite(self.captured_weights)) or np.any(self.captured_weights < 0):
            _fail("route_weight_binding", "captured route weights are invalid")
        _sha256_text(self.source_payload_sha256, name="source_payload_sha256")
        if self.logical_content_sha256 != _array_sha256(self.captured_weights):
            _fail("route_weight_binding", "captured logical weight hash changed")
        if self.trace_manifest_sha256 != TRACE_MANIFEST_SHA256:
            _fail("route_weight_binding", "route weights belong to another trace")


def bind_captured_route_weights(
    *,
    layer: int,
    expert_ids: Any,
    captured_weights: Any,
    source_payload_sha256: str,
    scientific: bool,
) -> CapturedRouteWeightBinding:
    """Bind controlled exact float32 weights and int32 routes.

    A caller cannot request a scientific seal.  Scientific route weights must
    be created by :func:`authenticate_captured_route_weights`, which reopens an
    already authenticated raw-capture object and obtains the raw payload hash
    from its immutable tensor descriptor.
    """

    if scientific:
        _fail(
            "route_weight_seal",
            "scientific route weights require authenticate_captured_route_weights",
        )
    ids = _readonly_array(expert_ids, dtype=np.dtype("int32"))
    weights = _readonly_array(captured_weights, dtype=np.dtype("float32"))
    result = CapturedRouteWeightBinding(
        layer=int(layer),
        expert_ids=ids,
        captured_weights=weights,
        source_payload_sha256=_sha256_text(source_payload_sha256, name="source_payload_sha256"),
        logical_content_sha256=_array_sha256(weights),
        trace_manifest_sha256=TRACE_MANIFEST_SHA256,
        scientific=False,
        _seal=_CONTROLLED_ROUTE_WEIGHT_SEAL,
    )
    result.validate(require_scientific=False)
    return result


def authenticate_captured_route_weights(
    *, capture: Any, layer: int
) -> CapturedRouteWeightBinding:
    """Create a scientific route-weight binding from an authenticated capture."""

    assembler = _source_module("raw_capture_assembler")
    replay = _source_module("genuine_two_layer_replay")
    if not isinstance(capture, assembler.AssembledRawCapture):
        _fail("route_weight_seal", "capture is not an authenticated source capture object")
    if (
        capture.manifest_sha256 != TRACE_MANIFEST_SHA256
        or capture.replay_readiness != "ready"
        or capture.missing_replay_inputs
    ):
        _fail("route_weight_seal", "capture identity/readiness differs")
    if layer not in (38, 39):
        _fail("route_weight_binding", "route-weight layer must be 38 or 39")
    replay.authenticate_ordinal_roles(capture, TOKEN_POSITION)
    route_role = replay.ORDINAL_ROLES[f"l{layer}_route"]
    weight_role = replay.ORDINAL_ROLES[f"l{layer}_route_weights"]
    route_item = capture.require_ordinal(TOKEN_POSITION, route_role.ordinal)
    weight_item = capture.require_ordinal(TOKEN_POSITION, weight_role.ordinal)
    ids = replay.ggml_vector(
        route_item.load(), role=f"l{layer}_route"
    )
    weights = replay.ggml_vector(
        weight_item.load(), role=f"l{layer}_route_weights"
    )
    result = CapturedRouteWeightBinding(
        layer=layer,
        expert_ids=_readonly_array(ids, dtype=np.dtype("int32")),
        captured_weights=_readonly_array(weights, dtype=np.dtype("float32")),
        source_payload_sha256=_sha256_text(
            weight_item.metadata.payload_sha256,
            name="authenticated route-weight payload SHA-256",
        ),
        logical_content_sha256=_array_sha256(weights),
        trace_manifest_sha256=capture.manifest_sha256,
        scientific=True,
        _seal=_SCIENTIFIC_ROUTE_WEIGHT_SEAL,
    )
    result.validate(require_scientific=True)
    return result


def recompute_b1_q_selected(
    q_aggregate: Any,
    route_weights: CapturedRouteWeightBinding,
    *,
    require_scientific: bool,
) -> np.ndarray:
    """Compute ``q_selected = captured_weight * q_aggregate`` exactly once."""

    route_weights.validate(require_scientific=require_scientific)
    q = np.asarray(q_aggregate)
    if q.dtype != np.dtype("float64") or q.ndim != 1 or not np.all(np.isfinite(q)):
        _fail("q_selected", "q_aggregate must be a finite float64 vector")
    weights64 = route_weights.captured_weights.astype(np.float64, copy=False)
    result = np.multiply(weights64[:, None], q[None, :], dtype=np.float64)
    # An independent scalar-row recomputation makes accidental broadcasting or
    # a second route-weight application detectable byte-for-byte.
    scalar_rows = np.stack(
        [np.float64(weight) * q for weight in route_weights.captured_weights]
    ).astype(np.float64, copy=False)
    if not _exact_array_equal(result, scalar_rows):
        _fail("q_selected", "vectorized and scalar captured-weight products differ")
    result = np.array(result, dtype=np.float64, copy=True, order="C")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class BoundaryProblem:
    boundary_id: str
    layer: str
    point: np.ndarray
    analytic_adjoint: np.ndarray
    scalar_function: Callable[[np.ndarray], float]
    torch_scalar_function: Callable[[Any, Any], Any] | None = None
    reference_adjoint: np.ndarray | None = None
    reference_kind: str | None = None


@dataclass(frozen=True)
class FiniteDifferenceRecord:
    boundary_id: str
    layer: str
    check_kind: str
    sample_index: int
    coordinate: int | None
    step: float
    analytic_derivative: float
    numeric_derivative: float | None
    absolute_error: float | None
    true_relative_error: float | None
    true_relative_defined: bool
    selected_step: bool
    step_sensitivity: float | None
    nonfinite: bool
    failure_detail: str
    best_step_rule: str = BEST_STEP_RULE

    def to_mapping(self, *, run_id: str, a2_status: str) -> dict[str, Any]:
        row = scientific_row_defaults()
        row.update(
            {
                "run_id": run_id,
                "split_or_diagnostic_status": "genuine_vjp_authorization",
                "candidate": CANDIDATE,
                "competitor": COMPETITOR,
                "evidence_grade": "authorization_gate_not_scientific_result",
                "layer": self.layer,
                "gate_a_status": "A0_A1_pass_required",
                "vjp_authorization_status": a2_status,
                "schema": FD_RECORD_SCHEMA,
                **self.__dict__,
            }
        )
        return row


@dataclass(frozen=True)
class BoundarySummary:
    boundary_id: str
    layer: str
    random_direction_count: int
    sampled_coordinate_count: int
    finite_difference_record_count: int
    selected_random_max_absolute_error: float | None
    selected_random_max_relative_error: float | None
    selected_coordinate_max_absolute_error: float | None
    selected_coordinate_max_relative_error: float | None
    maximum_step_sensitivity: float | None
    selected_worst_step: float | None
    nonfinite_count: int
    missing_adjoint: bool
    pass_status: str
    failure_detail: str

    @property
    def passed(self) -> bool:
        return self.pass_status == "pass"

    def to_mapping(self, *, run_id: str, a2_status: str) -> dict[str, Any]:
        row = scientific_row_defaults()
        row.update(
            {
                "run_id": run_id,
                "split_or_diagnostic_status": "genuine_vjp_authorization_summary",
                "candidate": CANDIDATE,
                "competitor": COMPETITOR,
                "evidence_grade": "authorization_gate_not_scientific_result",
                "layer": self.layer,
                "gate_a_status": "A0_A1_pass_required",
                "vjp_authorization_status": a2_status,
                "schema": BOUNDARY_SUMMARY_SCHEMA,
                **self.__dict__,
            }
        )
        return row


@dataclass(frozen=True)
class TorchAuditRecord:
    boundary_id: str
    layer: str
    status: str
    maximum_absolute_error: float | None
    relative_l2_error: float | None
    nonfinite_count: int
    detail: str

    @property
    def passed_or_unavailable(self) -> bool:
        return self.status in ("pass", "unavailable_torch_not_installed")

    def to_mapping(self, *, run_id: str, a2_status: str) -> dict[str, Any]:
        row = scientific_row_defaults()
        row.update(
            {
                "run_id": run_id,
                "split_or_diagnostic_status": "genuine_vjp_pytorch_audit",
                "candidate": CANDIDATE,
                "competitor": COMPETITOR,
                "evidence_grade": "authorization_gate_not_scientific_result",
                "layer": self.layer,
                "vjp_authorization_status": a2_status,
                "schema": TORCH_AUDIT_SCHEMA,
                **self.__dict__,
            }
        )
        return row


@dataclass(frozen=True)
class DirectIdentityRecord:
    identity_id: str
    status: str
    expected_sha256: str
    observed_sha256: str
    maximum_absolute_error: float | None
    detail: str

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def to_mapping(self, *, run_id: str, a2_status: str) -> dict[str, Any]:
        row = scientific_row_defaults()
        row.update(
            {
                "run_id": run_id,
                "split_or_diagnostic_status": "genuine_vjp_direct_identity",
                "candidate": CANDIDATE,
                "competitor": COMPETITOR,
                "evidence_grade": "authorization_gate_not_scientific_result",
                "vjp_authorization_status": a2_status,
                "schema": IDENTITY_SCHEMA,
                **self.__dict__,
            }
        )
        return row


def _validate_boundary_problem(problem: BoundaryProblem) -> tuple[np.ndarray, np.ndarray]:
    if problem.boundary_id not in REQUIRED_BOUNDARIES:
        _fail("boundary_inventory", f"unfrozen boundary {problem.boundary_id}")
    point = np.asarray(problem.point)
    adjoint = np.asarray(problem.analytic_adjoint)
    if point.dtype != np.dtype("float64") or adjoint.dtype != np.dtype("float64"):
        _fail("missing_adjoint", f"{problem.boundary_id} point/adjoint must be float64")
    if point.size < SAMPLED_COORDINATE_COUNT or point.shape != adjoint.shape:
        _fail("missing_adjoint", f"{problem.boundary_id} adjoint geometry differs")
    if not np.all(np.isfinite(point)) or not np.all(np.isfinite(adjoint)):
        _fail("nonfinite", f"{problem.boundary_id} point/adjoint contains nonfinite values")
    if not callable(problem.scalar_function):
        _fail("boundary_forward", f"{problem.boundary_id} scalar forward is missing")
    return point, adjoint


def _seed_for_boundary(boundary_id: str) -> int:
    digest = hashlib.sha256(f"{DETERMINISTIC_SEED}:{boundary_id}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _sample_coordinates(
    *,
    problem: BoundaryProblem,
    point: np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Choose deterministic coordinates, stratifying all 16 selected slots."""

    if (
        problem.boundary_id == "selected_expert_down_output_slots"
        and point.ndim == 3
        and point.shape[0:2] == (2, 8)
        and count >= 16
    ):
        width = point.shape[2]
        slot_coordinates = np.asarray(
            [
                (layer * 8 + expert) * width
                + int(rng.integers(0, width))
                for layer in range(2)
                for expert in range(8)
            ],
            dtype=np.int64,
        )
        remaining_count = count - slot_coordinates.size
        if remaining_count == 0:
            return slot_coordinates
        available = np.setdiff1d(
            np.arange(point.size, dtype=np.int64),
            slot_coordinates,
            assume_unique=False,
        )
        additional = rng.choice(available, size=remaining_count, replace=False)
        return np.concatenate((slot_coordinates, additional.astype(np.int64)))
    return rng.choice(point.size, size=count, replace=False).astype(np.int64)


def _best_step_index(
    *, analytic: float, numeric: Sequence[float | None], steps: Sequence[float]
) -> int | None:
    finite_indices = [
        index
        for index, value in enumerate(numeric)
        if value is not None and math.isfinite(value)
    ]
    if not finite_indices:
        return None
    absolute = {index: abs(float(numeric[index]) - analytic) for index in finite_indices}
    scale = max(
        1.0,
        abs(analytic),
        *(abs(float(numeric[index])) for index in finite_indices),
    )
    plateau_abs = 64.0 * np.finfo(np.float64).eps * scale
    if analytic != 0.0:
        relative = {index: absolute[index] / abs(analytic) for index in finite_indices}
        minimum_relative = min(relative.values())
        relative_plateau = plateau_abs / abs(analytic)
        candidates = [
            index
            for index in finite_indices
            if relative[index] <= minimum_relative + relative_plateau
        ]
    else:
        minimum_absolute = min(absolute.values())
        candidates = [
            index
            for index in finite_indices
            if absolute[index] <= minimum_absolute + plateau_abs
        ]
    minimum_absolute = min(absolute[index] for index in candidates)
    candidates = [
        index for index in candidates if absolute[index] <= minimum_absolute + plateau_abs
    ]
    return max(candidates, key=lambda index: float(steps[index]))


def _direction_records(
    *,
    problem: BoundaryProblem,
    point: np.ndarray,
    adjoint: np.ndarray,
    direction: np.ndarray,
    check_kind: str,
    sample_index: int,
    coordinate: int | None,
) -> tuple[FiniteDifferenceRecord, ...]:
    flat_direction = direction.reshape(-1)
    analytic = float(adjoint.reshape(-1) @ flat_direction)
    if not math.isfinite(analytic):
        _fail("nonfinite", f"{problem.boundary_id} analytic directional derivative is nonfinite")
    numeric: list[float | None] = []
    failures: list[str] = []
    for step in FINITE_DIFFERENCE_STEPS:
        try:
            plus = float(problem.scalar_function(point + step * direction))
            minus = float(problem.scalar_function(point - step * direction))
            value = (plus - minus) / (2.0 * step)
            if not (math.isfinite(plus) and math.isfinite(minus) and math.isfinite(value)):
                raise FloatingPointError("nonfinite forward or derivative")
        except Exception as exc:  # fail-closed but preserve a report row
            numeric.append(None)
            failures.append(f"{type(exc).__name__}: {exc}")
        else:
            numeric.append(float(value))
            failures.append("")
    best_index = _best_step_index(
        analytic=analytic, numeric=numeric, steps=FINITE_DIFFERENCE_STEPS
    )
    finite_values = [value for value in numeric if value is not None]
    sensitivity = (
        float(max(finite_values) - min(finite_values)) if finite_values else None
    )
    records: list[FiniteDifferenceRecord] = []
    for index, (step, value, failure) in enumerate(
        zip(FINITE_DIFFERENCE_STEPS, numeric, failures)
    ):
        absolute = None if value is None else abs(value - analytic)
        relative_defined = analytic != 0.0 and absolute is not None
        records.append(
            FiniteDifferenceRecord(
                boundary_id=problem.boundary_id,
                layer=problem.layer,
                check_kind=check_kind,
                sample_index=sample_index,
                coordinate=coordinate,
                step=step,
                analytic_derivative=analytic,
                numeric_derivative=value,
                absolute_error=absolute,
                true_relative_error=(
                    absolute / abs(analytic) if relative_defined and absolute is not None else None
                ),
                true_relative_defined=relative_defined,
                selected_step=index == best_index,
                step_sensitivity=sensitivity,
                nonfinite=value is None,
                failure_detail=failure,
            )
        )
    return tuple(records)


def _selected_pass(record: FiniteDifferenceRecord, relative_threshold: float) -> bool:
    if record.nonfinite or record.absolute_error is None:
        return False
    if record.true_relative_defined:
        return (
            record.true_relative_error is not None
            and record.true_relative_error <= relative_threshold
        )
    return record.absolute_error <= ZERO_DERIVATIVE_MAX_ABSOLUTE_ERROR


def audit_boundary(
    problem: BoundaryProblem,
    *,
    random_direction_count: int = RANDOM_DIRECTION_COUNT,
    sampled_coordinate_count: int = SAMPLED_COORDINATE_COUNT,
) -> tuple[BoundarySummary, tuple[FiniteDifferenceRecord, ...]]:
    if random_direction_count < RANDOM_DIRECTION_COUNT:
        _fail("audit_count", "at least 16 random directions are required per boundary")
    if sampled_coordinate_count < SAMPLED_COORDINATE_COUNT:
        _fail("audit_count", "at least 16 sampled coordinates are required per boundary")
    try:
        point, adjoint = _validate_boundary_problem(problem)
    except VJPAuthorizationError as exc:
        return (
            BoundarySummary(
                boundary_id=problem.boundary_id,
                layer=problem.layer,
                random_direction_count=0,
                sampled_coordinate_count=0,
                finite_difference_record_count=0,
                selected_random_max_absolute_error=None,
                selected_random_max_relative_error=None,
                selected_coordinate_max_absolute_error=None,
                selected_coordinate_max_relative_error=None,
                maximum_step_sensitivity=None,
                selected_worst_step=None,
                nonfinite_count=1 if exc.code == "nonfinite" else 0,
                missing_adjoint=exc.code == "missing_adjoint",
                pass_status="fail",
                failure_detail=str(exc),
            ),
            (),
        )
    if sampled_coordinate_count > point.size:
        _fail("audit_count", f"{problem.boundary_id} has fewer coordinates than requested")
    rng = np.random.default_rng(_seed_for_boundary(problem.boundary_id))
    records: list[FiniteDifferenceRecord] = []
    for sample_index in range(random_direction_count):
        direction = rng.normal(size=point.shape).astype(np.float64)
        norm = float(np.linalg.norm(direction.reshape(-1)))
        if not math.isfinite(norm) or norm == 0.0:
            _fail("direction", f"{problem.boundary_id} generated an invalid direction")
        direction /= norm
        records.extend(
            _direction_records(
                problem=problem,
                point=point,
                adjoint=adjoint,
                direction=direction,
                check_kind="random_direction",
                sample_index=sample_index,
                coordinate=None,
            )
        )
    coordinates = _sample_coordinates(
        problem=problem,
        point=point,
        count=sampled_coordinate_count,
        rng=rng,
    )
    for sample_index, coordinate_value in enumerate(coordinates):
        coordinate = int(coordinate_value)
        direction = np.zeros(point.size, dtype=np.float64)
        direction[coordinate] = 1.0
        records.extend(
            _direction_records(
                problem=problem,
                point=point,
                adjoint=adjoint,
                direction=direction.reshape(point.shape),
                check_kind="sampled_coordinate",
                sample_index=sample_index,
                coordinate=coordinate,
            )
        )
    selected_random = [
        record
        for record in records
        if record.check_kind == "random_direction" and record.selected_step
    ]
    selected_coordinate = [
        record
        for record in records
        if record.check_kind == "sampled_coordinate" and record.selected_step
    ]
    nonfinite_count = sum(record.nonfinite for record in records)
    random_ok = (
        len(selected_random) == random_direction_count
        and all(
            _selected_pass(record, RANDOM_DIRECTION_MAX_RELATIVE_ERROR)
            for record in selected_random
        )
    )
    coordinate_ok = (
        len(selected_coordinate) == sampled_coordinate_count
        and all(
            _selected_pass(record, SAMPLED_COORDINATE_MAX_RELATIVE_ERROR)
            for record in selected_coordinate
        )
    )

    def _max_or_none(values: Sequence[float | None]) -> float | None:
        finite = [float(value) for value in values if value is not None]
        return max(finite) if finite else None

    all_selected = selected_random + selected_coordinate
    worst = max(
        (record for record in all_selected if record.absolute_error is not None),
        key=lambda record: float(record.absolute_error),
        default=None,
    )
    passed = random_ok and coordinate_ok and nonfinite_count == 0
    detail_parts: list[str] = []
    if not random_ok:
        detail_parts.append("random-direction threshold failed")
    if not coordinate_ok:
        detail_parts.append("sampled-coordinate threshold failed")
    if nonfinite_count:
        detail_parts.append(f"{nonfinite_count} nonfinite finite-difference records")
    summary = BoundarySummary(
        boundary_id=problem.boundary_id,
        layer=problem.layer,
        random_direction_count=random_direction_count,
        sampled_coordinate_count=sampled_coordinate_count,
        finite_difference_record_count=len(records),
        selected_random_max_absolute_error=_max_or_none(
            [record.absolute_error for record in selected_random]
        ),
        selected_random_max_relative_error=_max_or_none(
            [record.true_relative_error for record in selected_random]
        ),
        selected_coordinate_max_absolute_error=_max_or_none(
            [record.absolute_error for record in selected_coordinate]
        ),
        selected_coordinate_max_relative_error=_max_or_none(
            [record.true_relative_error for record in selected_coordinate]
        ),
        maximum_step_sensitivity=_max_or_none(
            [record.step_sensitivity for record in records]
        ),
        selected_worst_step=(worst.step if worst is not None else None),
        nonfinite_count=nonfinite_count,
        missing_adjoint=False,
        pass_status="pass" if passed else "fail",
        failure_detail="; ".join(detail_parts),
    )
    return summary, tuple(records)


def _torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def audit_torch_reference(problem: BoundaryProblem) -> TorchAuditRecord:
    try:
        point, adjoint = _validate_boundary_problem(problem)
    except VJPAuthorizationError as exc:
        return TorchAuditRecord(
            boundary_id=problem.boundary_id,
            layer=problem.layer,
            status="fail",
            maximum_absolute_error=None,
            relative_l2_error=None,
            nonfinite_count=1,
            detail=str(exc),
        )
    reference: np.ndarray | None = None
    detail = ""
    if problem.reference_adjoint is not None:
        if problem.reference_kind != "pytorch_float64_autograd":
            return TorchAuditRecord(
                boundary_id=problem.boundary_id,
                layer=problem.layer,
                status="fail",
                maximum_absolute_error=None,
                relative_l2_error=None,
                nonfinite_count=0,
                detail="reference adjoint is not labelled independent PyTorch float64 autograd",
            )
        reference = np.asarray(problem.reference_adjoint)
        detail = "supplied independent PyTorch float64 autograd adjoint"
    elif not _torch_available():
        return TorchAuditRecord(
            boundary_id=problem.boundary_id,
            layer=problem.layer,
            status="unavailable_torch_not_installed",
            maximum_absolute_error=None,
            relative_l2_error=None,
            nonfinite_count=0,
            detail="PyTorch is not installed; result is unavailable, never reported as zero",
        )
    elif problem.torch_scalar_function is None:
        return TorchAuditRecord(
            boundary_id=problem.boundary_id,
            layer=problem.layer,
            status="fail",
            maximum_absolute_error=None,
            relative_l2_error=None,
            nonfinite_count=0,
            detail="PyTorch is available but this boundary lacks an independent torch forward",
        )
    else:  # pragma: no cover - exercised on the RunPod/PyTorch environment
        import torch

        torch.set_default_dtype(torch.float64)
        x = torch.tensor(np.array(point, copy=True), dtype=torch.float64, requires_grad=True)
        scalar = problem.torch_scalar_function(torch, x)
        if scalar.ndim != 0:
            return TorchAuditRecord(
                boundary_id=problem.boundary_id,
                layer=problem.layer,
                status="fail",
                maximum_absolute_error=None,
                relative_l2_error=None,
                nonfinite_count=0,
                detail="independent torch forward did not return a scalar",
            )
        scalar.backward()
        reference = x.grad.detach().cpu().numpy()
        detail = "independent PyTorch float64 autograd executed"
    if (
        reference is None
        or reference.dtype != np.dtype("float64")
        or reference.shape != adjoint.shape
    ):
        return TorchAuditRecord(
            boundary_id=problem.boundary_id,
            layer=problem.layer,
            status="fail",
            maximum_absolute_error=None,
            relative_l2_error=None,
            nonfinite_count=0,
            detail="PyTorch adjoint dtype/shape differs",
        )
    nonfinite_count = int(np.size(reference) - np.count_nonzero(np.isfinite(reference)))
    if nonfinite_count:
        return TorchAuditRecord(
            boundary_id=problem.boundary_id,
            layer=problem.layer,
            status="fail",
            maximum_absolute_error=None,
            relative_l2_error=None,
            nonfinite_count=nonfinite_count,
            detail="PyTorch adjoint contains nonfinite values",
        )
    error = np.abs(reference - adjoint)
    maximum = float(np.max(error))
    denominator = float(np.linalg.norm(reference.reshape(-1)))
    relative_l2 = float(np.linalg.norm(error.reshape(-1)) / denominator) if denominator else None
    return TorchAuditRecord(
        boundary_id=problem.boundary_id,
        layer=problem.layer,
        status=(
            "pass" if maximum <= MANUAL_VS_PYTORCH_MAX_ABSOLUTE_ERROR else "fail"
        ),
        maximum_absolute_error=maximum,
        relative_l2_error=relative_l2,
        nonfinite_count=0,
        detail=detail,
    )


def direct_identity_record(
    identity_id: str, expected: Any, observed: Any, *, detail: str
) -> DirectIdentityRecord:
    expected_array = np.asarray(expected)
    observed_array = np.asarray(observed)
    shape_ok = expected_array.shape == observed_array.shape
    dtype_ok = expected_array.dtype == observed_array.dtype
    exact = shape_ok and dtype_ok and _exact_array_equal(expected_array, observed_array)
    maximum = (
        float(np.max(np.abs(expected_array.astype(np.float64) - observed_array.astype(np.float64))))
        if shape_ok and expected_array.size
        else None
    )
    return DirectIdentityRecord(
        identity_id=identity_id,
        status="pass" if exact else "fail",
        expected_sha256=_array_sha256(expected_array),
        observed_sha256=_array_sha256(observed_array),
        maximum_absolute_error=maximum,
        detail=detail,
    )


@dataclass(frozen=True)
class VJPAuthorizationResult:
    prerequisite_binding_sha256: str
    threshold_config_sha256: str
    source_harness_binding_sha256: str | None
    scientific_prerequisites: bool
    boundary_summaries: tuple[BoundarySummary, ...]
    finite_difference_records: tuple[FiniteDifferenceRecord, ...]
    torch_records: tuple[TorchAuditRecord, ...]
    direct_identity_records: tuple[DirectIdentityRecord, ...]
    inventory_missing: tuple[str, ...]
    inventory_unexpected: tuple[str, ...]
    nonfinite_count: int
    status: str
    gate_a2_pass: bool
    q_selected_bindings: Mapping[str, Any]

    def to_mapping(self) -> dict[str, Any]:
        return {
            "schema": AUTHORIZATION_SCHEMA,
            "generated_utc": utc_now(),
            "source_commit": RESOLVED_SOURCE_COMMIT,
            "model_sha256": MODEL_SHA256,
            "trace_manifest_sha256": TRACE_MANIFEST_SHA256,
            "graph_sha256": GRAPH_SHA256,
            "llama_cpp_commit": LLAMA_CPP_COMMIT,
            "sequence_id": SEQUENCE_ID,
            "token_position": TOKEN_POSITION,
            "candidate": CANDIDATE,
            "competitor": COMPETITOR,
            "prerequisite_binding_sha256": self.prerequisite_binding_sha256,
            "threshold_config_sha256": self.threshold_config_sha256,
            "source_harness_binding_sha256": self.source_harness_binding_sha256,
            "scientific_prerequisites": self.scientific_prerequisites,
            "status": self.status,
            "gate_a2_pass": self.gate_a2_pass,
            "thresholds_enabled": True,
            "threshold_contract": dict(THRESHOLD_CONTRACT),
            "required_boundaries": list(REQUIRED_BOUNDARIES),
            "inventory_missing": list(self.inventory_missing),
            "inventory_unexpected": list(self.inventory_unexpected),
            "boundary_count": len(self.boundary_summaries),
            "random_direction_count_per_boundary": RANDOM_DIRECTION_COUNT,
            "sampled_coordinate_count_per_boundary": SAMPLED_COORDINATE_COUNT,
            "finite_difference_steps": list(FINITE_DIFFERENCE_STEPS),
            "finite_difference_record_count": len(self.finite_difference_records),
            "torch_boundary_count": len(self.torch_records),
            "direct_identity_count": len(self.direct_identity_records),
            "nonfinite_count": self.nonfinite_count,
            "worst_operation": self._worst_operation(),
            "q_selected_bindings": dict(self.q_selected_bindings),
            "literal_fp16_cast_derivative_claimed": False,
            "straight_through_estimator_used": False,
            "held_out_status": "closed",
            "scientific_use_authorized": self.gate_a2_pass,
            "evidence_grade": "authorization_gate_not_geometry_result",
        }

    def _worst_operation(self) -> str | None:
        candidates = [
            item
            for item in self.boundary_summaries
            if item.selected_random_max_absolute_error is not None
            or item.selected_coordinate_max_absolute_error is not None
        ]
        if not candidates:
            return None
        return max(
            candidates,
            key=lambda item: max(
                item.selected_random_max_absolute_error or 0.0,
                item.selected_coordinate_max_absolute_error or 0.0,
            ),
        ).boundary_id


def authorize_boundary_problems(
    *,
    prerequisites: PrerequisiteBinding,
    problems: Sequence[BoundaryProblem],
    direct_identities: Sequence[DirectIdentityRecord],
    source_harness_binding_sha256: str | None,
    q_selected_bindings: Mapping[str, Any] | None = None,
    require_scientific: bool,
) -> VJPAuthorizationResult:
    prerequisites.validate(require_scientific=require_scientific)
    threshold_config_sha256 = validate_threshold_contract()
    ids = tuple(problem.boundary_id for problem in problems)
    missing = tuple(item for item in REQUIRED_BOUNDARIES if item not in ids)
    unexpected = tuple(item for item in ids if item not in REQUIRED_BOUNDARIES)
    duplicated = len(ids) != len(set(ids))
    summaries: list[BoundarySummary] = []
    records: list[FiniteDifferenceRecord] = []
    torch_records: list[TorchAuditRecord] = []
    if not missing and not unexpected and not duplicated:
        by_id = {problem.boundary_id: problem for problem in problems}
        for boundary_id in REQUIRED_BOUNDARIES:
            problem = by_id[boundary_id]
            summary, boundary_records = audit_boundary(problem)
            summaries.append(summary)
            records.extend(boundary_records)
            torch_records.append(audit_torch_reference(problem))
    nonfinite_count = sum(item.nonfinite_count for item in summaries) + sum(
        item.nonfinite_count for item in torch_records
    )
    validation_pass = (
        not missing
        and not unexpected
        and not duplicated
        and len(summaries) == len(REQUIRED_BOUNDARIES)
        and all(item.passed for item in summaries)
        and len(torch_records) == len(REQUIRED_BOUNDARIES)
        and all(item.passed_or_unavailable for item in torch_records)
        and bool(direct_identities)
        and all(item.passed for item in direct_identities)
        and nonfinite_count == 0
    )
    gate_a2_pass = validation_pass and require_scientific and prerequisites.scientific
    if gate_a2_pass:
        status = "pass"
    elif validation_pass:
        status = "controlled_pass_not_authorized"
    else:
        status = "fail"
    return VJPAuthorizationResult(
        prerequisite_binding_sha256=prerequisites.binding_sha256,
        threshold_config_sha256=threshold_config_sha256,
        source_harness_binding_sha256=source_harness_binding_sha256,
        scientific_prerequisites=prerequisites.scientific,
        boundary_summaries=tuple(summaries),
        finite_difference_records=tuple(records),
        torch_records=tuple(torch_records),
        direct_identity_records=tuple(direct_identities),
        inventory_missing=missing,
        inventory_unexpected=(unexpected + (("duplicate_boundary",) if duplicated else ())),
        nonfinite_count=nonfinite_count,
        status=status,
        gate_a2_pass=gate_a2_pass,
        q_selected_bindings=dict(q_selected_bindings or {}),
    )


# ---------------------------------------------------------------------------
# Independent torch implementation of the source F0 forward
# ---------------------------------------------------------------------------


def _torch_constant(torch: Any, value: Any, *, device: Any) -> Any:
    return torch.as_tensor(np.asarray(value), dtype=torch.float64, device=device)


def _torch_rmsnorm(torch: Any, x: Any, weight: Any, epsilon: float, dim: int = -1) -> Any:
    return x * torch.rsqrt(torch.mean(x * x, dim=dim, keepdim=True) + epsilon) * weight


def _torch_rope(torch: Any, x: Any, static: Any) -> Any:
    device = x.device
    pairs = np.asarray(static.rope_pair_indices, dtype=np.int64)
    cosine = _torch_constant(torch, static.rope_cosine, device=device)
    sine = _torch_constant(torch, static.rope_sine, device=device)
    if cosine.ndim == 1:
        cosine = cosine.unsqueeze(0).expand(x.shape[0], -1)
        sine = sine.unsqueeze(0).expand(x.shape[0], -1)
    left_ids = torch.as_tensor(pairs[:, 0], dtype=torch.long, device=device)
    right_ids = torch.as_tensor(pairs[:, 1], dtype=torch.long, device=device)
    left = x.index_select(1, left_ids)
    right = x.index_select(1, right_ids)
    result = x.clone()
    result[:, left_ids] = left * cosine - right * sine
    result[:, right_ids] = left * sine + right * cosine
    return result


def _torch_moe(torch: Any, x: Any, tape: Any) -> Any:
    device = x.device
    router = _torch_constant(torch, tape.router_weight, device=device)
    logits = router @ x
    selected = torch.as_tensor(
        np.asarray(tape.selected_experts, dtype=np.int64),
        dtype=torch.long,
        device=device,
    )
    route_weights = torch.softmax(logits.index_select(0, selected), dim=0)
    aggregate = torch.zeros_like(x)
    for slot, expert in enumerate(tape.experts):
        gate = _torch_constant(torch, expert.gate_weight, device=device) @ x
        up = _torch_constant(torch, expert.up_weight, device=device) @ x
        swiglu = torch.nn.functional.silu(gate) * up
        down = _torch_constant(torch, expert.down_weight, device=device) @ swiglu
        aggregate = aggregate + route_weights[slot] * down
    shared_logit = _torch_constant(torch, tape.shared_router, device=device) @ x
    shared_gate = _torch_constant(torch, tape.shared_gate_weight, device=device) @ x
    shared_up = _torch_constant(torch, tape.shared_up_weight, device=device) @ x
    shared_swiglu = torch.nn.functional.silu(shared_gate) * shared_up
    shared_down = _torch_constant(torch, tape.shared_down_weight, device=device) @ shared_swiglu
    return aggregate + torch.sigmoid(shared_logit) * shared_down


def _torch_attention(torch: Any, x: Any, tape: Any, epsilon: float) -> Any:
    device = x.device
    static = tape.static
    weights = tape.weights
    qh, kh, width = static.query_heads, static.kv_heads, static.head_width
    joint = _torch_constant(torch, weights.joint_q_gate, device=device) @ x
    split = joint.reshape(qh, 2, width)
    query_raw = split[:, 0, :]
    query_gate = split[:, 1, :]
    query_pre = _torch_rmsnorm(
        torch,
        query_raw,
        _torch_constant(torch, weights.query_norm, device=device),
        epsilon,
    )
    key_flat = _torch_constant(torch, weights.key, device=device) @ x
    key_raw = key_flat.reshape(kh, width)
    key_pre = _torch_rmsnorm(
        torch,
        key_raw,
        _torch_constant(torch, weights.key_norm, device=device),
        epsilon,
    )
    value_current = (
        _torch_constant(torch, weights.value, device=device) @ x
    ).reshape(kh, width)
    query_post = _torch_rope(torch, query_pre, static)
    key_post = _torch_rope(torch, key_pre, static)
    active = np.asarray(static.active_cache_indices, dtype=np.int64)
    active_write = tuple(static.active_cache_indices).index(static.write_index)
    key_constant = _torch_constant(
        torch,
        np.asarray(static.captured_key_cache_after)[:, active, :],
        device=device,
    )
    value_constant = _torch_constant(
        torch,
        np.asarray(static.captured_value_cache_after)[:, active, :],
        device=device,
    )
    key_cache = torch.cat(
        (
            key_constant[:, :active_write, :],
            key_post[:, None, :],
            key_constant[:, active_write + 1 :, :],
        ),
        dim=1,
    )
    value_cache = torch.cat(
        (
            value_constant[:, :active_write, :],
            value_current[:, None, :],
            value_constant[:, active_write + 1 :, :],
        ),
        dim=1,
    )
    raw_mask = np.asarray(static.additive_mask, dtype=np.float64)
    selected_mask = raw_mask[active] if raw_mask.ndim == 1 else raw_mask[:, active]
    mask = _torch_constant(torch, selected_mask, device=device)
    if mask.ndim == 1:
        mask = mask.unsqueeze(0).expand(qh, -1)
    pregate_rows = []
    group_size = qh // kh
    for query_head in range(qh):
        kv_head = query_head // group_size
        logits = key_cache[kv_head] @ query_post[query_head] * float(static.scale)
        probabilities = torch.softmax(logits + mask[query_head], dim=0)
        pregate_rows.append(probabilities @ value_cache[kv_head])
    pregate = torch.stack(pregate_rows)
    gated = pregate * torch.sigmoid(query_gate)
    return _torch_constant(torch, weights.output, device=device) @ gated.reshape(-1)


def _torch_suffix_margin(torch: Any, l38_output: Any, harness: Any, result: Any) -> Any:
    suffix = harness.suffix_tape
    static = suffix.static
    device = l38_output.device
    epsilon = float(static.rms_epsilon)
    attention_input = _torch_rmsnorm(
        torch,
        l38_output,
        _torch_constant(torch, static.l39_attention_norm_weight, device=device),
        epsilon,
    )
    attention_output = _torch_attention(torch, attention_input, suffix.attention, epsilon)
    residual = l38_output + attention_output
    moe_input = _torch_rmsnorm(
        torch,
        residual,
        _torch_constant(torch, static.l39_post_attention_norm_weight, device=device),
        epsilon,
    )
    moe_output = _torch_moe(torch, moe_input, suffix.l39_moe)
    final_hidden = residual + moe_output
    final_normalized = _torch_rmsnorm(
        torch,
        final_hidden,
        _torch_constant(torch, static.final_norm_weight, device=device),
        epsilon,
    )
    rows = _torch_constant(torch, static.output_weight_rows, device=device)
    ids = np.asarray(static.output_row_ids, dtype=np.int64)
    candidate_index = int(np.flatnonzero(ids == result.candidate)[0])
    competitor_index = int(np.flatnonzero(ids == result.competitor)[0])
    logits = rows @ final_normalized
    return logits[candidate_index] - logits[competitor_index]


def _source_margin_from_final_hidden(source: Any, suffix: Any, result: Any, final_hidden: np.ndarray) -> float:
    normalized = source.rmsnorm_float64(
        final_hidden,
        suffix.static.final_norm_weight,
        epsilon=float(suffix.static.rms_epsilon),
    )
    logits = suffix.static.output_weight_rows @ normalized
    ids = np.asarray(suffix.static.output_row_ids, dtype=np.int64)
    candidate_index = int(np.flatnonzero(ids == result.candidate)[0])
    competitor_index = int(np.flatnonzero(ids == result.competitor)[0])
    return float(logits[candidate_index] - logits[competitor_index])


def build_genuine_boundary_problems(
    *,
    harness: Any,
    result: Any,
    layer38_route_weights: CapturedRouteWeightBinding,
    layer39_route_weights: CapturedRouteWeightBinding,
) -> tuple[tuple[BoundaryProblem, ...], tuple[DirectIdentityRecord, ...], dict[str, Any]]:
    """Build the six genuine F0/local-reset derivative problems read-only."""

    source = _source_module("genuine_suffix_vjp")
    source.validate_harness_binding(harness)
    source.validate_margin_inventory(result, harness=harness)
    if not isinstance(harness, source.GenuineSuffixVJPHarness):
        _fail("genuine_harness", "scientific A2 requires the source sealed genuine harness")
    if result.candidate != CANDIDATE or result.competitor != COMPETITOR:
        _fail("margin_identity", "sealed VJP candidate/competitor differs")
    suffix = harness.suffix_tape
    layer38 = harness.layer38_moe_tape
    for binding, tape in (
        (layer38_route_weights, layer38),
        (layer39_route_weights, suffix.l39_moe),
    ):
        binding.validate(require_scientific=True)
        if binding.layer != tape.layer:
            _fail("route_weight_binding", "captured route-weight layer differs from tape")
        if tuple(int(item) for item in binding.expert_ids) != tuple(tape.route_order_expert_ids):
            _fail("route_weight_binding", "captured expert/weight slot association differs")
        authenticated = np.asarray(tape.authenticated_route_weights)
        if authenticated.dtype != np.dtype("float64") or not _exact_array_equal(
            binding.captured_weights.astype(np.float64), authenticated
        ):
            _fail("route_weight_binding", "source tape authenticated weights differ from captured float32 values")

    q38_selected = recompute_b1_q_selected(
        result.layer38_moe.q_moe_aggregate,
        layer38_route_weights,
        require_scientific=True,
    )
    q39_selected = recompute_b1_q_selected(
        result.layer39_moe.q_moe_aggregate,
        layer39_route_weights,
        require_scientific=True,
    )
    selected_point = np.stack(
        (
            np.stack([expert.down_output for expert in layer38.experts]),
            np.stack([expert.down_output for expert in suffix.l39_moe.experts]),
        )
    ).astype(np.float64, copy=False)
    selected_adjoint = np.stack((q38_selected, q39_selected))
    selected_point.setflags(write=False)
    selected_adjoint.setflags(write=False)

    q38 = np.asarray(result.q_layer38_moe_output, dtype=np.float64)
    l38_shared = np.asarray(layer38.shared_gated_output, dtype=np.float64)

    def suffix_margin(value: np.ndarray) -> float:
        rebuilt = source.rebuild_suffix_tape(suffix, l38_output=value)
        ids = np.asarray(rebuilt.static.output_row_ids, dtype=np.int64)
        candidate_index = int(np.flatnonzero(ids == result.candidate)[0])
        competitor_index = int(np.flatnonzero(ids == result.competitor)[0])
        return float(rebuilt.requested_logits[candidate_index] - rebuilt.requested_logits[competitor_index])

    def layer39_output_margin(value: np.ndarray) -> float:
        return _source_margin_from_final_hidden(
            source, suffix, result, np.asarray(suffix.l39_attention_residual) + value
        )

    def layer39_input_margin(value: np.ndarray) -> float:
        rebuilt = source.rebuild_moe_tape(suffix.l39_moe, input_value=value)
        return _source_margin_from_final_hidden(
            source,
            suffix,
            result,
            np.asarray(suffix.l39_attention_residual) + rebuilt.output,
        )

    def layer38_input_scalar(value: np.ndarray) -> float:
        rebuilt = source.rebuild_moe_tape(layer38, input_value=value)
        return float(q38 @ rebuilt.output)

    problems = (
        BoundaryProblem(
            boundary_id="layer39_moe_output",
            layer="39",
            point=np.asarray(suffix.l39_moe.output, dtype=np.float64),
            analytic_adjoint=np.asarray(result.q_layer39_moe_output, dtype=np.float64),
            scalar_function=layer39_output_margin,
            torch_scalar_function=lambda torch, x: _torch_suffix_margin_from_l39_output(
                torch, x, harness, result
            ),
        ),
        BoundaryProblem(
            boundary_id="layer39_moe_input",
            layer="39",
            point=np.asarray(suffix.l39_moe.input_value, dtype=np.float64),
            analytic_adjoint=np.asarray(result.q_layer39_moe_input, dtype=np.float64),
            scalar_function=layer39_input_margin,
            torch_scalar_function=lambda torch, x: _torch_suffix_margin_from_l39_input(
                torch, x, harness, result
            ),
        ),
        BoundaryProblem(
            boundary_id="layer38_output",
            layer="38",
            point=np.asarray(suffix.l38_output, dtype=np.float64),
            analytic_adjoint=np.asarray(result.q_layer38_layer_output, dtype=np.float64),
            scalar_function=suffix_margin,
            torch_scalar_function=lambda torch, x: _torch_suffix_margin(torch, x, harness, result),
        ),
        BoundaryProblem(
            boundary_id="layer38_routed_aggregate",
            layer="38",
            point=np.asarray(layer38.routed_aggregate, dtype=np.float64),
            analytic_adjoint=np.asarray(result.layer38_moe.q_moe_aggregate, dtype=np.float64),
            scalar_function=lambda value: float(q38 @ (value + l38_shared)),
            torch_scalar_function=lambda torch, x: (
                _torch_constant(torch, q38, device=x.device)
                @ (x + _torch_constant(torch, l38_shared, device=x.device))
            ),
        ),
        BoundaryProblem(
            boundary_id="layer38_moe_input",
            layer="38",
            point=np.asarray(layer38.input_value, dtype=np.float64),
            analytic_adjoint=np.asarray(result.q_layer38_moe_input, dtype=np.float64),
            scalar_function=layer38_input_scalar,
            torch_scalar_function=lambda torch, x: (
                _torch_constant(torch, q38, device=x.device) @ _torch_moe(torch, x, layer38)
            ),
        ),
        BoundaryProblem(
            boundary_id="selected_expert_down_output_slots",
            layer="38+39",
            point=selected_point,
            analytic_adjoint=selected_adjoint,
            scalar_function=lambda value: float(np.sum(selected_adjoint * value, dtype=np.float64)),
            torch_scalar_function=lambda torch, x: torch.sum(
                _torch_constant(torch, selected_adjoint, device=x.device) * x
            ),
        ),
    )

    final_expected = (
        suffix.static.output_weight_rows[
            int(np.flatnonzero(suffix.static.output_row_ids == result.candidate)[0])
        ]
        - suffix.static.output_weight_rows[
            int(np.flatnonzero(suffix.static.output_row_ids == result.competitor)[0])
        ]
    )
    identities = (
        direct_identity_record(
            "final_output_row_difference",
            np.asarray(final_expected, dtype=np.float64),
            result.q_final_normalized,
            detail="direct output-head margin identity",
        ),
        direct_identity_record(
            "layer39_moe_output_equals_final_hidden_adjoint",
            result.q_final_hidden,
            result.q_layer39_moe_output,
            detail="final residual addition identity",
        ),
        direct_identity_record(
            "layer39_routed_aggregate_equals_moe_output_adjoint",
            result.layer39_moe.q_moe_output,
            result.layer39_moe.q_moe_aggregate,
            detail="routed aggregate add identity",
        ),
        direct_identity_record(
            "layer38_moe_output_equals_layer_output_adjoint",
            result.q_layer38_layer_output,
            result.q_layer38_moe_output,
            detail="layer-38 local reset identity",
        ),
        direct_identity_record(
            "layer38_routed_aggregate_equals_moe_output_adjoint",
            result.layer38_moe.q_moe_output,
            result.layer38_moe.q_moe_aggregate,
            detail="routed aggregate add identity",
        ),
        direct_identity_record(
            "layer38_q_selected_captured_weight_identity",
            recompute_b1_q_selected(
                result.layer38_moe.q_moe_aggregate,
                layer38_route_weights,
                require_scientific=True,
            ),
            q38_selected,
            detail="captured float32 route weight applied exactly once",
        ),
        direct_identity_record(
            "layer39_q_selected_captured_weight_identity",
            recompute_b1_q_selected(
                result.layer39_moe.q_moe_aggregate,
                layer39_route_weights,
                require_scientific=True,
            ),
            q39_selected,
            detail="captured float32 route weight applied exactly once",
        ),
    )
    q_bindings = {
        "layer38": {
            "route_ids_sha256": _array_sha256(layer38_route_weights.expert_ids),
            "captured_route_weights_raw_payload_sha256": (
                layer38_route_weights.source_payload_sha256
            ),
            "captured_route_weights_sha256": layer38_route_weights.logical_content_sha256,
            "q_aggregate_sha256": _array_sha256(result.layer38_moe.q_moe_aggregate),
            "q_selected_sha256": _array_sha256(q38_selected),
            "source_dtype": "float32",
            "output_dtype": "float64",
            "route_weight_application_count": 1,
        },
        "layer39": {
            "route_ids_sha256": _array_sha256(layer39_route_weights.expert_ids),
            "captured_route_weights_raw_payload_sha256": (
                layer39_route_weights.source_payload_sha256
            ),
            "captured_route_weights_sha256": layer39_route_weights.logical_content_sha256,
            "q_aggregate_sha256": _array_sha256(result.layer39_moe.q_moe_aggregate),
            "q_selected_sha256": _array_sha256(q39_selected),
            "source_dtype": "float32",
            "output_dtype": "float64",
            "route_weight_application_count": 1,
        },
    }
    return problems, identities, q_bindings


def _torch_suffix_margin_from_l39_output(torch: Any, output: Any, harness: Any, result: Any) -> Any:
    suffix = harness.suffix_tape
    device = output.device
    final_hidden = _torch_constant(
        torch, suffix.l39_attention_residual, device=device
    ) + output
    normalized = _torch_rmsnorm(
        torch,
        final_hidden,
        _torch_constant(torch, suffix.static.final_norm_weight, device=device),
        float(suffix.static.rms_epsilon),
    )
    rows = _torch_constant(torch, suffix.static.output_weight_rows, device=device)
    ids = np.asarray(suffix.static.output_row_ids, dtype=np.int64)
    candidate_index = int(np.flatnonzero(ids == result.candidate)[0])
    competitor_index = int(np.flatnonzero(ids == result.competitor)[0])
    logits = rows @ normalized
    return logits[candidate_index] - logits[competitor_index]


def _torch_suffix_margin_from_l39_input(torch: Any, moe_input: Any, harness: Any, result: Any) -> Any:
    suffix = harness.suffix_tape
    device = moe_input.device
    moe_output = _torch_moe(torch, moe_input, suffix.l39_moe)
    final_hidden = _torch_constant(
        torch, suffix.l39_attention_residual, device=device
    ) + moe_output
    normalized = _torch_rmsnorm(
        torch,
        final_hidden,
        _torch_constant(torch, suffix.static.final_norm_weight, device=device),
        float(suffix.static.rms_epsilon),
    )
    rows = _torch_constant(torch, suffix.static.output_weight_rows, device=device)
    ids = np.asarray(suffix.static.output_row_ids, dtype=np.int64)
    candidate_index = int(np.flatnonzero(ids == result.candidate)[0])
    competitor_index = int(np.flatnonzero(ids == result.competitor)[0])
    logits = rows @ normalized
    return logits[candidate_index] - logits[competitor_index]


def authorize_genuine_suffix_vjp(
    *,
    prerequisites: PrerequisiteBinding,
    harness: Any,
    result: Any,
    layer38_route_weights: CapturedRouteWeightBinding,
    layer39_route_weights: CapturedRouteWeightBinding,
) -> VJPAuthorizationResult:
    """Run the enabled A2 audit around an already-built sealed genuine VJP."""

    prerequisites.validate(require_scientific=True)
    source = _source_module("genuine_suffix_vjp")
    source.validate_harness_binding(harness)
    if harness.evidence_binding.model_sha256 != prerequisites.model_sha256:
        _fail("harness_binding", "source harness model differs from prerequisites")
    if harness.evidence_binding.capture_manifest_sha256 != prerequisites.trace_manifest_sha256:
        _fail("harness_binding", "source harness trace differs from prerequisites")
    if harness.evidence_binding.graph_sha256 != prerequisites.graph_sha256:
        _fail("harness_binding", "source harness graph differs from prerequisites")
    if harness.evidence_binding.llama_cpp_commit != prerequisites.llama_cpp_commit:
        _fail("harness_binding", "source harness llama.cpp commit differs from prerequisites")
    if harness.evidence_binding.token_position != prerequisites.token_position:
        _fail("harness_binding", "source harness token position differs from prerequisites")
    require_runtime_f0_harness_binding(
        prerequisites, harness.evidence_binding.binding_sha256
    )
    problems, identities, q_bindings = build_genuine_boundary_problems(
        harness=harness,
        result=result,
        layer38_route_weights=layer38_route_weights,
        layer39_route_weights=layer39_route_weights,
    )
    return authorize_boundary_problems(
        prerequisites=prerequisites,
        problems=problems,
        direct_identities=identities,
        source_harness_binding_sha256=harness.evidence_binding.binding_sha256,
        q_selected_bindings=q_bindings,
        require_scientific=True,
    )


# ---------------------------------------------------------------------------
# Controlled deterministic fixtures
# ---------------------------------------------------------------------------


def make_controlled_prerequisite_payloads(
    *, implementation_commit: str = "1" * 40
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    a0 = {
        "schema": GATE_A0_SCHEMA,
        "gate_a0_pass": True,
        "source_commit": RESOLVED_SOURCE_COMMIT,
        "model_sha256": MODEL_SHA256,
        "trace_manifest_sha256": TRACE_MANIFEST_SHA256,
        "llama_cpp_commit": LLAMA_CPP_COMMIT,
        "exact_check_failures": [],
        "negative_control_failures": [],
        "route_audit_failures": [],
    }
    identity = scientific_row_defaults()
    identity.update({"boundary_pass": True})
    a1 = {
        "schema": GATE_A1_SCHEMA,
        "gate_a1_pass": True,
        "negative_controls_all_rejected": True,
        "failed_boundary_count": 0,
        "boundary_rows": [identity],
    }
    measurement_binding = {
        "sequence_id": SEQUENCE_ID,
        "token_position": TOKEN_POSITION,
        "absolute_position": 22,
        "context_length": 23,
        "candidate": CANDIDATE,
        "competitor": COMPETITOR,
        "cache_row_hashes": {"K": {"sha256": "2" * 64}, "V": {"sha256": "3" * 64}},
        "gate_a1_freeze_sha256": "4" * 64,
        "gate_a1_freeze_content_sha256": "5" * 64,
        "source_harness_sha256": "6" * 64,
        "source_harness_binding_sha256": "7" * 64,
        "implementation_sha256": "8" * 64,
        "model_sha256": MODEL_SHA256,
        "trace_manifest_sha256": TRACE_MANIFEST_SHA256,
        "graph_sha256": GRAPH_SHA256,
        "capture_map_sha256": CAPTURE_MAP_SHA256,
        "llama_cpp_commit": LLAMA_CPP_COMMIT,
        "resolved_source_commit": RESOLVED_SOURCE_COMMIT,
        "tested_implementation_commit": "ae5a9b045c56b1c15688aa7bb64c6414aa2582fa",
    }
    cache = {
        "schema": CACHE_ALIGNMENT_SCHEMA,
        "status": "measured_not_yet_authorizing_vjp",
        "evidence_grade": "GRADE A",
        "scientific_use_authorized": False,
        "heldout_opened": False,
        "runtime_harness_binding_sha256": measurement_binding[
            "source_harness_binding_sha256"
        ],
        "binding": measurement_binding,
        "binding_sha256": canonical_json_sha256(measurement_binding),
        "forward_contracts": {
            "F0": CACHE_MEASUREMENT_F0_CONTRACT,
            "F1": CACHE_MEASUREMENT_F1_CONTRACT,
            "F2": CACHE_MEASUREMENT_F2_CONTRACT,
        },
        "derivative_contract": CACHE_MEASUREMENT_DERIVATIVE_CONTRACT,
        "literal_float16_cast_derivative_claimed": False,
        "straight_through_estimator_used": False,
        "comparison_rows": [
            {"boundary": boundary, "comparison": comparison}
            for boundary in CACHE_REQUIRED_BOUNDARIES
            for comparison in ("F0_minus_F1", "F1_minus_F2")
        ],
        "decomposition_rows": [
            {"boundary": boundary, "status": "pass"}
            for boundary in CACHE_REQUIRED_BOUNDARIES
        ],
        "array_hashes": {},
        "margin_effect": {
            "candidate": CANDIDATE,
            "competitor": COMPETITOR,
            "cast_materiality_requires_prefrozen_decision_rule": True,
        },
        "interpretation": {
            "observed_errors_are_universal_bounds": False,
            "authorizes_backend_certificate": False,
        },
    }
    cache["artifact_content_sha256"] = canonical_json_sha256(cache)
    cache_artifact_sha = _canonical_payload_hash(cache)
    source = _source_module("genuine_suffix_vjp")
    decision_binding = {
        "source_commit": RESOLVED_SOURCE_COMMIT,
        "implementation_commit": implementation_commit,
        "model_sha256": MODEL_SHA256,
        "trace_manifest_sha256": TRACE_MANIFEST_SHA256,
        "graph_sha256": GRAPH_SHA256,
        "llama_cpp_commit": LLAMA_CPP_COMMIT,
        "sequence_id": SEQUENCE_ID,
        "token_position": TOKEN_POSITION,
        "candidate": CANDIDATE,
        "competitor": COMPETITOR,
        "measurement_binding_sha256": cache["binding_sha256"],
        "source_harness_binding_sha256": measurement_binding[
            "source_harness_binding_sha256"
        ],
    }
    cache_authorization = {
        "schema": CACHE_AUTHORIZATION_SCHEMA,
        "status": "pass",
        "cache_forward_vjp_authorization_pass": True,
        "decision_rule_frozen_before_genuine_alignment_access": True,
        "decision_rule_selected_from_genuine_observations": False,
        "f0_nominal_surrogate_aligned_for_vjp": True,
        "literal_float16_cast_derivative_claimed": False,
        "straight_through_estimator_used": False,
        "heldout_opened": False,
        "cache_alignment_artifact_sha256": cache_artifact_sha,
        "cache_alignment_content_sha256": cache["artifact_content_sha256"],
        "measurement_f0_contract": CACHE_MEASUREMENT_F0_CONTRACT,
        "f0_cache_edge_contract": source.CACHE_EDGE_CONTRACT,
        "binding": decision_binding,
        "binding_sha256": canonical_json_sha256(decision_binding),
    }
    return a0, a1, cache, cache_authorization


def make_controlled_boundary_problems(
    *,
    reference_error: float = 0.0,
    corrupt_boundary: str | None = None,
    nonfinite_boundary: str | None = None,
) -> tuple[tuple[BoundaryProblem, ...], tuple[DirectIdentityRecord, ...]]:
    problems: list[BoundaryProblem] = []
    for boundary_index, boundary_id in enumerate(REQUIRED_BOUNDARIES):
        shape = (2, 8, 4) if boundary_id == "selected_expert_down_output_slots" else (32,)
        point = np.linspace(-0.4, 0.6, int(np.prod(shape)), dtype=np.float64).reshape(shape)
        coefficient = np.linspace(0.5, 1.3, point.size, dtype=np.float64).reshape(shape)
        linear = np.linspace(1.0, 2.0, point.size, dtype=np.float64).reshape(shape)
        adjoint = coefficient * point + linear
        if corrupt_boundary == boundary_id:
            adjoint = adjoint.copy()
            adjoint.reshape(-1)[0] += 1.0e-2
        if nonfinite_boundary == boundary_id:
            adjoint = adjoint.copy()
            adjoint.reshape(-1)[0] = np.nan

        def scalar(value: np.ndarray, a: np.ndarray = coefficient, b: np.ndarray = linear) -> float:
            return float(np.sum(0.5 * a * value * value + b * value, dtype=np.float64))

        reference = coefficient * point + linear
        if reference_error:
            reference = reference.copy()
            reference.reshape(-1)[0] += reference_error
        problems.append(
            BoundaryProblem(
                boundary_id=boundary_id,
                layer=("38+39" if boundary_index == 5 else ("39" if boundary_index < 2 else "38")),
                point=_readonly_array(point),
                analytic_adjoint=_readonly_array(adjoint),
                scalar_function=scalar,
                reference_adjoint=_readonly_array(reference),
                reference_kind="pytorch_float64_autograd",
            )
        )
    identity_value = np.asarray([1.0, -2.0, 3.0], dtype=np.float64)
    identities = (
        direct_identity_record(
            "controlled_final_identity",
            identity_value,
            identity_value.copy(),
            detail="controlled direct final-layer identity",
        ),
    )
    return tuple(problems), identities


def run_controlled_authorization_fixture(
    *,
    reference_error: float = 0.0,
    corrupt_boundary: str | None = None,
    nonfinite_boundary: str | None = None,
) -> VJPAuthorizationResult:
    implementation_commit = "1" * 40
    a0, a1, cache, cache_authorization = make_controlled_prerequisite_payloads(
        implementation_commit=implementation_commit
    )
    prerequisites = bind_controlled_prerequisites(
        gate_a0=a0,
        gate_a1=a1,
        cache_alignment=cache,
        cache_authorization=cache_authorization,
        implementation_commit=implementation_commit,
    )
    problems, identities = make_controlled_boundary_problems(
        reference_error=reference_error,
        corrupt_boundary=corrupt_boundary,
        nonfinite_boundary=nonfinite_boundary,
    )
    return authorize_boundary_problems(
        prerequisites=prerequisites,
        problems=problems,
        direct_identities=identities,
        source_harness_binding_sha256=None,
        q_selected_bindings={},
        require_scientific=False,
    )


def _write_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        _fail("reporting", f"refusing to write empty table {path.name}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    write_csv(path, fields, ({key: row.get(key, "") for key in fields} for row in rows))


def write_vjp_authorization_run(
    *, run_dir: Path, result: VJPAuthorizationResult, run_id: str
) -> None:
    run_dir = ensure_within(run_dir)
    scaffold_run(run_dir)
    summary = result.to_mapping()
    summary["run_id"] = run_id
    write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "genuine_vjp_authorization.json", summary)
    write_json(
        run_dir / "resolved_config.json",
        {
            "schema": "rankbounds-k2-vjp-authorization-run-config-v1",
            "run_id": run_id,
            "threshold_contract": dict(THRESHOLD_CONTRACT),
            "held_out_status": "closed",
        },
    )
    write_json(
        run_dir / "provenance.json",
        {
            "schema": "rankbounds-k2-vjp-authorization-provenance-v1",
            "source_commit": RESOLVED_SOURCE_COMMIT,
            "model_sha256": MODEL_SHA256,
            "trace_manifest_sha256": TRACE_MANIFEST_SHA256,
            "graph_sha256": GRAPH_SHA256,
            "llama_cpp_commit": LLAMA_CPP_COMMIT,
            "prerequisite_binding_sha256": result.prerequisite_binding_sha256,
            "threshold_config_sha256": result.threshold_config_sha256,
            "source_harness_binding_sha256": result.source_harness_binding_sha256,
        },
    )
    status = "A2_pass" if result.gate_a2_pass else result.status
    summary_rows = [
        item.to_mapping(run_id=run_id, a2_status=status)
        for item in result.boundary_summaries
    ]
    _write_rows(
        run_dir / "tables" / "vjp_authorization_summary.csv", summary_rows
    )
    _write_rows(
        run_dir / "tables" / "genuine_vjp_authorization.csv", summary_rows
    )
    _write_rows(run_dir / "genuine_vjp_authorization.csv", summary_rows)
    _write_rows(
        run_dir / "tables" / "vjp_finite_difference_audit.csv",
        [item.to_mapping(run_id=run_id, a2_status=status) for item in result.finite_difference_records],
    )
    _write_rows(
        run_dir / "tables" / "vjp_torch_audit.csv",
        [item.to_mapping(run_id=run_id, a2_status=status) for item in result.torch_records],
    )
    _write_rows(
        run_dir / "tables" / "vjp_direct_identities.csv",
        [item.to_mapping(run_id=run_id, a2_status=status) for item in result.direct_identity_records],
    )
    inventory_rows = []
    observed = {item.boundary_id for item in result.boundary_summaries}
    for boundary_id in REQUIRED_BOUNDARIES:
        row = scientific_row_defaults()
        row.update(
            {
                "run_id": run_id,
                "split_or_diagnostic_status": "genuine_vjp_inventory",
                "candidate": CANDIDATE,
                "competitor": COMPETITOR,
                "vjp_authorization_status": status,
                "boundary_id": boundary_id,
                "present": boundary_id in observed,
                "status": "pass" if boundary_id in observed else "fail",
            }
        )
        inventory_rows.append(row)
    _write_rows(run_dir / "tables" / "vjp_inventory.csv", inventory_rows)
    write_text(
        run_dir / "STATUS.md",
        f"# VJP authorization status\n\n- status: `{result.status}`\n"
        f"- Gate A2: `{result.gate_a2_pass}`\n- held-out: `closed`\n",
    )
    write_text(
        run_dir / "REPORT.md",
        "# VJP authorization report\n\n"
        f"Gate A2: **{'PASS' if result.gate_a2_pass else 'NOT AUTHORIZED'}**.\n\n"
        f"Six-boundary finite-difference records: {len(result.finite_difference_records)}. "
        f"Nonfinite values: {result.nonfinite_count}.\n\n"
        "The derivative is F0 only. No derivative through the FP16 cast and no "
        "straight-through estimator is claimed.\n",
    )


__all__ = [
    "AUTHORIZATION_SCHEMA",
    "BEST_STEP_RULE",
    "BOUNDARY_SUMMARY_SCHEMA",
    "CACHE_ALIGNMENT_SCHEMA",
    "CACHE_AUTHORIZATION_SCHEMA",
    "BoundaryProblem",
    "BoundarySummary",
    "CapturedRouteWeightBinding",
    "DirectIdentityRecord",
    "FINITE_DIFFERENCE_STEPS",
    "FiniteDifferenceRecord",
    "MANUAL_VS_PYTORCH_MAX_ABSOLUTE_ERROR",
    "PrerequisiteBinding",
    "RANDOM_DIRECTION_COUNT",
    "RANDOM_DIRECTION_MAX_RELATIVE_ERROR",
    "REQUIRED_BOUNDARIES",
    "SAMPLED_COORDINATE_COUNT",
    "SAMPLED_COORDINATE_MAX_RELATIVE_ERROR",
    "THRESHOLD_CONTRACT",
    "TorchAuditRecord",
    "VJPAuthorizationError",
    "VJPAuthorizationResult",
    "audit_boundary",
    "audit_torch_reference",
    "authenticate_captured_route_weights",
    "authenticate_prerequisite_paths",
    "authorize_boundary_problems",
    "authorize_genuine_suffix_vjp",
    "bind_captured_route_weights",
    "bind_controlled_prerequisites",
    "build_genuine_boundary_problems",
    "direct_identity_record",
    "make_controlled_boundary_problems",
    "make_controlled_prerequisite_payloads",
    "recompute_b1_q_selected",
    "require_runtime_f0_harness_binding",
    "run_controlled_authorization_fixture",
    "validate_threshold_contract",
    "write_vjp_authorization_run",
]
