"""Controlled-fixture implementation of a Grade-B1 K=2 geometry oracle.

The evaluator resets to authenticated exact local activations and exact
nominal adjoints at layers 38 and 39.  It therefore diagnoses signed two-layer
geometry but does not propagate uncertain state and is not deployable.

The implemented evaluator is authorized only for adversarially authenticated
controlled fixtures. Genuine evaluation and all scientific writing are hard
blocked until a producer-bound factory/proof-token verifier exists. Fixture
payloads contain captured ``x_down``, routes, routing weights, aggregate
nominal adjoints, per-selected-output adjoints and base margins for 128 ordered
competitors. It verifies bit-exactly that each selected-output adjoint equals
the route weight times ``dm / d(routed_aggregate)`` before evaluation. Replay
and VJP evidence are opened and hashed, rather than accepted as status strings.
Selected controlled projections use a deterministic all-positive-zero base
codec, and base/residual files are rederived from authoritative bytes. Missing
inputs never become numeric zero.

No target-labelled field is accepted.  The shadow candidate selects the
oracle path; an authoritative candidate ID is retained only for post-decision
Grade-A agreement accounting. Controlled results are explicitly nominal
Grade-B1 top-K diagnostics, never scientific results, certifications, or
complete-vocabulary claims.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from types import MappingProxyType
import re
from typing import Any, Final, Iterable, Mapping, Sequence

import numpy as np


INPUT_SCHEMA: Final[str] = "rankbounds-k2-down-oracle-input-v2"
RESULT_SCHEMA: Final[str] = "rankbounds-k2-down-oracle-result-v2"
CONFIG_SCHEMA: Final[str] = "rankbounds-k2-down-oracle-config-v2"
GENUINE_DATA_CLASS: Final[str] = "authenticated_genuine_k2_exact_local_inputs"
CONTROLLED_DATA_CLASS: Final[str] = "controlled_test_fixture"
EVIDENCE_GRADE: Final[str] = "GRADE_B1_exact_activation_local_oracle"
REPLAY_EVIDENCE_SCHEMA: Final[str] = "rankbounds-k2-oracle-controlled-replay-evidence-v1"
VJP_EVIDENCE_SCHEMA: Final[str] = "rankbounds-k2-oracle-controlled-vjp-evidence-v1"
PRE_GATE_REPLAY_SCHEMA: Final[str] = "rankbounds-genuine-two-layer-replay-v2"
PRE_GATE_VJP_TAPE_SCHEMA: Final[str] = "rankbounds-typed-sha-bound-suffix-vjp-tape-v2"
PRE_GATE_VJP_HARNESS_SCHEMA: Final[str] = "rankbounds-genuine-suffix-vjp-harness-v2"
PRE_GATE_VJP_LEGACY_HARNESS_SCHEMA: Final[str] = "rankbounds-genuine-suffix-vjp-harness-v1"
PRE_GATE_MARGIN_VJP_SCHEMA: Final[str] = "rankbounds-suffix-margin-vjp-v2"
PRE_GATE_VJP_AUDIT_SCHEMA: Final[str] = "rankbounds-genuine-suffix-vjp-audit-v1"
AUTHENTICATION_CONTRACT: Final[str] = (
    "derived_from_opened_replay_vjp_and_selected_projection_artifacts_v2"
)
Q_BOUNDARY_CONTRACT: Final[str] = (
    "dm_d_routed_aggregate_before_selected_expert_route_weight"
)
Q_SELECTED_DOWN_CONTRACT: Final[str] = (
    "q_selected_down_output_equals_route_weight_times_q_moe_aggregate_bit_exact"
)
X_DOWN_ACTIVATION_CONTRACT: Final[str] = (
    "captured_materialized_selected_routed_swiglu_down_input_not_recomputed"
)
RECONSTRUCTION_CONTRACT: Final[str] = (
    "same_dtype_base_plus_residual_bit_exact_authoritative_projection"
)
BASE_ONLY_CLEARANCE_STATUS: Final[str] = (
    "unavailable_unbounded_no_free_exact_local_radius"
)
FALSE_CERTIFICATE_STATUS: Final[str] = "not_applicable_grade_b1_nominal_oracle"
TRAFFIC_DOMINANCE_STATUS: Final[str] = (
    "not_evaluable_symmetric_joint_layer_refinement"
)
GGUF_CROSS_BINDING_STATUS: Final[str] = (
    "blocked_exported_authoritative_projection_not_directly_rederived_from_pinned_gguf"
)
IMPLEMENTATION_STATUS: Final[str] = (
    "controlled_fixture_ready_genuine_builder_and_factory_token_unavailable"
)
CONTROLLED_RESULT_STATUS: Final[str] = "controlled_fixture_complete_science_blocked"
SCIENTIFIC_FACTORY_STATUS: Final[str] = "unavailable_no_authenticated_factory_or_proof_token"
AUTHENTICATED_FACTORY_STATUS: Final[str] = "authenticated_factory_proof_token_valid"
AUTHORIZED_GENUINE_RESULT_STATUS: Final[str] = "authenticated_genuine_complete"
CONTROLLED_BASE_CODEC_SCHEMA: Final[str] = "rankbounds-controlled-down-base-codec-v1"
CONTROLLED_BASE_CODEC_ID: Final[str] = "controlled_same_dtype_zero_base_exact_residual_v1"
EXPECTED_SOURCE_PARENT_COMMIT: Final[str] = "f957a5f78faa1cf66cfbec487daf4590e0b1956b"
EXPECTED_SOURCE_EXPERIMENT_HEAD: Final[str] = "39206f5afaf96474f6edb5bbb7c2bc831c4e88ac"
EXPECTED_MODEL_SHA256: Final[str] = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
EXPECTED_LLAMA_CPP_COMMIT: Final[str] = "0e4a0362239713ea95a6864a17a8de4b0ad90d62"
LAYERS: Final[tuple[int, int]] = (38, 39)
STAGES: Final[tuple[str, str, str]] = ("D4", "D6", "exact_directional_row")
COMPETITOR_COUNTS: Final[tuple[int, int, int, int]] = (2, 8, 32, 128)
VOCABULARY_ROWS: Final[int] = 248_320
GENUINE_OUTPUT_WIDTH: Final[int] = 2048
GENUINE_DOWN_WIDTH: Final[int] = 512
GENUINE_SELECTED_EXPERTS: Final[int] = 8
GENUINE_EXPERTS_PER_LAYER: Final[int] = 256
EXPECTED_SIX_BIT_PER_LAYER: Final[int] = 6_291_520
EXPECTED_Q8_PER_LAYER: Final[int] = 8_912_896
RECORD_ARRAYS: Final[frozenset[str]] = frozenset(
    {
        "competitor_ids",
        "base_margins",
        *(f"layer{layer}_{name}" for layer in LAYERS for name in (
            "expert_ids",
            "routing_weights",
            "x_down",
            "q_moe_aggregate",
            "q_selected_down_output",
        )),
    }
)


class K2OracleError(RuntimeError):
    """Base class for fail-closed K=2 oracle errors."""


class MissingGenuineInputError(K2OracleError):
    """A required exact activation, adjoint, route or residual is absent."""


class InputAuthenticationError(K2OracleError):
    """An input differs from its content-addressed declaration."""


class OracleContractError(K2OracleError):
    """Authenticated bytes violate the Grade-B1 mathematical contract."""


class OracleContainmentError(K2OracleError):
    """A progressive interval failed to contain the exact local scalar."""


class GenuineOracleBlocked(OracleContractError):
    """Genuine evaluation is unavailable until an authenticated builder exists."""


@dataclass(frozen=True)
class OracleGeometry:
    output_width: int
    down_width: int
    selected_experts: int
    experts_per_layer: int
    vocabulary_rows: int


@dataclass(frozen=True)
class TrafficBaselines:
    six_bit_per_layer: int
    q8_per_layer: int
    six_bit_two_layer: int
    q8_two_layer: int


@dataclass(frozen=True)
class GateThresholds:
    candidate_agreement_min: float
    reconstruction_failures_max: int
    median_proof_to_six_bit_max: float
    p95_proof_to_q8_max: float
    d4_or_d6_correct_clearance_min: float
    max_unexplained_single_layer_traffic_fraction: float


@dataclass(frozen=True)
class OracleConfiguration:
    competitor_counts: tuple[int, ...]
    gate: GateThresholds


@dataclass(frozen=True)
class RecordReference:
    sequence: str
    token_position: int
    candidate_id: int
    shadow_candidate_id: int
    authoritative_candidate_id: int
    payload_file: str
    payload_sha256: str
    array_sha256: Mapping[str, str]


@dataclass(frozen=True)
class ResidualReference:
    layer: int
    expert: int
    payload_file: str
    payload_sha256: str
    array_sha256: str
    authoritative_projection_file: str
    authoritative_projection_payload_sha256: str
    authoritative_projection_array_sha256: str
    base_projection_file: str
    base_projection_payload_sha256: str
    base_projection_array_sha256: str
    source_gguf_tensor_sha256: str
    source_model_sha256: str
    reconstruction_contract: str
    base_codec_binding_sha256: str


@dataclass(frozen=True)
class EvidenceArtifactReference:
    name: str
    payload_file: str
    payload_sha256: str


@dataclass(frozen=True)
class OracleRecord:
    reference: RecordReference
    competitor_ids: np.ndarray
    base_margins: np.ndarray
    expert_ids: Mapping[int, np.ndarray]
    routing_weights: Mapping[int, np.ndarray]
    x_down: Mapping[int, np.ndarray]
    q_moe_aggregate: Mapping[int, np.ndarray]
    q_selected_down_output: Mapping[int, np.ndarray]


@dataclass(frozen=True)
class OracleCorpus:
    manifest_path: Path
    manifest_sha256: str
    root: Path
    data_class: str
    run_id: str
    source_parent_commit: str
    source_experiment_head: str
    new_experiment_head: str
    model_sha256: str
    trace_sha256: str
    replay_sha256: str
    vjp_sha256: str
    base_codec_binding_sha256: str
    base_codec: Mapping[str, Any]
    split: str
    geometry: OracleGeometry
    baselines: TrafficBaselines
    records: tuple[RecordReference, ...]
    residuals: Mapping[tuple[int, int], ResidualReference]
    selected_residual_files_authenticated: tuple[str, ...]
    selected_projection_files_authenticated: tuple[str, ...]
    evidence_files_authenticated: tuple[str, ...]


@dataclass(frozen=True)
class DirectionalStage:
    name: str
    centre: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    incremental_payload_bytes: int


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise OracleContractError(message)


def _required(mapping: Mapping[str, Any], field: str, context: str) -> Any:
    if field not in mapping:
        raise MissingGenuineInputError(f"missing {context}.{field}")
    return mapping[field]


def _integer(value: object, field: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise OracleContractError(f"{field} must be an integer >= {minimum}")
    return value


def _finite(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OracleContractError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise OracleContractError(f"{field} must be finite")
    return result


def _probability(value: object, field: str) -> float:
    result = _finite(value, field)
    if result < 0.0 or result > 1.0:
        raise OracleContractError(f"{field} must be in [0,1]")
    return result


def _valid_sha(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def sha256_file(path: Path, *, chunk_bytes: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def canonical_sha256(value: object) -> str:
    """Hash a JSON value under the repository's canonical binding contract."""

    try:
        payload = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise OracleContractError(f"value is not canonical-JSON encodable: {exc}") from exc
    return hashlib.sha256(payload).hexdigest()


def controlled_base_codec() -> dict[str, Any]:
    """Return the only codec authorized for controlled oracle fixtures."""

    return {
        "schema": CONTROLLED_BASE_CODEC_SCHEMA,
        "codec_id": CONTROLLED_BASE_CODEC_ID,
        "parameters": {
            "projection_dtype": "float32",
            "base_rule": "same_shape_all_positive_zero",
            "residual_rule": "same_dtype_authoritative_minus_base",
            "rounding": "numpy_same_dtype",
        },
    }


def _normalise_key(value: object) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", str(value)).strip("_").lower()


def reject_target_fields(value: object, location: str = "manifest") -> None:
    """Reject target-labelled fields recursively before any oracle decision."""

    if isinstance(value, Mapping):
        for raw_key, nested in value.items():
            key = _normalise_key(raw_key)
            child = f"{location}.{raw_key}"
            if "target" in key.split("_") or key.startswith("target"):
                raise OracleContractError(f"target-labelled oracle field is forbidden: {child}")
            reject_target_fields(nested, child)
    elif isinstance(value, (list, tuple)):
        for index, nested in enumerate(value):
            reject_target_fields(nested, f"{location}[{index}]")


def _safe_child(root: Path, relative_name: str) -> Path:
    relative = Path(relative_name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise InputAuthenticationError(f"input path escapes corpus: {relative_name!r}")
    unresolved = root / relative
    if unresolved.is_symlink():
        raise InputAuthenticationError(f"input payload must not be a symlink: {relative_name}")
    try:
        path = unresolved.resolve(strict=True)
    except OSError as exc:
        raise MissingGenuineInputError(f"input payload is unavailable: {relative_name}") from exc
    if root != path and root not in path.parents:
        raise InputAuthenticationError(f"input payload escaped corpus: {relative_name}")
    if not path.is_file():
        raise MissingGenuineInputError(f"input payload is not a file: {relative_name}")
    return path


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputAuthenticationError(f"cannot read JSON {path}: {exc}") from exc
    _require(isinstance(value, dict), f"JSON root must be an object: {path}")
    return value


def _commit(value: object, field: str) -> str:
    _require(
        isinstance(value, str) and bool(re.fullmatch(r"[0-9a-fA-F]{40}", value)),
        f"{field} is malformed",
    )
    return str(value).lower()


def _evidence_reference(
    document: Mapping[str, Any], name: str
) -> EvidenceArtifactReference:
    raw = _required(document, name, "manifest.evidence_artifacts")
    _require(isinstance(raw, Mapping), f"evidence artifact {name} must be an object")
    payload_file = _required(raw, "payload_file", f"evidence_artifacts.{name}")
    payload_sha256 = _required(raw, "payload_sha256", f"evidence_artifacts.{name}")
    _require(
        isinstance(payload_file, str) and bool(payload_file),
        f"evidence artifact {name} payload_file is invalid",
    )
    _require(_valid_sha(payload_sha256), f"evidence artifact {name} SHA-256 is malformed")
    return EvidenceArtifactReference(name, payload_file, str(payload_sha256).lower())


def _open_evidence_json(
    root: Path, reference: EvidenceArtifactReference
) -> tuple[Path, dict[str, Any]]:
    path = _safe_child(root, reference.payload_file)
    if sha256_file(path) != reference.payload_sha256:
        raise InputAuthenticationError(
            f"evidence artifact SHA-256 differs: {reference.name}"
        )
    return path, _read_json(path)


def _authenticate_evidence_artifacts(
    root: Path,
    manifest: Mapping[str, Any],
    *,
    data_class: str,
    model_sha256: str,
    trace_sha256: str,
    llama_cpp_commit: str,
    base_codec_binding_sha256: str,
) -> tuple[
    EvidenceArtifactReference,
    EvidenceArtifactReference,
    dict[str, Any],
    dict[str, Any],
    tuple[str, ...],
]:
    raw = _required(manifest, "evidence_artifacts", "manifest")
    _require(isinstance(raw, Mapping), "manifest.evidence_artifacts must be an object")
    _require(
        set(raw) == {"two_layer_replay", "vjp_directional_audit"},
        "manifest.evidence_artifacts must contain exactly replay and VJP audit bindings",
    )
    replay_reference = _evidence_reference(raw, "two_layer_replay")
    vjp_reference = _evidence_reference(raw, "vjp_directional_audit")
    replay_path, replay = _open_evidence_json(root, replay_reference)
    vjp_path, vjp = _open_evidence_json(root, vjp_reference)

    replay_schema = replay.get("schema")
    if replay_schema == PRE_GATE_REPLAY_SCHEMA:
        raise OracleContractError(
            "pre-Gate-A replay producer cannot authorize K=2 oracle evaluation"
        )
    _require(replay_schema == REPLAY_EVIDENCE_SCHEMA, "replay evidence schema differs")
    _require(replay.get("model_sha256") == model_sha256, "replay evidence model SHA differs")
    _require(replay.get("manifest_sha256") == trace_sha256, "replay evidence trace SHA differs")
    _require(
        replay.get("llama_cpp_commit") == llama_cpp_commit,
        "replay evidence llama.cpp commit differs",
    )
    _require(
        replay.get("x_down_activation_contract") == X_DOWN_ACTIVATION_CONTRACT,
        "replay evidence x_down activation contract differs",
    )
    _require(replay.get("input_authentication_passed") is True, "replay input authentication is not pass")
    _require(
        replay.get("instrumentation_equivalence_passed") is True,
        "replay evidence is not bound to passing instrumentation equivalence",
    )
    _require(replay.get("gate_a_replay_agreement_passed") is True, "replay evidence has not passed Gate A")
    _require(replay.get("model_reverified_after_replay") is True, "model was not reverified after replay")

    vjp_schema = vjp.get("schema")
    if vjp_schema in {
        PRE_GATE_VJP_TAPE_SCHEMA,
        PRE_GATE_VJP_HARNESS_SCHEMA,
        PRE_GATE_VJP_LEGACY_HARNESS_SCHEMA,
        PRE_GATE_MARGIN_VJP_SCHEMA,
        PRE_GATE_VJP_AUDIT_SCHEMA,
    }:
        raise OracleContractError(
            "pre-Gate-A VJP producer cannot authorize K=2 oracle evaluation"
        )
    _require(vjp_schema == VJP_EVIDENCE_SCHEMA, "VJP evidence schema differs")
    _require(vjp.get("status") == "pass", "VJP directional audit is not pass")
    _require(vjp.get("model_sha256") == model_sha256, "VJP evidence model SHA differs")
    _require(vjp.get("trace_sha256") == trace_sha256, "VJP evidence trace SHA differs")
    _require(
        vjp.get("replay_artifact_sha256") == replay_reference.payload_sha256,
        "VJP evidence is not bound to the opened replay artifact",
    )
    _require(
        vjp.get("q_boundary_contract") == Q_BOUNDARY_CONTRACT,
        "VJP evidence q boundary contract differs",
    )
    _require(
        vjp.get("q_selected_down_contract") == Q_SELECTED_DOWN_CONTRACT,
        "VJP evidence selected-down q contract differs",
    )
    _require(
        vjp.get("base_model_binding_sha256") == base_codec_binding_sha256,
        "VJP base-margin model binding differs",
    )
    _require(vjp.get("directional_audit_status") == "pass", "VJP directional checks are not pass")
    _require(data_class == CONTROLLED_DATA_CLASS, "only controlled evidence is evaluable")
    _require(
        replay.get("scientific_use_authorized") is False,
        "controlled replay evidence must not claim scientific authorization",
    )
    _require(
        vjp.get("scientific_use_authorized") is False,
        "controlled VJP evidence must not claim scientific authorization",
    )
    return replay_reference, vjp_reference, replay, vjp, (
        replay_reference.payload_file,
        vjp_reference.payload_file,
    )


def load_configuration(path: Path) -> OracleConfiguration:
    document = _read_json(Path(path))
    _require(document.get("schema") == CONFIG_SCHEMA, "unexpected K=2 oracle config schema")
    _require(tuple(document.get("layers", ())) == LAYERS, "K=2 oracle layers must be [38,39]")
    _require(document.get("evidence_grade") == "B1", "K=2 oracle evidence grade must be B1")
    _require(
        document.get("q_boundary_contract") == Q_BOUNDARY_CONTRACT,
        "K=2 oracle q boundary contract differs",
    )
    _require(
        document.get("q_selected_down_contract") == Q_SELECTED_DOWN_CONTRACT,
        "K=2 oracle selected-down q contract differs",
    )
    _require(
        document.get("x_down_activation_contract") == X_DOWN_ACTIVATION_CONTRACT,
        "K=2 oracle x_down activation contract differs",
    )
    _require(
        document.get("implementation_status") == IMPLEMENTATION_STATUS,
        "K=2 oracle implementation status differs",
    )
    _require(
        document.get("base_only_clearance") == BASE_ONLY_CLEARANCE_STATUS,
        "K=2 oracle base-only clearance contract differs",
    )
    _require(
        document.get("single_layer_traffic_dominance_evaluation")
        == TRAFFIC_DOMINANCE_STATUS,
        "K=2 oracle traffic-dominance evaluation contract differs",
    )
    _require(
        tuple(document.get("precision_stages", ()))
        == ("base_only_unavailable", "D4", "D6", "exact_directional_row"),
        "K=2 oracle precision stages differ",
    )
    counts = tuple(document.get("competitor_counts", ()))
    _require(counts == COMPETITOR_COUNTS, "competitor counts must be [2,8,32,128]")
    gate = _required(document, "gate", "configuration")
    _require(isinstance(gate, Mapping), "configuration.gate must be an object")
    thresholds = GateThresholds(
        candidate_agreement_min=_probability(
            _required(gate, "candidate_agreement_min", "configuration.gate"),
            "gate.candidate_agreement_min",
        ),
        reconstruction_failures_max=_integer(
            _required(gate, "reconstruction_failures_max", "configuration.gate"),
            "gate.reconstruction_failures_max",
        ),
        median_proof_to_six_bit_max=_finite(
            _required(gate, "median_proof_to_six_bit_max", "configuration.gate"),
            "gate.median_proof_to_six_bit_max",
        ),
        p95_proof_to_q8_max=_finite(
            _required(gate, "p95_proof_to_q8_max", "configuration.gate"),
            "gate.p95_proof_to_q8_max",
        ),
        d4_or_d6_correct_clearance_min=_probability(
            _required(gate, "d4_or_d6_correct_clearance_min", "configuration.gate"),
            "gate.d4_or_d6_correct_clearance_min",
        ),
        max_unexplained_single_layer_traffic_fraction=_probability(
            _required(
                gate,
                "max_unexplained_single_layer_traffic_fraction",
                "configuration.gate",
            ),
            "gate.max_unexplained_single_layer_traffic_fraction",
        ),
    )
    _require(
        thresholds == GateThresholds(0.90, 0, 0.75, 1.00, 0.80, 0.90),
        "K=2 oracle gate thresholds differ from the frozen declared gate",
    )
    return OracleConfiguration(counts, thresholds)


def _geometry(document: Mapping[str, Any], data_class: str) -> OracleGeometry:
    raw = _required(document, "geometry", "manifest")
    _require(isinstance(raw, Mapping), "manifest.geometry must be an object")
    geometry = OracleGeometry(
        output_width=_integer(_required(raw, "output_width", "manifest.geometry"), "geometry.output_width", minimum=1),
        down_width=_integer(_required(raw, "down_width", "manifest.geometry"), "geometry.down_width", minimum=1),
        selected_experts=_integer(
            _required(raw, "selected_experts", "manifest.geometry"),
            "geometry.selected_experts",
            minimum=1,
        ),
        experts_per_layer=_integer(
            _required(raw, "experts_per_layer", "manifest.geometry"),
            "geometry.experts_per_layer",
            minimum=1,
        ),
        vocabulary_rows=_integer(
            _required(raw, "vocabulary_rows", "manifest.geometry"),
            "geometry.vocabulary_rows",
            minimum=1,
        ),
    )
    if data_class == GENUINE_DATA_CLASS:
        _require(
            geometry
            == OracleGeometry(
                GENUINE_OUTPUT_WIDTH,
                GENUINE_DOWN_WIDTH,
                GENUINE_SELECTED_EXPERTS,
                GENUINE_EXPERTS_PER_LAYER,
                VOCABULARY_ROWS,
            ),
            "genuine oracle geometry differs from authenticated Qwen geometry",
        )
    return geometry


def expected_traffic_baselines(geometry: OracleGeometry) -> TrafficBaselines:
    weights_per_expert = geometry.output_width * geometry.down_width
    weights_per_layer = geometry.selected_experts * weights_per_expert
    six_bit = math.ceil(weights_per_layer * 6 / 8) + geometry.selected_experts * 8
    q8_blocks_per_expert = math.ceil(weights_per_expert / 32)
    q8 = weights_per_layer + geometry.selected_experts * q8_blocks_per_expert * 2
    return TrafficBaselines(six_bit, q8, 2 * six_bit, 2 * q8)


def _baselines(document: Mapping[str, Any], geometry: OracleGeometry, data_class: str) -> TrafficBaselines:
    raw = _required(document, "traffic_baselines", "manifest")
    _require(isinstance(raw, Mapping), "manifest.traffic_baselines must be an object")
    _require(raw.get("verification_status") == "pass", "traffic baselines are not verified")
    observed = TrafficBaselines(
        six_bit_per_layer=_integer(
            _required(raw, "six_bit_per_layer", "manifest.traffic_baselines"),
            "traffic_baselines.six_bit_per_layer",
            minimum=1,
        ),
        q8_per_layer=_integer(
            _required(raw, "q8_per_layer", "manifest.traffic_baselines"),
            "traffic_baselines.q8_per_layer",
            minimum=1,
        ),
        six_bit_two_layer=_integer(
            _required(raw, "six_bit_two_layer", "manifest.traffic_baselines"),
            "traffic_baselines.six_bit_two_layer",
            minimum=1,
        ),
        q8_two_layer=_integer(
            _required(raw, "q8_two_layer", "manifest.traffic_baselines"),
            "traffic_baselines.q8_two_layer",
            minimum=1,
        ),
    )
    expected = expected_traffic_baselines(geometry)
    _require(observed == expected, "declared six-bit/Q8 baselines fail geometry verification")
    if data_class == GENUINE_DATA_CLASS:
        _require(
            observed.six_bit_per_layer == EXPECTED_SIX_BIT_PER_LAYER
            and observed.q8_per_layer == EXPECTED_Q8_PER_LAYER,
            "genuine down-only traffic baselines differ from authenticated values",
        )
    return observed


def _load_npz_record(
    corpus: OracleCorpus,
    reference: RecordReference,
) -> OracleRecord:
    path = _safe_child(corpus.root, reference.payload_file)
    if sha256_file(path) != reference.payload_sha256:
        raise InputAuthenticationError(f"record payload SHA-256 differs: {reference.payload_file}")
    try:
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != RECORD_ARRAYS:
                missing = sorted(RECORD_ARRAYS - set(archive.files))
                extra = sorted(set(archive.files) - RECORD_ARRAYS)
                raise MissingGenuineInputError(
                    f"record arrays differ; missing={missing}, extra={extra}"
                )
            raw = {name: np.asarray(archive[name]) for name in archive.files}
    except (OSError, ValueError) as exc:
        if isinstance(exc, MissingGenuineInputError):
            raise
        raise InputAuthenticationError(f"cannot load record payload {path}: {exc}") from exc
    _require(set(reference.array_sha256) == RECORD_ARRAYS, "record array hash declaration differs")
    for name, array in raw.items():
        if array_sha256(array) != str(reference.array_sha256[name]).lower():
            raise InputAuthenticationError(f"record array SHA-256 differs: {name}")

    # Validate the archive's original storage types before any promotion.  A
    # caller must not be able to smuggle a lower-precision q/weight payload
    # through an eager ``dtype=float64`` conversion.
    expected_dtypes = {
        "competitor_ids": np.dtype("int32"),
        "base_margins": np.dtype("float64"),
        **{
            f"layer{layer}_{name}": dtype
            for layer in LAYERS
            for name, dtype in (
                ("expert_ids", np.dtype("int32")),
                ("routing_weights", np.dtype("float64")),
                ("x_down", np.dtype("float32")),
                ("q_moe_aggregate", np.dtype("float64")),
                ("q_selected_down_output", np.dtype("float64")),
            )
        },
    }
    for name, expected_dtype in expected_dtypes.items():
        _require(
            raw[name].dtype == expected_dtype,
            f"record array {name} original dtype must be {expected_dtype.name}",
        )

    geometry = corpus.geometry
    competitors = np.asarray(raw["competitor_ids"], dtype=np.int64)
    base_margins = np.asarray(raw["base_margins"], dtype=np.float64)
    _require(competitors.shape == (128,), "competitor_ids must have shape [128]")
    _require(base_margins.shape == (128,), "base_margins must have shape [128]")
    _require(np.all(np.isfinite(base_margins)), "base margins must be finite")
    _require(len(set(map(int, competitors))) == 128, "competitor IDs must be unique")
    _require(
        np.all((competitors >= 0) & (competitors < geometry.vocabulary_rows)),
        "competitor ID is outside the vocabulary",
    )
    _require(reference.candidate_id not in set(map(int, competitors)), "candidate occurs in competitor IDs")

    expert_ids: dict[int, np.ndarray] = {}
    routing_weights: dict[int, np.ndarray] = {}
    x_down: dict[int, np.ndarray] = {}
    q_moe_aggregate: dict[int, np.ndarray] = {}
    q_selected_down_output: dict[int, np.ndarray] = {}
    for layer in LAYERS:
        experts = np.asarray(raw[f"layer{layer}_expert_ids"], dtype=np.int64)
        weights = np.asarray(raw[f"layer{layer}_routing_weights"], dtype=np.float64)
        activations = np.asarray(raw[f"layer{layer}_x_down"], dtype=np.float64)
        aggregate_adjoints = np.asarray(
            raw[f"layer{layer}_q_moe_aggregate"], dtype=np.float64
        )
        selected_adjoints = np.asarray(
            raw[f"layer{layer}_q_selected_down_output"], dtype=np.float64
        )
        _require(experts.shape == (geometry.selected_experts,), f"layer {layer} route shape differs")
        _require(weights.shape == experts.shape, f"layer {layer} routing-weight shape differs")
        _require(
            activations.shape == (geometry.selected_experts, geometry.down_width),
            f"layer {layer} x_down shape differs",
        )
        _require(
            aggregate_adjoints.shape == (128, geometry.output_width),
            f"layer {layer} aggregate nominal q shape differs",
        )
        _require(
            selected_adjoints.shape
            == (128, geometry.selected_experts, geometry.output_width),
            f"layer {layer} selected-down nominal q shape differs",
        )
        _require(len(set(map(int, experts))) == geometry.selected_experts, f"layer {layer} route duplicates")
        _require(
            np.all((experts >= 0) & (experts < geometry.experts_per_layer)),
            f"layer {layer} expert is outside geometry",
        )
        _require(np.all(np.isfinite(weights)) and np.all(weights >= 0.0), f"layer {layer} weights invalid")
        _require(abs(float(np.sum(weights)) - 1.0) <= 1e-5, f"layer {layer} weights do not sum to one")
        _require(np.all(np.isfinite(activations)), f"layer {layer} x_down is nonfinite")
        _require(
            np.all(np.isfinite(aggregate_adjoints)),
            f"layer {layer} aggregate q is nonfinite",
        )
        _require(
            np.all(np.isfinite(selected_adjoints)),
            f"layer {layer} selected-down q is nonfinite",
        )
        expected_selected = np.multiply(
            raw[f"layer{layer}_q_moe_aggregate"][:, None, :],
            raw[f"layer{layer}_routing_weights"][None, :, None],
            dtype=np.float64,
        )
        _require(
            array_sha256(raw[f"layer{layer}_q_selected_down_output"])
            == array_sha256(expected_selected),
            f"layer {layer} q_selected_down_output != route_weight * q_moe_aggregate bit-exact",
        )
        expert_ids[layer] = experts
        routing_weights[layer] = weights
        x_down[layer] = activations
        q_moe_aggregate[layer] = aggregate_adjoints
        q_selected_down_output[layer] = selected_adjoints
    return OracleRecord(
        reference,
        competitors,
        base_margins,
        expert_ids,
        routing_weights,
        x_down,
        q_moe_aggregate,
        q_selected_down_output,
    )


def _load_residual(corpus: OracleCorpus, reference: ResidualReference) -> np.ndarray:
    path = _safe_child(corpus.root, reference.payload_file)
    if sha256_file(path) != reference.payload_sha256:
        raise InputAuthenticationError(f"residual payload SHA-256 differs: {reference.payload_file}")
    try:
        residual = np.load(path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise InputAuthenticationError(f"cannot load residual {path}: {exc}") from exc
    _require(
        residual.shape == (corpus.geometry.output_width, corpus.geometry.down_width),
        f"residual shape differs for layer {reference.layer} expert {reference.expert}",
    )
    _require(residual.dtype in (np.dtype("float32"), np.dtype("float64")), "residual dtype must be F32/F64")
    _require(np.all(np.isfinite(residual)), "residual contains nonfinite values")
    if array_sha256(residual) != reference.array_sha256:
        raise InputAuthenticationError(
            f"residual array SHA-256 differs for layer {reference.layer} expert {reference.expert}"
        )
    return residual


def _load_projection_payload(
    corpus: OracleCorpus,
    *,
    payload_file: str,
    payload_sha256: str,
    array_sha256_expected: str,
    role: str,
) -> np.ndarray:
    path = _safe_child(corpus.root, payload_file)
    if sha256_file(path) != payload_sha256:
        raise InputAuthenticationError(f"{role} payload SHA-256 differs: {payload_file}")
    try:
        projection = np.load(path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise InputAuthenticationError(f"cannot load {role} {path}: {exc}") from exc
    _require(
        projection.shape == (corpus.geometry.output_width, corpus.geometry.down_width),
        f"{role} shape differs",
    )
    _require(
        projection.dtype in (np.dtype("float32"), np.dtype("float64")),
        f"{role} dtype must be F32/F64",
    )
    _require(np.all(np.isfinite(projection)), f"{role} contains nonfinite values")
    if array_sha256(projection) != array_sha256_expected:
        raise InputAuthenticationError(f"{role} array SHA-256 differs")
    return projection


def _authenticate_selected_reconstruction(
    corpus: OracleCorpus, reference: ResidualReference
) -> tuple[str, str, str]:
    _require(
        reference.reconstruction_contract == RECONSTRUCTION_CONTRACT,
        "selected residual reconstruction contract differs",
    )
    _require(
        reference.source_model_sha256 == corpus.model_sha256,
        "selected authoritative projection source model SHA differs",
    )
    _require(
        reference.base_codec_binding_sha256 == corpus.base_codec_binding_sha256,
        "selected projection base-codec binding differs",
    )
    residual = _load_residual(corpus, reference)
    authoritative = _load_projection_payload(
        corpus,
        payload_file=reference.authoritative_projection_file,
        payload_sha256=reference.authoritative_projection_payload_sha256,
        array_sha256_expected=reference.authoritative_projection_array_sha256,
        role="authoritative selected down projection",
    )
    base = _load_projection_payload(
        corpus,
        payload_file=reference.base_projection_file,
        payload_sha256=reference.base_projection_payload_sha256,
        array_sha256_expected=reference.base_projection_array_sha256,
        role="base selected down projection",
    )
    _require(
        residual.dtype == authoritative.dtype == base.dtype,
        "base, residual, and authoritative projections must have the same dtype",
    )
    _require(
        corpus.data_class == CONTROLLED_DATA_CLASS
        and corpus.base_codec == controlled_base_codec(),
        "selected projection evaluation requires the deterministic controlled codec",
    )
    _require(
        authoritative.dtype == np.dtype("float32"),
        "controlled authoritative projection dtype must be float32",
    )
    expected_base = np.zeros_like(authoritative)
    expected_residual = np.subtract(
        authoritative, expected_base, dtype=authoritative.dtype
    )
    if (
        np.ascontiguousarray(base).tobytes(order="C")
        != np.ascontiguousarray(expected_base).tobytes(order="C")
    ):
        raise OracleContractError(
            "deterministic controlled base derivation failed: base is not all positive zero"
        )
    if (
        np.ascontiguousarray(residual).tobytes(order="C")
        != np.ascontiguousarray(expected_residual).tobytes(order="C")
    ):
        raise OracleContractError(
            "deterministic controlled residual derivation failed"
        )
    reconstructed = np.add(base, residual, dtype=base.dtype)
    _require(np.all(np.isfinite(reconstructed)), "selected projection reconstruction is nonfinite")
    expected_bytes = np.ascontiguousarray(authoritative).tobytes(order="C")
    observed_bytes = np.ascontiguousarray(reconstructed).tobytes(order="C")
    if observed_bytes != expected_bytes:
        byte_width = authoritative.dtype.itemsize
        observed_words = np.frombuffer(observed_bytes, dtype=f"V{byte_width}")
        expected_words = np.frombuffer(expected_bytes, dtype=f"V{byte_width}")
        mismatches = int(np.count_nonzero(observed_words != expected_words))
        raise OracleContractError(
            "selected authoritative projection reconstruction failed: "
            f"layer={reference.layer} expert={reference.expert} mismatches={mismatches}"
        )
    del residual, authoritative, base, expected_base, expected_residual, reconstructed
    return (
        reference.payload_file,
        reference.authoritative_projection_file,
        reference.base_projection_file,
    )


def load_authenticated_corpus(
    manifest_path: Path,
    *,
    expected_manifest_sha256: str,
    allow_controlled_test: bool = False,
) -> OracleCorpus:
    """Authenticate metadata, records and only route-selected residual files."""

    path = Path(manifest_path)
    if not path.is_file():
        raise MissingGenuineInputError(f"oracle input manifest is absent: {path}")
    if not _valid_sha(expected_manifest_sha256):
        raise InputAuthenticationError("expected oracle manifest SHA-256 is malformed")
    observed_manifest_sha = sha256_file(path)
    if observed_manifest_sha != expected_manifest_sha256.lower():
        raise InputAuthenticationError("oracle input manifest SHA-256 differs")
    manifest = _read_json(path)
    reject_target_fields(manifest)
    _require(manifest.get("schema") == INPUT_SCHEMA, "unexpected oracle input schema")
    data_class = _required(manifest, "data_class", "manifest")
    _require(data_class in {GENUINE_DATA_CLASS, CONTROLLED_DATA_CLASS}, "unknown oracle data_class")
    if data_class == CONTROLLED_DATA_CLASS and not allow_controlled_test:
        raise OracleContractError("controlled fixtures require allow_controlled_test=True")
    _require(
        manifest.get("authentication_contract") == AUTHENTICATION_CONTRACT,
        "manifest authentication contract differs",
    )
    _require(
        manifest.get("q_boundary_contract") == Q_BOUNDARY_CONTRACT,
        "manifest q boundary contract differs",
    )
    _require(
        manifest.get("q_selected_down_contract") == Q_SELECTED_DOWN_CONTRACT,
        "manifest selected-down q contract differs",
    )
    _require(
        manifest.get("x_down_activation_contract") == X_DOWN_ACTIVATION_CONTRACT,
        "manifest x_down activation contract differs",
    )
    _require(
        manifest.get("implementation_status") == IMPLEMENTATION_STATUS,
        "manifest implementation status differs",
    )
    _require(manifest.get("heldout_opened") is False, "held-out oracle inputs are not authorized")
    _require(manifest.get("competitor_order_contract") == "descending_shadow_logit_excluding_shadow_candidate", "competitor order contract differs")
    _require(tuple(manifest.get("competitor_counts", ())) == COMPETITOR_COUNTS, "manifest competitor counts differ")
    _require(manifest.get("complete_vocabulary_status") == "top_k_only_not_token_certificate", "oracle must be labelled top-K-only")
    split = _required(manifest, "split", "manifest")
    _require(isinstance(split, str) and bool(split.strip()), "oracle split is invalid")
    normalized_split = _normalise_key(split)
    _require(
        "heldout" not in normalized_split
        and "held_out" not in normalized_split
        and normalized_split != "test",
        "oracle split is held out or test",
    )
    run_id = _required(manifest, "run_id", "manifest")
    _require(
        isinstance(run_id, str)
        and bool(re.fullmatch(r"[A-Za-z0-9._-]+", run_id)),
        "manifest.run_id is invalid",
    )
    source_parent_commit = _commit(
        _required(manifest, "source_parent_commit", "manifest"),
        "manifest.source_parent_commit",
    )
    source_experiment_head = _commit(
        _required(manifest, "source_experiment_head", "manifest"),
        "manifest.source_experiment_head",
    )
    new_experiment_head = _commit(
        _required(manifest, "new_experiment_head", "manifest"),
        "manifest.new_experiment_head",
    )
    llama_cpp_commit = _commit(
        _required(manifest, "llama_cpp_commit", "manifest"),
        "manifest.llama_cpp_commit",
    )
    for field in ("model_sha256", "trace_sha256", "vjp_sha256"):
        _require(_valid_sha(_required(manifest, field, "manifest")), f"manifest.{field} is malformed")

    raw_base_codec = _required(manifest, "base_codec", "manifest")
    _require(isinstance(raw_base_codec, Mapping), "manifest.base_codec must be an object")
    base_codec = dict(raw_base_codec)
    base_codec_binding_sha256 = _required(
        manifest, "base_codec_binding_sha256", "manifest"
    )
    _require(
        _valid_sha(base_codec_binding_sha256),
        "manifest.base_codec_binding_sha256 is malformed",
    )
    _require(
        canonical_sha256(base_codec) == str(base_codec_binding_sha256).lower(),
        "manifest base-codec canonical binding differs",
    )

    if data_class == GENUINE_DATA_CLASS:
        _require(
            source_parent_commit == EXPECTED_SOURCE_PARENT_COMMIT,
            "genuine source_parent_commit differs from pinned parent checkpoint",
        )
        _require(
            source_experiment_head == EXPECTED_SOURCE_EXPERIMENT_HEAD,
            "genuine source_experiment_head differs from pinned multilayer head",
        )
        _require(
            str(manifest["model_sha256"]).lower() == EXPECTED_MODEL_SHA256,
            "genuine model SHA-256 differs from the authoritative pinned model",
        )
        _require(
            llama_cpp_commit == EXPECTED_LLAMA_CPP_COMMIT,
            "genuine llama.cpp commit differs from the pinned trace backend",
        )
        raise GenuineOracleBlocked(
            "genuine K=2 evaluation is hard-blocked before records, projections, "
            "or traffic are opened: no authenticated genuine builder/factory proof token exists"
        )

    _require(
        base_codec == controlled_base_codec(),
        "controlled fixture base codec differs from the deterministic codec",
    )

    geometry = _geometry(manifest, str(data_class))
    baselines = _baselines(manifest, geometry, str(data_class))
    root = path.resolve().parent
    replay_evidence, vjp_evidence, replay_document, vjp_document, evidence_files = _authenticate_evidence_artifacts(
        root,
        manifest,
        data_class=str(data_class),
        model_sha256=str(manifest["model_sha256"]).lower(),
        trace_sha256=str(manifest["trace_sha256"]).lower(),
        llama_cpp_commit=llama_cpp_commit,
        base_codec_binding_sha256=str(base_codec_binding_sha256).lower(),
    )
    _require(
        str(manifest["vjp_sha256"]).lower() == vjp_evidence.payload_sha256,
        "manifest.vjp_sha256 is not the opened VJP evidence artifact SHA-256",
    )
    raw_records = _required(manifest, "records", "manifest")
    if not isinstance(raw_records, list) or not raw_records:
        raise MissingGenuineInputError("manifest.records is absent or empty")
    records: list[RecordReference] = []
    identities: set[tuple[str, int]] = set()
    for index, raw in enumerate(raw_records):
        context = f"manifest.records[{index}]"
        _require(isinstance(raw, Mapping), f"{context} must be an object")
        _require(
            _required(raw, "q_boundary_contract", context) == Q_BOUNDARY_CONTRACT,
            f"{context}.q_boundary_contract differs",
        )
        _require(
            _required(raw, "q_selected_down_contract", context)
            == Q_SELECTED_DOWN_CONTRACT,
            f"{context}.q_selected_down_contract differs",
        )
        _require(
            _required(raw, "x_down_activation_contract", context)
            == X_DOWN_ACTIVATION_CONTRACT,
            f"{context}.x_down_activation_contract differs",
        )
        _require(
            _required(raw, "base_model_binding_sha256", context)
            == str(base_codec_binding_sha256).lower(),
            f"{context}.base_model_binding_sha256 differs",
        )
        sequence = _required(raw, "sequence", context)
        _require(isinstance(sequence, str) and sequence, f"{context}.sequence is invalid")
        position = _integer(_required(raw, "token_position", context), f"{context}.token_position")
        identity = (sequence, position)
        _require(identity not in identities, f"duplicate oracle record {identity}")
        identities.add(identity)
        candidate = _integer(_required(raw, "candidate_id", context), f"{context}.candidate_id")
        shadow = _integer(_required(raw, "shadow_candidate_id", context), f"{context}.shadow_candidate_id")
        authoritative = _integer(
            _required(raw, "authoritative_candidate_id", context),
            f"{context}.authoritative_candidate_id",
        )
        _require(candidate == shadow, "proof-path candidate must equal shadow candidate")
        _require(max(candidate, authoritative) < geometry.vocabulary_rows, "candidate is outside vocabulary")
        payload_sha = _required(raw, "payload_sha256", context)
        _require(_valid_sha(payload_sha), f"{context}.payload_sha256 is malformed")
        array_hashes = _required(raw, "array_sha256", context)
        _require(isinstance(array_hashes, Mapping), f"{context}.array_sha256 must be an object")
        _require(set(array_hashes) == RECORD_ARRAYS, f"{context}.array_sha256 keys differ")
        _require(
            all(_valid_sha(value) for value in array_hashes.values()),
            f"{context}.array_sha256 contains a malformed hash",
        )
        records.append(
            RecordReference(
                sequence,
                position,
                candidate,
                shadow,
                authoritative,
                str(_required(raw, "payload_file", context)),
                str(payload_sha).lower(),
                {str(key): str(value).lower() for key, value in array_hashes.items()},
            )
        )

    expected_record_identities = {
        f"{reference.sequence}|{reference.token_position}": {
            "candidate_id": reference.candidate_id,
            "shadow_candidate_id": reference.shadow_candidate_id,
            "authoritative_candidate_id": reference.authoritative_candidate_id,
        }
        for reference in records
    }
    _require(
        replay_document.get("record_identity") == expected_record_identities,
        "replay evidence does not bind candidate/shadow/authoritative record identities",
    )
    _require(
        vjp_document.get("record_identity") == expected_record_identities,
        "VJP evidence does not bind candidate/shadow/authoritative record identities",
    )
    replay_hash_inventory = _required(
        replay_document, "record_exact_input_array_sha256", "replay evidence"
    )
    _require(
        isinstance(replay_hash_inventory, Mapping),
        "replay evidence record_exact_input_array_sha256 must be an object",
    )
    expected_replay_hashes = {
        f"{reference.sequence}|{reference.token_position}": {
            f"layer{layer}_{name}": reference.array_sha256[f"layer{layer}_{name}"]
            for layer in LAYERS
            for name in ("expert_ids", "routing_weights", "x_down")
        }
        for reference in records
    }
    _require(
        replay_hash_inventory == expected_replay_hashes,
        "replay evidence does not bind every record/layer exact input array hash",
    )
    vjp_hash_inventory = _required(
        vjp_document, "record_oracle_array_sha256", "VJP evidence"
    )
    _require(
        isinstance(vjp_hash_inventory, Mapping),
        "VJP evidence record_oracle_array_sha256 must be an object",
    )
    expected_vjp_hashes = {
        f"{reference.sequence}|{reference.token_position}": {
            "competitor_ids": reference.array_sha256["competitor_ids"],
            "base_margins": reference.array_sha256["base_margins"],
            **{
                f"layer{layer}_{name}": reference.array_sha256[
                    f"layer{layer}_{name}"
                ]
                for layer in LAYERS
                for name in ("q_moe_aggregate", "q_selected_down_output")
            },
        }
        for reference in records
    }
    _require(
        vjp_hash_inventory == expected_vjp_hashes,
        "VJP evidence does not bind every record oracle/q array hash",
    )

    raw_residuals = _required(manifest, "residuals", "manifest")
    _require(isinstance(raw_residuals, list) and raw_residuals, "manifest.residuals must be non-empty")
    residuals: dict[tuple[int, int], ResidualReference] = {}
    for index, raw in enumerate(raw_residuals):
        context = f"manifest.residuals[{index}]"
        _require(isinstance(raw, Mapping), f"{context} must be an object")
        layer = _integer(_required(raw, "layer", context), f"{context}.layer")
        expert = _integer(_required(raw, "expert", context), f"{context}.expert")
        _require(layer in LAYERS, f"{context}.layer is outside K=2")
        _require(expert < geometry.experts_per_layer, f"{context}.expert is outside geometry")
        _require(raw.get("projection") == "down", f"{context}.projection must be down")
        key = (layer, expert)
        _require(key not in residuals, f"duplicate residual declaration {key}")
        for sha_field in (
            "payload_sha256",
            "array_sha256",
            "authoritative_projection_payload_sha256",
            "authoritative_projection_array_sha256",
            "base_projection_payload_sha256",
            "base_projection_array_sha256",
            "source_gguf_tensor_sha256",
            "source_model_sha256",
        ):
            _require(_valid_sha(_required(raw, sha_field, context)), f"{context}.{sha_field} is malformed")
        _require(
            str(raw["source_model_sha256"]).lower()
            == str(manifest["model_sha256"]).lower(),
            f"{context}.source_model_sha256 differs from manifest model",
        )
        reconstruction_contract = _required(raw, "reconstruction_contract", context)
        _require(
            reconstruction_contract == RECONSTRUCTION_CONTRACT,
            f"{context}.reconstruction_contract differs",
        )
        residual_base_binding = _required(
            raw, "base_codec_binding_sha256", context
        )
        _require(
            residual_base_binding == str(base_codec_binding_sha256).lower(),
            f"{context}.base_codec_binding_sha256 differs",
        )
        residuals[key] = ResidualReference(
            layer,
            expert,
            str(_required(raw, "payload_file", context)),
            str(raw["payload_sha256"]).lower(),
            str(raw["array_sha256"]).lower(),
            str(_required(raw, "authoritative_projection_file", context)),
            str(raw["authoritative_projection_payload_sha256"]).lower(),
            str(raw["authoritative_projection_array_sha256"]).lower(),
            str(_required(raw, "base_projection_file", context)),
            str(raw["base_projection_payload_sha256"]).lower(),
            str(raw["base_projection_array_sha256"]).lower(),
            str(raw["source_gguf_tensor_sha256"]).lower(),
            str(raw["source_model_sha256"]).lower(),
            str(reconstruction_contract),
            str(residual_base_binding).lower(),
        )

    immutable_residuals = MappingProxyType(dict(residuals))
    provisional = OracleCorpus(
        manifest_path=path.resolve(),
        manifest_sha256=observed_manifest_sha,
        root=root,
        data_class=str(data_class),
        run_id=str(run_id),
        source_parent_commit=source_parent_commit,
        source_experiment_head=source_experiment_head,
        new_experiment_head=new_experiment_head,
        model_sha256=str(manifest["model_sha256"]).lower(),
        trace_sha256=str(manifest["trace_sha256"]).lower(),
        replay_sha256=replay_evidence.payload_sha256,
        vjp_sha256=vjp_evidence.payload_sha256,
        base_codec_binding_sha256=str(base_codec_binding_sha256).lower(),
        base_codec=base_codec,
        split=str(split),
        geometry=geometry,
        baselines=baselines,
        records=tuple(records),
        residuals=immutable_residuals,
        selected_residual_files_authenticated=(),
        selected_projection_files_authenticated=(),
        evidence_files_authenticated=evidence_files,
    )
    selected: set[tuple[int, int]] = set()
    for reference in records:
        record = _load_npz_record(provisional, reference)
        for layer in LAYERS:
            selected.update((layer, int(expert)) for expert in record.expert_ids[layer])
    opened_residuals: list[str] = []
    opened_projections: list[str] = []
    for key in sorted(selected):
        if key not in residuals:
            raise MissingGenuineInputError(f"selected residual is absent: layer={key[0]} expert={key[1]}")
        residual_file, authoritative_file, base_file = _authenticate_selected_reconstruction(
            provisional, residuals[key]
        )
        opened_residuals.append(residual_file)
        opened_projections.extend((authoritative_file, base_file))
    return OracleCorpus(
        manifest_path=provisional.manifest_path,
        manifest_sha256=provisional.manifest_sha256,
        root=provisional.root,
        data_class=provisional.data_class,
        run_id=provisional.run_id,
        source_parent_commit=provisional.source_parent_commit,
        source_experiment_head=provisional.source_experiment_head,
        new_experiment_head=provisional.new_experiment_head,
        model_sha256=provisional.model_sha256,
        trace_sha256=provisional.trace_sha256,
        replay_sha256=provisional.replay_sha256,
        vjp_sha256=provisional.vjp_sha256,
        base_codec_binding_sha256=provisional.base_codec_binding_sha256,
        base_codec=provisional.base_codec,
        split=provisional.split,
        geometry=provisional.geometry,
        baselines=provisional.baselines,
        records=provisional.records,
        residuals=provisional.residuals,
        selected_residual_files_authenticated=tuple(opened_residuals),
        selected_projection_files_authenticated=tuple(opened_projections),
        evidence_files_authenticated=provisional.evidence_files_authenticated,
    )


def _down(value: np.ndarray | float) -> np.ndarray:
    return np.nextafter(np.asarray(value, dtype=np.float64), -np.inf)


def _up(value: np.ndarray | float) -> np.ndarray:
    return np.nextafter(np.asarray(value, dtype=np.float64), np.inf)


def _stage_payload_bytes(stage: str, width: int) -> int:
    if stage == "D4":
        return math.ceil(width * 4 / 8) + 8
    if stage == "D6":
        return math.ceil(width * 6 / 8) + 8
    if stage == "exact_directional_row":
        return width * 16
    raise OracleContractError(f"unknown directional stage {stage}")


def build_directional_stages(exact_d: np.ndarray) -> Mapping[str, DirectionalStage]:
    """Construct nested signed D4/D6/exact coefficient intervals row-wise."""

    exact = np.asarray(exact_d, dtype=np.float64)
    _require(exact.ndim == 2 and exact.shape[1] > 0, "directional rows must be a matrix")
    _require(np.all(np.isfinite(exact)), "directional rows contain nonfinite values")
    output: dict[str, DirectionalStage] = {}
    parent: DirectionalStage | None = None
    for name, bits in (("D4", 4), ("D6", 6)):
        qmax = (1 << (bits - 1)) - 1
        maximum = np.max(np.abs(exact), axis=1)
        scale = np.where(maximum == 0.0, 0.0, _up(maximum / qmax))
        with np.errstate(divide="ignore", invalid="ignore"):
            codes = np.where(
                scale[:, None] == 0.0,
                0.0,
                np.clip(np.rint(exact / scale[:, None]), -qmax, qmax),
            )
        centre = codes * scale[:, None]
        # A decoded signed code is enclosed by half a quantization step.  The
        # exact distance is consulted only to audit floating-point decoding;
        # it is not used to tighten the transmitted interval.
        decoded_distance = np.abs(centre - exact)
        generic_radius = np.where(scale == 0.0, 0.0, _up(scale * 0.5))
        if np.any(decoded_distance > generic_radius[:, None]):
            raise OracleContainmentError(f"{name} half-step coefficient bound failed")
        lower = np.where(
            generic_radius[:, None] == 0.0,
            centre,
            _down(centre - generic_radius[:, None]),
        )
        upper = np.where(
            generic_radius[:, None] == 0.0,
            centre,
            _up(centre + generic_radius[:, None]),
        )
        if parent is not None:
            lower = np.maximum(lower, parent.lower)
            upper = np.minimum(upper, parent.upper)
        if np.any(lower > exact) or np.any(upper < exact) or np.any(lower > upper):
            raise OracleContainmentError(f"{name} failed directional-row containment")
        centre = np.minimum(np.maximum(centre, lower), upper)
        stage = DirectionalStage(
            name,
            centre,
            lower,
            upper,
            _stage_payload_bytes(name, exact.shape[1]),
        )
        output[name] = stage
        parent = stage
    exact_lower = np.where(exact == 0.0, 0.0, _down(exact))
    exact_upper = np.where(exact == 0.0, 0.0, _up(exact))
    exact_lower = np.maximum(exact_lower, parent.lower)
    exact_upper = np.minimum(exact_upper, parent.upper)
    if np.any(exact_lower > exact) or np.any(exact_upper < exact):
        raise OracleContainmentError("exact directional rows lost coefficient containment")
    output["exact_directional_row"] = DirectionalStage(
        "exact_directional_row",
        exact.copy(),
        exact_lower,
        exact_upper,
        _stage_payload_bytes("exact_directional_row", exact.shape[1]),
    )
    return output


def _interval_dot_rows(lower: np.ndarray, upper: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _require(lower.shape == upper.shape and lower.ndim == 2, "coefficient interval shape differs")
    _require(x.shape == (lower.shape[1],), "activation width differs")
    lows = np.zeros(lower.shape[0], dtype=np.float64)
    highs = np.zeros(lower.shape[0], dtype=np.float64)
    for column, scalar_raw in enumerate(x):
        scalar = float(scalar_raw)
        if scalar >= 0.0:
            term_low = lower[:, column] * scalar
            term_high = upper[:, column] * scalar
        else:
            term_low = upper[:, column] * scalar
            term_high = lower[:, column] * scalar
        term_low = np.where(term_low == 0.0, 0.0, _down(term_low))
        term_high = np.where(term_high == 0.0, 0.0, _up(term_high))
        lows = np.where((lows == 0.0) & (term_low == 0.0), 0.0, _down(lows + term_low))
        highs = np.where((highs == 0.0) & (term_high == 0.0), 0.0, _up(highs + term_high))
    return lows, highs


def _scale_interval(lower: np.ndarray, upper: np.ndarray, weight: float) -> tuple[np.ndarray, np.ndarray]:
    _require(weight >= 0.0 and math.isfinite(weight), "routing weight is invalid")
    if weight == 0.0:
        return np.zeros_like(lower), np.zeros_like(upper)
    return _down(lower * weight), _up(upper * weight)


def _add_interval(
    first: tuple[np.ndarray, np.ndarray], second: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    return _down(first[0] + second[0]), _up(first[1] + second[1])


def _point_interval(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    value = np.asarray(values, dtype=np.float64)
    return (
        np.where(value == 0.0, 0.0, _down(value)),
        np.where(value == 0.0, 0.0, _up(value)),
    )


def _row_identity(corpus: OracleCorpus, record: OracleRecord) -> dict[str, Any]:
    return {
        "run_id": corpus.run_id,
        "source_parent_commit": corpus.source_parent_commit,
        "source_experiment_head": corpus.source_experiment_head,
        "new_experiment_head": corpus.new_experiment_head,
        "model_sha256": corpus.model_sha256,
        "trace_sha256": corpus.trace_sha256,
        "replay_sha256": corpus.replay_sha256,
        "vjp_sha256": corpus.vjp_sha256,
        "q_boundary_contract": Q_BOUNDARY_CONTRACT,
        "q_selected_down_contract": Q_SELECTED_DOWN_CONTRACT,
        "x_down_activation_contract": X_DOWN_ACTIVATION_CONTRACT,
        "base_model_binding_sha256": corpus.base_codec_binding_sha256,
        "split": corpus.split,
        "sequence": record.reference.sequence,
        "token_position": record.reference.token_position,
        "evidence_grade": EVIDENCE_GRADE,
        "projection": "down",
        "method": "signed_cross_layer_directional_down",
        "basis": "not_applicable_direct_rows",
        "rank": "not_applicable",
        "complete_vocabulary_status": "top_k_only_not_token_certificate",
        "route_status": "authenticated_exact_fixed_for_grade_B1",
        "containment_status": "pass_nominal_directional_interval",
        "heldout_opened_status": False,
    }


def _evaluate_record(corpus: OracleCorpus, record: OracleRecord, config: OracleConfiguration) -> dict[str, Any]:
    competitors = record.competitor_ids
    row_identity = _row_identity(corpus, record)
    layer_stage_intervals: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {
        layer: {stage: (np.zeros(128), np.zeros(128)) for stage in STAGES}
        for layer in LAYERS
    }
    layer_stage_centres: dict[int, dict[str, np.ndarray]] = {
        layer: {stage: np.zeros(128) for stage in STAGES} for layer in LAYERS
    }
    layer_exact_signed = {layer: np.zeros(128) for layer in LAYERS}
    layer_independent_radius = {layer: np.zeros(128) for layer in LAYERS}
    contribution_rows: list[dict[str, Any]] = []
    reconstruction_failures = 0

    for layer in LAYERS:
        expected_selected = np.multiply(
            record.q_moe_aggregate[layer][:, None, :],
            record.routing_weights[layer][None, :, None],
            dtype=np.float64,
        )
        _require(
            array_sha256(record.q_selected_down_output[layer])
            == array_sha256(expected_selected),
            f"layer {layer} selected-down q identity changed after authentication",
        )
        for slot, (expert_raw, weight_raw) in enumerate(
            zip(record.expert_ids[layer], record.routing_weights[layer], strict=True)
        ):
            expert = int(expert_raw)
            weight = float(weight_raw)
            reference = corpus.residuals[(layer, expert)]
            _require(
                (reference.layer, reference.expert) == (layer, expert),
                "selected residual lookup identity changed after authentication",
            )
            _authenticate_selected_reconstruction(corpus, reference)
            residual_mmap = _load_residual(corpus, reference)
            residual = np.asarray(residual_mmap, dtype=np.float64)
            selected_adjoints = record.q_selected_down_output[layer][:, slot, :]
            exact_d = np.asarray(selected_adjoints @ residual, dtype=np.float64)
            del residual_mmap, residual
            stages = build_directional_stages(exact_d)
            x = record.x_down[layer][slot]
            exact_scalar = np.asarray(exact_d @ x, dtype=np.float64)
            layer_exact_signed[layer] += exact_scalar
            layer_independent_radius[layer] += np.abs(exact_scalar)
            for stage_name in STAGES:
                stage = stages[stage_name]
                lower, upper = _interval_dot_rows(stage.lower, stage.upper, x)
                centre = np.asarray(stage.centre @ x, dtype=np.float64)
                if np.any(lower > exact_scalar) or np.any(upper < exact_scalar):
                    raise OracleContainmentError(
                        f"{stage_name} scalar containment failed at layer {layer} expert {expert}"
                    )
                current = layer_stage_intervals[layer][stage_name]
                layer_stage_intervals[layer][stage_name] = _add_interval(current, (lower, upper))
                layer_stage_centres[layer][stage_name] += centre
                for index, competitor in enumerate(competitors):
                    contribution_rows.append(
                        {
                            **row_identity,
                            "candidate": record.reference.candidate_id,
                            "competitor": int(competitor),
                            "competitor_count": 1,
                            "layer": layer,
                            "slot": slot,
                            "expert": expert,
                            "stage": stage_name,
                            "precision": stage_name,
                            "signed_centre": float(centre[index]),
                            "lower": float(lower[index]),
                            "upper": float(upper[index]),
                            "exact_local_scalar": float(exact_scalar[index]),
                            "route_weight_applied_exactly_once": True,
                            "residual_array_sha256": reference.array_sha256,
                            "authoritative_projection_array_sha256": reference.authoritative_projection_array_sha256,
                            "base_projection_array_sha256": reference.base_projection_array_sha256,
                            "selected_projection_reconstruction_status": "computed_bit_exact_pass",
                            "gguf_cross_binding_status": GGUF_CROSS_BINDING_STATUS,
                            "incremental_row_bytes": stage.incremental_payload_bytes,
                            "contained": True,
                        }
                    )

    exact_correction = layer_exact_signed[38] + layer_exact_signed[39]
    nominal_oracle_margin = record.base_margins + exact_correction
    independent_radius = layer_independent_radius[38] + layer_independent_radius[39]
    independent_interval = (
        _down(record.base_margins - independent_radius),
        _up(record.base_margins + independent_radius),
    )
    if np.any(independent_interval[0] > nominal_oracle_margin) or np.any(
        independent_interval[1] < nominal_oracle_margin
    ):
        raise OracleContainmentError("diagnostic independent layer radius lost nominal oracle margin")

    # The exact local scalar magnitudes are an oracle diagnostic, not a free
    # runtime enclosure.  Base-only is therefore unavailable/unbounded and is
    # never consulted for clearance.  D4 is the first transmitted enclosure.
    combined: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    combined_centres: dict[str, np.ndarray] = {}
    previous: tuple[np.ndarray, np.ndarray] | None = None
    base_point = _point_interval(record.base_margins)
    for stage in STAGES:
        raw = _add_interval(base_point, layer_stage_intervals[38][stage])
        raw = _add_interval(raw, layer_stage_intervals[39][stage])
        refined = raw if previous is None else (
            np.maximum(previous[0], raw[0]),
            np.minimum(previous[1], raw[1]),
        )
        if np.any(refined[0] > refined[1]):
            raise OracleContainmentError(f"negative-width cross-layer intersection at {stage}")
        if np.any(refined[0] > nominal_oracle_margin) or np.any(
            refined[1] < nominal_oracle_margin
        ):
            raise OracleContainmentError(
                f"cross-layer {stage} interval lost nominal oracle margin"
            )
        combined[stage] = refined
        combined_centres[stage] = (
            record.base_margins
            + layer_stage_centres[38][stage]
            + layer_stage_centres[39][stage]
        )
        previous = refined

    margin_rows: list[dict[str, Any]] = []
    for index, competitor in enumerate(competitors):
        first_pair_clear = next(
            (stage for stage in STAGES if combined[stage][0][index] > 0.0),
            "UNCLEARED_AFTER_EXACT",
        )
        first_layer = float(layer_exact_signed[38][index])
        second_layer = float(layer_exact_signed[39][index])
        absolute_sum = abs(first_layer) + abs(second_layer)
        if first_layer * second_layer < 0.0:
            interaction = "cancellation"
        elif first_layer * second_layer > 0.0:
            interaction = "reinforcement"
        else:
            interaction = "neutral"
        cancellation_fraction = (
            0.0 if absolute_sum == 0.0 else 1.0 - abs(first_layer + second_layer) / absolute_sum
        )
        margin_rows.append(
            {
                **row_identity,
                "candidate": record.reference.candidate_id,
                "competitor": int(competitor),
                "competitor_count": 1,
                "layer": "38+39",
                "expert": "selected_route_aggregate",
                "precision": first_pair_clear,
                "base_margin": float(record.base_margins[index]),
                "layer38_exact_signed_contribution": first_layer,
                "layer39_exact_signed_contribution": second_layer,
                "signed_cross_layer_contribution": float(exact_correction[index]),
                "independent_absolute_radius": float(independent_radius[index]),
                "interaction": interaction,
                "cancellation_fraction": cancellation_fraction,
                "nominal_oracle_margin": float(nominal_oracle_margin[index]),
                "first_pair_oracle_clear_stage": first_pair_clear,
                "base_only_clearance_status": BASE_ONLY_CLEARANCE_STATUS,
                "base_only_lower": None,
                "base_only_upper": None,
                **{
                    f"{stage}_{endpoint}": float(combined[stage][side][index])
                    for stage in STAGES
                    for endpoint, side in (("lower", 0), ("upper", 1))
                },
                "contained": True,
            }
        )

    traffic_rows: list[dict[str, Any]] = []
    progression_rows: list[dict[str, Any]] = []
    for competitor_count in config.competitor_counts:
        active = np.arange(competitor_count, dtype=np.int64)
        layer_bytes = {38: 0, 39: 0}
        first_clear = "UNCLEARED_AFTER_EXACT"
        exact_fallback_rows = 0
        base_entering = active.copy()
        progression_rows.append(
            {
                **row_identity,
                "candidate": record.reference.candidate_id,
                "competitor_count": competitor_count,
                "stage": "base_only_unavailable",
                "precision": "base_only_unavailable",
                "layer": "38+39",
                "expert": "selected_route_aggregate",
                "survivors_entering": int(base_entering.size),
                "cleared": 0,
                "survivors_remaining": int(active.size),
                "incremental_bytes_layer38": 0,
                "incremental_bytes_layer39": 0,
                "strict_margin_rule": "lower_gt_zero",
                "clearance_status": BASE_ONLY_CLEARANCE_STATUS,
            }
        )
        for stage in STAGES:
            entering = active.copy()
            row_bytes = _stage_payload_bytes(stage, corpus.geometry.down_width)
            for layer in LAYERS:
                layer_bytes[layer] += int(entering.size) * corpus.geometry.selected_experts * row_bytes
            if stage == "exact_directional_row":
                exact_fallback_rows = int(entering.size) * len(LAYERS) * corpus.geometry.selected_experts
            lower = combined[stage][0][entering]
            cleared = lower > 0.0
            cleared_indices = entering[cleared]
            if np.any(nominal_oracle_margin[cleared_indices] <= 0.0):
                raise OracleContainmentError(
                    "strict-positive stage oracle-cleared a nonpositive nominal oracle margin"
                )
            active = entering[~cleared]
            progression_rows.append(
                {
                    **row_identity,
                    "candidate": record.reference.candidate_id,
                    "competitor_count": competitor_count,
                    "stage": stage,
                    "precision": stage,
                    "layer": "38+39",
                    "expert": "selected_route_aggregate",
                    "survivors_entering": int(entering.size),
                    "cleared": int(cleared_indices.size),
                    "survivors_remaining": int(active.size),
                    "incremental_bytes_layer38": int(entering.size)
                    * corpus.geometry.selected_experts
                    * row_bytes,
                    "incremental_bytes_layer39": int(entering.size)
                    * corpus.geometry.selected_experts
                    * row_bytes,
                    "strict_margin_rule": "lower_gt_zero",
                }
            )
            if not active.size:
                first_clear = stage
                break
        total_bytes = layer_bytes[38] + layer_bytes[39]
        prefix_interactions = [row["interaction"] for row in margin_rows[:competitor_count]]
        traffic_rows.append(
            {
                **row_identity,
                "candidate": record.reference.candidate_id,
                "authoritative_candidate": record.reference.authoritative_candidate_id,
                "candidate_agreement": record.reference.shadow_candidate_id
                == record.reference.authoritative_candidate_id,
                "competitor_count": competitor_count,
                "layer": "38+39",
                "expert": "selected_route_aggregate",
                "precision": first_clear,
                "nominal_top_k_oracle_cleared": not bool(active.size),
                "first_oracle_clear_stage": first_clear,
                "proof_bytes_layer38": layer_bytes[38],
                "proof_bytes_layer39": layer_bytes[39],
                "total_proof_bytes": total_bytes,
                "proof_to_two_layer_six_bit_ratio": total_bytes
                / corpus.baselines.six_bit_two_layer,
                "proof_to_two_layer_q8_ratio": total_bytes / corpus.baselines.q8_two_layer,
                "maximum_single_layer_traffic_fraction": None,
                "single_layer_traffic_dominance_status": TRAFFIC_DOMINANCE_STATUS,
                "exact_fallback_rows": exact_fallback_rows,
                "cancellation_pairs": prefix_interactions.count("cancellation"),
                "reinforcement_pairs": prefix_interactions.count("reinforcement"),
                "neutral_pairs": prefix_interactions.count("neutral"),
                "containment_failures": 0,
                "reconstruction_failures": reconstruction_failures,
            }
        )
    return {
        "traffic_rows": traffic_rows,
        "progression_rows": progression_rows,
        "contribution_rows": contribution_rows,
        "margin_rows": margin_rows,
        "reconstruction_failures": reconstruction_failures,
    }


def _percentile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise MissingGenuineInputError("cannot summarize an empty oracle statistic")
    return float(np.percentile(np.asarray(values, dtype=np.float64), probability))


def evaluate_gate(
    traffic_rows: Sequence[Mapping[str, Any]],
    *,
    thresholds: GateThresholds,
    primary_competitor_count: int = 128,
) -> dict[str, Any]:
    primary = [row for row in traffic_rows if int(row["competitor_count"]) == primary_competitor_count]
    if not primary:
        raise MissingGenuineInputError("primary 128-competitor oracle rows are absent")
    agreements = [bool(row["candidate_agreement"]) for row in primary]
    candidate_agreement = sum(agreements) / len(agreements)
    correct = [row for row in primary if bool(row["candidate_agreement"])]
    if correct:
        d4_d6_clearance: float | None = sum(
            row["first_oracle_clear_stage"] in {"D4", "D6"} for row in correct
        ) / len(correct)
    else:
        d4_d6_clearance = None
    reconstruction_failures = sum(int(row["reconstruction_failures"]) for row in primary)
    median_ratio = _percentile(
        [float(row["proof_to_two_layer_six_bit_ratio"]) for row in primary], 50
    )
    p95_q8_ratio = _percentile(
        [float(row["proof_to_two_layer_q8_ratio"]) for row in primary], 95
    )
    _require(
        all(
            row.get("single_layer_traffic_dominance_status")
            == TRAFFIC_DOMINANCE_STATUS
            and row.get("maximum_single_layer_traffic_fraction") is None
            for row in primary
        ),
        "symmetric joint refinement must label layer traffic dominance non-evaluable",
    )
    maximum_layer_fraction: float | None = None
    observed = {
        "candidate_agreement_min": candidate_agreement,
        "reconstruction_failures_max": reconstruction_failures,
        "median_proof_to_six_bit_max": median_ratio,
        "p95_proof_to_q8_max": p95_q8_ratio,
        "d4_or_d6_correct_clearance_min": d4_d6_clearance,
        "max_unexplained_single_layer_traffic_fraction": maximum_layer_fraction,
    }
    configured = asdict(thresholds)
    comparisons = {
        "candidate_agreement_min": candidate_agreement >= thresholds.candidate_agreement_min,
        "reconstruction_failures_max": reconstruction_failures <= thresholds.reconstruction_failures_max,
        "median_proof_to_six_bit_max": median_ratio <= thresholds.median_proof_to_six_bit_max,
        "p95_proof_to_q8_max": p95_q8_ratio <= thresholds.p95_proof_to_q8_max,
        "d4_or_d6_correct_clearance_min": None
        if d4_d6_clearance is None
        else d4_d6_clearance >= thresholds.d4_or_d6_correct_clearance_min,
        "max_unexplained_single_layer_traffic_fraction": None,
    }
    non_evaluable = [name for name, value in comparisons.items() if value is None]
    failed = [name for name, value in comparisons.items() if value is False]
    if not failed and not non_evaluable:
        decision_status = "pass"
    elif failed and non_evaluable:
        decision_status = "fail_with_non_evaluable_checks"
    elif failed:
        decision_status = "fail"
    else:
        decision_status = "blocked_non_evaluable_gate"
    return {
        "passed": all(value is True for value in comparisons.values()),
        "decision_status": decision_status,
        "primary_competitor_count": primary_competitor_count,
        "configured": configured,
        "observed": observed,
        "checks": comparisons,
        "failed_checks": failed,
        "non_evaluable_checks": non_evaluable,
        "single_layer_traffic_dominance_status": TRAFFIC_DOMINANCE_STATUS,
    }


def evaluate_oracle(corpus: OracleCorpus, config: OracleConfiguration) -> dict[str, Any]:
    if corpus.data_class != CONTROLLED_DATA_CLASS:
        raise GenuineOracleBlocked(
            "genuine K=2 evaluation is unavailable without an authenticated factory/proof token"
        )
    traffic_rows: list[dict[str, Any]] = []
    progression_rows: list[dict[str, Any]] = []
    contribution_rows: list[dict[str, Any]] = []
    margin_rows: list[dict[str, Any]] = []
    for reference in corpus.records:
        record = _load_npz_record(corpus, reference)
        result = _evaluate_record(corpus, record, config)
        traffic_rows.extend(result["traffic_rows"])
        progression_rows.extend(result["progression_rows"])
        contribution_rows.extend(result["contribution_rows"])
        margin_rows.extend(result["margin_rows"])
    gate = evaluate_gate(traffic_rows, thresholds=config.gate)
    return {
        "schema": RESULT_SCHEMA,
        "status": CONTROLLED_RESULT_STATUS,
        "data_class": corpus.data_class,
        "run_id": corpus.run_id,
        "source_parent_commit": corpus.source_parent_commit,
        "source_experiment_head": corpus.source_experiment_head,
        "new_experiment_head": corpus.new_experiment_head,
        "input_manifest_sha256": corpus.manifest_sha256,
        "evidence_grade": EVIDENCE_GRADE,
        "model_sha256": corpus.model_sha256,
        "trace_sha256": corpus.trace_sha256,
        "replay_sha256": corpus.replay_sha256,
        "vjp_sha256": corpus.vjp_sha256,
        "q_boundary_contract": Q_BOUNDARY_CONTRACT,
        "q_selected_down_contract": Q_SELECTED_DOWN_CONTRACT,
        "x_down_activation_contract": X_DOWN_ACTIVATION_CONTRACT,
        "base_codec": corpus.base_codec,
        "base_codec_binding_sha256": corpus.base_codec_binding_sha256,
        "base_model_binding_sha256": corpus.base_codec_binding_sha256,
        "implementation_status": IMPLEMENTATION_STATUS,
        "producer_schema_status": IMPLEMENTATION_STATUS,
        "scientific_factory_status": SCIENTIFIC_FACTORY_STATUS,
        "precision_stages": [
            "base_only_unavailable",
            "D4",
            "D6",
            "exact_directional_row",
        ],
        "split": corpus.split,
        "positions": len(corpus.records),
        "layers": list(LAYERS),
        "uncertainty_scope": "selected_routed_down_residuals_layers_38_39",
        "exact_activation_reset_each_layer": True,
        "deployable": False,
        "complete_vocabulary_status": "top_k_only_not_token_certificate",
        "route_status": "authenticated_exact_fixed_for_grade_B1",
        "heldout_opened": False,
        "containment_failures": 0,
        "false_certificates": FALSE_CERTIFICATE_STATUS,
        "nominal_oracle_clearance_only": True,
        "selected_authoritative_projection_gguf_cross_binding_status": GGUF_CROSS_BINDING_STATUS,
        "scientific_emission_blockers": [
            IMPLEMENTATION_STATUS,
            SCIENTIFIC_FACTORY_STATUS,
            GGUF_CROSS_BINDING_STATUS,
        ],
        "reconstruction_failures": sum(int(row["reconstruction_failures"]) for row in traffic_rows if row["competitor_count"] == 128),
        "traffic_baselines": asdict(corpus.baselines),
        "selected_residual_files_authenticated": list(corpus.selected_residual_files_authenticated),
        "selected_projection_files_authenticated": list(
            corpus.selected_projection_files_authenticated
        ),
        "evidence_files_authenticated": list(corpus.evidence_files_authenticated),
        "gate": gate,
        "traffic_rows": traffic_rows,
        "progression_rows": progression_rows,
        "contribution_rows": contribution_rows,
        "margin_rows": margin_rows,
        "scientific_result_emittable": False,
        "scientific_result_emitted": False,
    }


def evaluate_authenticated_oracle(
    config_path: Path,
    manifest_path: Path,
    *,
    expected_manifest_sha256: str,
    allow_controlled_test: bool = False,
) -> dict[str, Any]:
    config = load_configuration(config_path)
    corpus = load_authenticated_corpus(
        manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
        allow_controlled_test=allow_controlled_test,
    )
    return evaluate_oracle(corpus, config)


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise MissingGenuineInputError(f"refusing to emit empty table {path.name}")
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    from io import StringIO

    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    _atomic_text(path, stream.getvalue())


def write_genuine_result(result: Mapping[str, Any], output_directory: Path) -> None:
    """Fail closed until a non-caller-forgeable scientific factory exists.

    Schema/status checks are intentionally performed so malformed callers get
    precise diagnostics.  Even a caller-mutated mapping that imitates every
    future authorization field is then rejected unconditionally: this module
    has no authenticated factory/proof-token verifier and therefore cannot
    establish that the mapping was produced by the evaluator.
    """

    if result.get("schema") != RESULT_SCHEMA:
        raise OracleContractError("scientific artifact result schema differs")
    if result.get("data_class") != GENUINE_DATA_CLASS:
        raise OracleContractError("scientific artifact emission requires genuine inputs")
    if result.get("status") != AUTHORIZED_GENUINE_RESULT_STATUS:
        raise OracleContractError("scientific artifact result status is not authorized")
    if result.get("scientific_result_emittable") is not True:
        raise OracleContractError("scientific artifact result is not emittable")
    if result.get("scientific_factory_status") != AUTHENTICATED_FACTORY_STATUS:
        raise OracleContractError("scientific factory/proof token is not authenticated")
    raise OracleContractError(
        "scientific result writing is disabled: no authenticated factory/proof-token "
        "verifier exists in this controlled-fixture implementation"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--input-manifest", required=True, type=Path)
    parser.add_argument("--input-manifest-sha256", required=True)
    parser.add_argument("--output-directory", required=True, type=Path)
    arguments = parser.parse_args()
    result = evaluate_authenticated_oracle(
        arguments.config,
        arguments.input_manifest,
        expected_manifest_sha256=arguments.input_manifest_sha256,
        allow_controlled_test=False,
    )
    write_genuine_result(result, arguments.output_directory)
    print(json.dumps({"status": result["status"], "gate": result["gate"]}, indent=2, sort_keys=True))
    return 0 if result["gate"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
