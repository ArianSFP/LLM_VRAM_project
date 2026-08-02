"""Fail-closed fixed-route K=2 propagation scaffold and genuine stage gate.

Controlled affine propagation is useful for deterministic implementation
tests, but can never be promoted to model evidence by this module.  Genuine
Grade-B2_FR authorization requires opened, content-addressed Gate A/B/C/D/E
artifacts and their underlying scientific inputs, all bound to the pinned
commit/model/trace tuple.  An unsupported operation stops at its exact name;
there is no nominal-Jacobian substitute.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from typing import Any, Final, Mapping, Sequence

import numpy as np

from .affine_uncertainty import AffineUncertainty
from .operation_bounds import (
    CONTROLLED_EVIDENCE as OPERATION_CONTROLLED_EVIDENCE,
    UnsupportedOperationError,
    affine_residual_add,
    ensure_supported_operation,
)


PREREQUISITE_SCHEMA: Final[str] = "rankbounds-k2-fixed-route-prerequisites-v1"
RESULT_SCHEMA: Final[str] = "rankbounds-k2-fixed-route-genuine-result-v1"
GENUINE_DATA_CLASS: Final[str] = "authenticated_genuine_k2_fixed_route"
CONTROLLED_EVIDENCE: Final[str] = "controlled_fixed_route_implementation_test_only"
EVIDENCE_GRADE: Final[str] = "GRADE_B2_FR_rigorous_fixed_route_suffix_certificate"
EXPECTED_SOURCE_PARENT_COMMIT: Final[str] = (
    "f957a5f78faa1cf66cfbec487daf4590e0b1956b"
)
EXPECTED_SOURCE_EXPERIMENT_HEAD: Final[str] = (
    "39206f5afaf96474f6edb5bbb7c2bc831c4e88ac"
)
EXPECTED_MODEL_SHA256: Final[str] = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)
GATE_GRADES: Final[Mapping[str, str]] = {
    "A": "authenticated_trace_replay_vjp_gate_A",
    "B": "GRADE_B1_exact_activation_local_oracle",
    "C": "GATE_C_projection_asymmetric_final_moe",
    "D": "GATE_D_signed_directional_swiglu",
    "E": "GATE_E_dynamic_adjoint_basis",
}
REQUIRED_SCIENTIFIC_INPUTS: Final[frozenset[str]] = frozenset(
    {
        "model_verification",
        "trace_manifest",
        "replay_result",
        "vjp_audit",
        "k2_oracle_result",
        "asymmetric_final_moe_result",
        "signed_swiglu_result",
        "adjoint_basis_result",
    }
)
GATE_INPUTS: Final[Mapping[str, frozenset[str]]] = {
    "A": frozenset({"model_verification", "trace_manifest", "replay_result", "vjp_audit"}),
    "B": frozenset({"model_verification", "trace_manifest", "k2_oracle_result"}),
    "C": frozenset({"model_verification", "trace_manifest", "asymmetric_final_moe_result"}),
    "D": frozenset({"model_verification", "trace_manifest", "signed_swiglu_result"}),
    "E": frozenset({"model_verification", "trace_manifest", "adjoint_basis_result"}),
}
_AUTHENTICATION_CAPABILITY = object()
_RESULT_CAPABILITY = object()


class FixedRouteError(RuntimeError):
    """Fixed-route authentication or propagation failed closed."""


@dataclass(frozen=True)
class ControlledOperation:
    name: str
    matrix: np.ndarray | None = None
    residual: AffineUncertainty | None = None


@dataclass(frozen=True)
class ControlledFixedRouteResult:
    final_state: AffineUncertainty
    operation_names: tuple[str, ...]
    uncertainty_layers: tuple[int, int]
    fixed_route_conditioned: bool
    scientific_use_authorized: bool
    complete_vocabulary_covered: bool
    evidence: str = CONTROLLED_EVIDENCE

    def __post_init__(self) -> None:
        if self.evidence != CONTROLLED_EVIDENCE:
            raise ValueError("controlled fixed-route evidence label is immutable")
        if self.scientific_use_authorized or self.complete_vocabulary_covered:
            raise ValueError("controlled propagation cannot authorize science")


class AuthenticatedFixedRoutePrerequisites:
    """Opaque capability issued only after opening every required artifact."""

    __slots__ = (
        "manifest_path", "manifest_sha256", "source_parent_commit",
        "source_experiment_head", "new_experiment_head", "model_sha256",
        "trace_sha256", "scientific_input_sha256", "input_aggregate_sha256",
        "gate_artifact_sha256", "_capability",
    )

    def __init__(
        self,
        capability: object,
        *,
        manifest_path: Path,
        manifest_sha256: str,
        source_parent_commit: str,
        source_experiment_head: str,
        new_experiment_head: str,
        model_sha256: str,
        trace_sha256: str,
        scientific_input_sha256: Mapping[str, str],
        input_aggregate_sha256: str,
        gate_artifact_sha256: Mapping[str, str],
    ) -> None:
        if capability is not _AUTHENTICATION_CAPABILITY:
            raise FixedRouteError("prerequisite capability must come from authentication")
        self.manifest_path = manifest_path
        self.manifest_sha256 = manifest_sha256
        self.source_parent_commit = source_parent_commit
        self.source_experiment_head = source_experiment_head
        self.new_experiment_head = new_experiment_head
        self.model_sha256 = model_sha256
        self.trace_sha256 = trace_sha256
        self.scientific_input_sha256 = dict(scientific_input_sha256)
        self.input_aggregate_sha256 = input_aggregate_sha256
        self.gate_artifact_sha256 = dict(gate_artifact_sha256)
        self._capability = capability


class AuthenticatedFixedRouteResult:
    """Opaque genuine result issued only after prerequisites and result audit."""

    __slots__ = (
        "result_path", "result_sha256", "evidence_grade", "gate_passed",
        "conditional_certification", "median_proof_to_six_bit_ratio",
        "containment_failures", "false_certificates", "verdict", "_capability",
    )

    def __init__(
        self,
        capability: object,
        *,
        result_path: Path,
        result_sha256: str,
        gate_passed: bool,
        conditional_certification: float,
        median_proof_to_six_bit_ratio: float,
        containment_failures: int,
        false_certificates: int,
    ) -> None:
        if capability is not _RESULT_CAPABILITY:
            raise FixedRouteError("genuine result capability must come from authentication")
        self.result_path = result_path
        self.result_sha256 = result_sha256
        self.evidence_grade = EVIDENCE_GRADE
        self.gate_passed = gate_passed
        self.conditional_certification = conditional_certification
        self.median_proof_to_six_bit_ratio = median_proof_to_six_bit_ratio
        self.containment_failures = containment_failures
        self.false_certificates = false_certificates
        self.verdict = "PROMISING" if gate_passed else "MARGINAL"
        self._capability = capability


def propagate_controlled_fixed_route(
    exact_layer38_input: object,
    layer38_routed_down_uncertainty: AffineUncertainty,
    between_layer_operations: Sequence[ControlledOperation],
    layer39_routed_down_uncertainty: AffineUncertainty,
) -> ControlledFixedRouteResult:
    """Run a controlled affine K=2 path; never emit genuine evidence."""

    exact = np.asarray(exact_layer38_input, dtype=np.float64)
    if exact.ndim != 1 or exact.size == 0 or not np.all(np.isfinite(exact)):
        raise ValueError("exact layer-38 checkpoint must be a finite vector")
    state = AffineUncertainty.point(exact)
    state = affine_residual_add(state, layer38_routed_down_uncertainty)
    names: list[str] = ["layer38_routed_down_residual_add"]
    for index, operation in enumerate(between_layer_operations):
        if not isinstance(operation, ControlledOperation):
            raise TypeError("between-layer operations must be ControlledOperation objects")
        try:
            name = ensure_supported_operation(operation.name)
        except UnsupportedOperationError as error:
            raise UnsupportedOperationError(
                f"first unsupported operation at index {index}: {operation.name}"
            ) from error
        if name == "fixed_linear":
            if operation.matrix is None or operation.residual is not None:
                raise FixedRouteError("fixed_linear requires only a matrix")
            state = state.linear(operation.matrix)
        elif name == "residual_add":
            if operation.residual is None or operation.matrix is not None:
                raise FixedRouteError("residual_add requires only affine uncertainty")
            state = affine_residual_add(state, operation.residual)
        else:
            # Product and RMSNorm have sound coordinate routines, but no full
            # affine fixed-route rule is claimed here.  Stopping is required.
            raise UnsupportedOperationError(
                f"first unsupported affine fixed-route operation at index {index}: {name}"
            )
        names.append(name)
    state = affine_residual_add(state, layer39_routed_down_uncertainty)
    names.append("layer39_routed_down_residual_add")
    return ControlledFixedRouteResult(
        final_state=state,
        operation_names=tuple(names),
        uncertainty_layers=(38, 39),
        fixed_route_conditioned=True,
        scientific_use_authorized=False,
        complete_vocabulary_covered=False,
    )


def _sha256_file(path: Path, chunk_bytes: int = 8 << 20) -> tuple[str, int]:
    before = path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise FixedRouteError(f"input is not a regular file: {path}")
    digest = hashlib.sha256()
    total = 0
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(block)
            total += len(block)
    after = path.stat()
    if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns or total != after.st_size:
        raise FixedRouteError(f"input changed while hashing: {path}")
    return digest.hexdigest(), total


def _is_reparse(info: os.stat_result) -> bool:
    return bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _safe_path(root: Path, relative: object) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise FixedRouteError("artifact path must be nonempty and relative")
    raw = Path(relative)
    if raw.is_absolute() or raw.drive or ".." in raw.parts:
        raise FixedRouteError("artifact path escapes the prerequisite directory")
    base = root.resolve(strict=True)
    current = base
    for part in raw.parts:
        current = current / part
        info = current.lstat()
        if stat.S_ISLNK(info.st_mode) or _is_reparse(info):
            raise FixedRouteError("artifact links/reparse points are forbidden")
    result = current.resolve(strict=True)
    try:
        result.relative_to(base)
    except ValueError as error:
        raise FixedRouteError("artifact path escapes the prerequisite directory") from error
    return result


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise FixedRouteError(f"invalid JSON artifact: {path}") from error
    if not isinstance(value, dict):
        raise FixedRouteError("JSON artifact must be an object")
    return value


def _parse_and_open_reference(root: Path, raw: object) -> tuple[Path, str]:
    if not isinstance(raw, dict) or set(raw) != {"relative_path", "sha256", "bytes"}:
        raise FixedRouteError("artifact reference schema mismatch")
    digest = raw["sha256"]
    size = raw["bytes"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise FixedRouteError("artifact SHA-256 is invalid")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise FixedRouteError("artifact byte count is invalid")
    path = _safe_path(root, raw["relative_path"])
    actual_digest, actual_size = _sha256_file(path)
    if actual_digest != digest or actual_size != size:
        raise FixedRouteError(f"artifact content-address mismatch: {raw['relative_path']}")
    return path, digest


def _validate_header(payload: Mapping[str, Any], *, schema: str) -> None:
    if payload.get("schema") != schema or payload.get("data_class") != GENUINE_DATA_CLASS:
        raise FixedRouteError("genuine fixed-route schema/data class mismatch")
    if payload.get("source_parent_commit") != EXPECTED_SOURCE_PARENT_COMMIT:
        raise FixedRouteError("source parent commit mismatch")
    if payload.get("source_experiment_head") != EXPECTED_SOURCE_EXPERIMENT_HEAD:
        raise FixedRouteError("source experiment head mismatch")
    if payload.get("model_sha256") != EXPECTED_MODEL_SHA256:
        raise FixedRouteError("model SHA-256 mismatch")
    if not re.fullmatch(r"[0-9a-f]{40}", str(payload.get("new_experiment_head", ""))):
        raise FixedRouteError("new experiment head is not pinned")
    if not re.fullmatch(r"[0-9a-f]{64}", str(payload.get("trace_sha256", ""))):
        raise FixedRouteError("trace SHA-256 is not pinned")
    if payload.get("heldout_opened") is not False:
        raise FixedRouteError("fixed-route stage does not authorize held-out access")


def authenticate_fixed_route_prerequisites(
    manifest_path: Path,
) -> AuthenticatedFixedRoutePrerequisites:
    """Authenticate every declared input and Gate A/B/C/D/E artifact."""

    path = Path(manifest_path).resolve(strict=True)
    if path.is_symlink() or _is_reparse(path.lstat()):
        raise FixedRouteError("prerequisite manifest links/reparse points are forbidden")
    manifest_sha, _ = _sha256_file(path)
    manifest = _read_json(path)
    _validate_header(manifest, schema=PREREQUISITE_SCHEMA)
    root = path.parent
    inputs_raw = manifest.get("scientific_inputs")
    if not isinstance(inputs_raw, dict) or set(inputs_raw) != REQUIRED_SCIENTIFIC_INPUTS:
        raise FixedRouteError("scientific input artifact set is incomplete")
    input_hashes: dict[str, str] = {}
    input_paths: dict[str, Path] = {}
    for label in sorted(REQUIRED_SCIENTIFIC_INPUTS):
        input_paths[label], input_hashes[label] = _parse_and_open_reference(
            root, inputs_raw[label]
        )
        input_payload = _read_json(input_paths[label])
        _validate_header(
            input_payload,
            schema=f"rankbounds-fixed-route-scientific-input-{label.replace('_', '-')}-v1",
        )
        if (
            input_payload.get("artifact_role") != label
            or input_payload.get("status") != "authenticated"
            or input_payload.get("all_transitive_inputs_hashed") is not True
            or not re.fullmatch(
                r"[0-9a-f]{64}",
                str(input_payload.get("transitive_input_aggregate_sha256", "")),
            )
        ):
            raise FixedRouteError(
                f"scientific input envelope is incomplete or unauthenticated: {label}"
            )
    aggregate = hashlib.sha256(
        json.dumps(input_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    gates_raw = manifest.get("gate_artifacts")
    if not isinstance(gates_raw, dict) or set(gates_raw) != set(GATE_GRADES):
        raise FixedRouteError("Gate A/B/C/D/E artifact set is incomplete")
    gate_hashes: dict[str, str] = {}
    gate_paths: dict[str, Path] = {}
    for gate in sorted(GATE_GRADES):
        gate_path, gate_digest = _parse_and_open_reference(root, gates_raw[gate])
        gate_payload = _read_json(gate_path)
        _validate_header(gate_payload, schema=f"rankbounds-authenticated-gate-{gate.lower()}-v1")
        expected_binding = {label: input_hashes[label] for label in sorted(GATE_INPUTS[gate])}
        if (
            gate_payload.get("gate") != gate
            or gate_payload.get("passed") is not True
            or gate_payload.get("scientific_use_authorized") is not True
            or gate_payload.get("evidence_grade") != GATE_GRADES[gate]
            or gate_payload.get("input_sha256") != expected_binding
            or type(gate_payload.get("containment_failures")) is not int
            or gate_payload.get("containment_failures") != 0
            or type(gate_payload.get("false_certificates")) is not int
            or gate_payload.get("false_certificates") != 0
        ):
            raise FixedRouteError(f"Gate {gate} evidence is failed, incomplete, or unbound")
        gate_paths[gate] = gate_path
        gate_hashes[gate] = gate_digest
    # Rehash every opened input and gate after semantic validation.
    for label, opened in input_paths.items():
        if _sha256_file(opened)[0] != input_hashes[label]:
            raise FixedRouteError(f"scientific input changed during authentication: {label}")
    for gate, opened in gate_paths.items():
        if _sha256_file(opened)[0] != gate_hashes[gate]:
            raise FixedRouteError(f"gate artifact changed during authentication: {gate}")
    if _sha256_file(path)[0] != manifest_sha:
        raise FixedRouteError("prerequisite manifest changed during authentication")
    return AuthenticatedFixedRoutePrerequisites(
        _AUTHENTICATION_CAPABILITY,
        manifest_path=path,
        manifest_sha256=manifest_sha,
        source_parent_commit=manifest["source_parent_commit"],
        source_experiment_head=manifest["source_experiment_head"],
        new_experiment_head=manifest["new_experiment_head"],
        model_sha256=manifest["model_sha256"],
        trace_sha256=manifest["trace_sha256"],
        scientific_input_sha256=input_hashes,
        input_aggregate_sha256=aggregate,
        gate_artifact_sha256=gate_hashes,
    )


def authenticate_genuine_fixed_route_result(
    result_path: Path,
    prerequisites: AuthenticatedFixedRoutePrerequisites,
) -> AuthenticatedFixedRouteResult:
    """Audit a genuine result and apply Gate F without complete-vocab claims."""

    if not isinstance(prerequisites, AuthenticatedFixedRoutePrerequisites) or getattr(
        prerequisites, "_capability", None
    ) is not _AUTHENTICATION_CAPABILITY:
        raise FixedRouteError("authenticated Gate A/B/C/D/E prerequisites are required")
    path = Path(result_path).resolve(strict=True)
    try:
        path.relative_to(prerequisites.manifest_path.parent.resolve(strict=True))
    except ValueError as error:
        raise FixedRouteError(
            "genuine result must remain below the authenticated prerequisite root"
        ) from error
    if path.is_symlink() or _is_reparse(path.lstat()):
        raise FixedRouteError("result links/reparse points are forbidden")
    digest, _ = _sha256_file(path)
    payload = _read_json(path)
    _validate_header(payload, schema=RESULT_SCHEMA)
    for field in (
        "source_parent_commit", "source_experiment_head", "new_experiment_head",
        "model_sha256", "trace_sha256",
    ):
        if payload.get(field) != getattr(prerequisites, field):
            raise FixedRouteError(f"result/prerequisite mismatch for {field}")
    if (
        payload.get("evidence_grade") != EVIDENCE_GRADE
        or payload.get("prerequisite_manifest_sha256") != prerequisites.manifest_sha256
        or payload.get("scientific_input_aggregate_sha256") != prerequisites.input_aggregate_sha256
        or payload.get("start_checkpoint") != "exact_layer_38_input"
        or payload.get("route_condition") != "fixed"
        or payload.get("uncertain_layers") != [38, 39]
        or payload.get("uncertainty_scope") != "selected_routed_down_residuals_only"
        or payload.get("operation_coverage") != "complete_observed_suffix"
        or payload.get("first_unsupported_operation") is not None
        or payload.get("complete_vocabulary_covered") is not False
    ):
        raise FixedRouteError("genuine fixed-route result contract is incomplete")
    integer_fields = ("correct_candidates", "conditional_certificates", "containment_failures", "false_certificates")
    values: dict[str, int] = {}
    for field in integer_fields:
        value = payload.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise FixedRouteError(f"result {field} must be a nonnegative integer")
        values[field] = value
    if values["correct_candidates"] <= 0 or values["conditional_certificates"] > values["correct_candidates"]:
        raise FixedRouteError("conditional certificate counts are invalid")
    ratio_raw = payload.get("median_proof_to_two_layer_six_bit_ratio")
    if not isinstance(ratio_raw, (int, float)) or isinstance(ratio_raw, bool):
        raise FixedRouteError("median proof ratio is missing")
    ratio = float(ratio_raw)
    if not np.isfinite(ratio) or ratio < 0.0:
        raise FixedRouteError("median proof ratio is invalid")
    conditional = values["conditional_certificates"] / values["correct_candidates"]
    gate_passed = bool(
        values["containment_failures"] == 0
        and values["false_certificates"] == 0
        and conditional >= 0.80
        and ratio <= 0.75
    )
    declared = payload.get("gate_f_passed")
    if declared is not gate_passed:
        raise FixedRouteError("declared Gate F status differs from recomputed thresholds")
    if _sha256_file(path)[0] != digest:
        raise FixedRouteError("fixed-route result changed during authentication")
    return AuthenticatedFixedRouteResult(
        _RESULT_CAPABILITY,
        result_path=path,
        result_sha256=digest,
        gate_passed=gate_passed,
        conditional_certification=conditional,
        median_proof_to_six_bit_ratio=ratio,
        containment_failures=values["containment_failures"],
        false_certificates=values["false_certificates"],
    )


__all__ = [
    "AuthenticatedFixedRoutePrerequisites",
    "AuthenticatedFixedRouteResult",
    "CONTROLLED_EVIDENCE",
    "ControlledFixedRouteResult",
    "ControlledOperation",
    "EVIDENCE_GRADE",
    "EXPECTED_MODEL_SHA256",
    "EXPECTED_SOURCE_EXPERIMENT_HEAD",
    "EXPECTED_SOURCE_PARENT_COMMIT",
    "FixedRouteError",
    "GATE_GRADES",
    "GENUINE_DATA_CLASS",
    "PREREQUISITE_SCHEMA",
    "REQUIRED_SCIENTIFIC_INPUTS",
    "RESULT_SCHEMA",
    "authenticate_fixed_route_prerequisites",
    "authenticate_genuine_fixed_route_result",
    "propagate_controlled_fixed_route",
]
