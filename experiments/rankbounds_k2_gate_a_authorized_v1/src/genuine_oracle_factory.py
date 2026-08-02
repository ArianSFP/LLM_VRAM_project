from __future__ import annotations

"""Fail-closed genuine K=2 oracle-record factory.

The factory is the authorization boundary between authenticated replay/VJP
evidence and Grade-B1 geometry.  It deliberately accepts no caller-provided
base projection, residual projection, or replacement decomposition.  Selected
down projections are rediscovered in the authenticated GGUF and bound directly
to their source Q8_0 bytes, binary16 scale bits, signed int8 codes, tensor
descriptor, expert slice offset, and logical shape.

An authorization result is represented by :class:`GenuineK2OracleToken`.
Tokens have no public constructor and are backed by a process-private registry
and HMAC.  Consequently, copying visible fields or using ``object.__new__``
does not create a token accepted by :func:`open_authorized_record`.  This is a
producer-capability boundary inside this Python process; durable evidence is
provided by the content-addressed audit returned by :func:`token_audit`.

The genuine entry point is hard-pinned to the authoritative model and trace.
The private controlled entry point exists solely so deterministic tests can
exercise the same verifier with a tiny GGUF.  Controlled authorization is
labelled as such and can never be promoted to a genuine token.
"""

import hashlib
import hmac
import json
import re
import secrets
import sys
import weakref
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Mapping, Sequence

import numpy as np

try:  # package import
    from .common import (
        GRAPH_SHA256,
        LLAMA_CPP_COMMIT,
        MODEL_BYTES,
        MODEL_PATH,
        MODEL_SHA256,
        RESOLVED_SOURCE_COMMIT,
        TRACE_MANIFEST_SHA256,
        WORK_DIR,
        ContractError,
        canonical_json_sha256,
        run_git,
        sha256_file,
    )
except ImportError:  # direct ``src`` import used by some experiment scripts
    from common import (  # type: ignore
        GRAPH_SHA256,
        LLAMA_CPP_COMMIT,
        MODEL_BYTES,
        MODEL_PATH,
        MODEL_SHA256,
        RESOLVED_SOURCE_COMMIT,
        TRACE_MANIFEST_SHA256,
        WORK_DIR,
        ContractError,
        canonical_json_sha256,
        run_git,
        sha256_file,
    )


MANIFEST_SCHEMA: Final[str] = "rankbounds-genuine-k2-oracle-factory-input-v1"
TOKEN_AUDIT_SCHEMA: Final[str] = "rankbounds-genuine-k2-oracle-token-audit-v1"
GATE_A0_SCHEMA: Final[str] = "rankbounds-k2-gate-a0-v1"
GATE_A1_SCHEMA: Final[str] = "rankbounds-gate-a1-genuine-decision-v1"
CACHE_ALIGNMENT_SCHEMAS: Final[tuple[str, ...]] = (
    "rankbounds-k2-cache-forward-alignment-v1",
    "rankbounds-vjp-empirical-cache-forward-alignment-v1",
)
CACHE_AUTHORIZATION_SCHEMA: Final[str] = (
    "rankbounds-k2-cache-forward-vjp-authorization-decision-v1"
)
VJP_AUTHORIZATION_SCHEMA: Final[str] = (
    "rankbounds-k2-genuine-vjp-authorization-v1"
)

EVIDENCE_GRADE: Final[str] = "GRADE B1"
Q_BOUNDARY_CONTRACT: Final[str] = (
    "dm_d_routed_aggregate_before_selected_expert_route_weight"
)
Q_SELECTED_CONTRACT: Final[str] = (
    "q_selected_down_output_equals_route_weight_times_q_moe_aggregate_bit_exact"
)
X_DOWN_CONTRACT: Final[str] = (
    "captured_materialized_selected_routed_swiglu_down_input_not_recomputed"
)
COMPLETE_VOCABULARY_STATUS: Final[str] = "top_k_only_not_token_certificate"
LAYERS: Final[tuple[int, int]] = (38, 39)
CANDIDATE: Final[int] = 11
COMPETITOR: Final[int] = 1528
SEQUENCE_ID: Final[str] = "k2-smoke-replay-inputs-20260802-01"
TOKEN_POSITION: Final[int] = 0

# Genuine authorization is intentionally not a generic file-verification API.
# These are the sole paths produced by the designated one-token scientific
# pipeline.  A caller may pass them to make the invocation auditable, but may
# not redirect the factory to a coherent alternative bundle or prerequisite.
GENUINE_FACTORY_RUN_ID: Final[str] = "genuine-k2-oracle-factory-20260802-01"
GENUINE_FACTORY_BUNDLE_DIR: Final[Path] = (
    WORK_DIR
    / "runs"
    / "genuine_oracle_factory"
    / GENUINE_FACTORY_RUN_ID
    / "checkpoints"
    / "factory_bundle"
)
GENUINE_MANIFEST_PATH: Final[Path] = GENUINE_FACTORY_BUNDLE_DIR / "manifest.json"
GENUINE_RECORD_PATH: Final[Path] = (
    GENUINE_FACTORY_BUNDLE_DIR / "genuine_k2_oracle_record.npz"
)
GENUINE_PREREQUISITE_PATHS: Final[Mapping[str, Path]] = MappingProxyType(
    {
        "gate_a0": WORK_DIR / "runs" / "gate_a0" / "genuine-20260802-01" / "summary.json",
        "gate_a1": WORK_DIR / "runs" / "gate_a1_genuine_post_diagnostic" / "summary.json",
        "cache_alignment": WORK_DIR / "artifacts" / "cache_forward_alignment.json",
        "cache_authorization": WORK_DIR / "artifacts" / "cache_forward_vjp_authorization.json",
        "vjp_authorization": WORK_DIR / "artifacts" / "genuine_vjp_authorization.json",
    }
)
GENUINE_VJP_RUN_DIR: Final[Path] = (
    WORK_DIR / "runs" / "vjp_authorization" / "genuine-vjp-authorization-20260802-01"
)

Q8_BLOCK_ELEMENTS: Final[int] = 32
Q8_BLOCK_BYTES: Final[int] = 34

RECORD_ARRAY_NAMES: Final[frozenset[str]] = frozenset(
    {
        "competitor_ids",
        "base_margins",
        *(
            f"layer{layer}_{role}"
            for layer in LAYERS
            for role in (
                "expert_ids",
                "routing_weights",
                "x_down",
                "q_moe_aggregate",
                "q_selected_down_output",
            )
        ),
    }
)
EXACT_INPUT_ARRAY_NAMES: Final[frozenset[str]] = frozenset(
    f"layer{layer}_{role}"
    for layer in LAYERS
    for role in ("expert_ids", "routing_weights", "x_down")
)
VJP_ARRAY_NAMES: Final[frozenset[str]] = frozenset(
    {
        "competitor_ids",
        "base_margins",
        *(
            f"layer{layer}_{role}"
            for layer in LAYERS
            for role in ("q_moe_aggregate", "q_selected_down_output")
        ),
    }
)


class OracleFactoryError(ContractError):
    """A genuine-oracle authorization requirement was not satisfied."""


class ArtifactAuthenticationError(OracleFactoryError):
    """A prerequisite or record differs from its frozen digest."""


class ProjectionBindingError(OracleFactoryError):
    """A selected down projection is not the declared GGUF Q8_0 slice."""


class TokenAuthenticationError(OracleFactoryError):
    """An object is not a live token issued by this factory process."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise OracleFactoryError(message)


def _valid_sha256(value: object) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def _valid_commit(value: object) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{40}", value))


def _require_sha256(value: object, name: str) -> str:
    if not _valid_sha256(value):
        raise OracleFactoryError(f"{name} is not a lowercase SHA-256")
    return str(value)


def array_sha256(value: object) -> str:
    """Bind an array's exact dtype, shape, C layout, and content bytes."""

    array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(b"|")
    digest.update(",".join(str(int(item)) for item in array.shape).encode("ascii"))
    digest.update(b"|C\0")
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _read_stable_json(path: Path, *, confined_to_work_dir: bool) -> tuple[dict[str, Any], str]:
    resolved = Path(path).resolve(strict=True)
    if confined_to_work_dir:
        try:
            resolved.relative_to(WORK_DIR.resolve())
        except ValueError as exc:
            raise ArtifactAuthenticationError(
                f"scientific prerequisite is outside WORK_DIR: {resolved}"
            ) from exc
    if resolved.is_symlink() or not resolved.is_file():
        raise ArtifactAuthenticationError(f"artifact is not a regular file: {resolved}")
    before = sha256_file(resolved)
    try:
        document = json.loads(resolved.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactAuthenticationError(f"cannot read JSON artifact {resolved}: {exc}") from exc
    after = sha256_file(resolved)
    if before != after:
        raise ArtifactAuthenticationError(f"artifact changed while opened: {resolved}")
    if not isinstance(document, dict):
        raise ArtifactAuthenticationError(f"artifact root is not an object: {resolved}")
    return document, before


def _safe_manifest_child(root: Path, relative_name: object) -> Path:
    if not isinstance(relative_name, str) or not relative_name:
        raise ArtifactAuthenticationError("manifest payload path is absent")
    relative = Path(relative_name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ArtifactAuthenticationError(f"manifest payload escapes its root: {relative_name!r}")
    unresolved = root / relative
    if unresolved.is_symlink():
        raise ArtifactAuthenticationError(f"manifest payload is a symlink: {relative_name}")
    try:
        resolved = unresolved.resolve(strict=True)
    except OSError as exc:
        raise ArtifactAuthenticationError(f"manifest payload is unavailable: {relative_name}") from exc
    if root != resolved and root not in resolved.parents:
        raise ArtifactAuthenticationError(f"manifest payload escaped its root: {relative_name}")
    if not resolved.is_file():
        raise ArtifactAuthenticationError(f"manifest payload is not a file: {relative_name}")
    return resolved


def _forbid_decomposition_fields(value: object, location: str = "manifest") -> None:
    """Reject caller-supplied base/residual/replacement projection material."""

    forbidden = {
        "residual",
        "residuals",
        "residual_projection",
        "residual_projections",
        "base_projection",
        "base_projections",
        "replacement_projection",
        "replacement_residual",
        "supplied_base",
        "supplied_residual",
        "dequantized_projection",
    }
    if isinstance(value, Mapping):
        for raw_key, nested in value.items():
            key = re.sub(r"[^0-9A-Za-z]+", "_", str(raw_key)).strip("_").lower()
            if key in forbidden:
                raise OracleFactoryError(
                    f"caller-supplied base/residual decomposition is forbidden: {location}.{raw_key}"
                )
            _forbid_decomposition_fields(nested, f"{location}.{raw_key}")
    elif isinstance(value, (list, tuple)):
        for index, nested in enumerate(value):
            _forbid_decomposition_fields(nested, f"{location}[{index}]")


def _forbid_target_fields(value: object, location: str = "manifest") -> None:
    """Prevent target-labelled data from influencing the oracle proof path."""

    if isinstance(value, Mapping):
        for raw_key, nested in value.items():
            key = re.sub(r"[^0-9A-Za-z]+", "_", str(raw_key)).strip("_").lower()
            if "target" in key.split("_") or key.startswith("target"):
                raise OracleFactoryError(
                    f"target-labelled oracle field is forbidden: {location}.{raw_key}"
                )
            _forbid_target_fields(nested, f"{location}.{raw_key}")
    elif isinstance(value, (list, tuple)):
        for index, nested in enumerate(value):
            _forbid_target_fields(nested, f"{location}[{index}]")


@dataclass(frozen=True)
class FactoryIdentity:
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
    base_model_codec_digest: str

    @classmethod
    def from_mapping(cls, value: object) -> "FactoryIdentity":
        if not isinstance(value, Mapping):
            raise OracleFactoryError("manifest.identity is absent")
        required = {
            "source_commit",
            "implementation_commit",
            "model_sha256",
            "trace_manifest_sha256",
            "graph_sha256",
            "llama_cpp_commit",
            "sequence_id",
            "token_position",
            "candidate",
            "competitor",
            "base_model_codec_digest",
        }
        missing = sorted(required - set(value))
        if missing:
            raise OracleFactoryError(
                f"manifest identity is incomplete before record access: {missing}"
            )
        result = cls(**{field: value[field] for field in required})  # type: ignore[arg-type]
        for field in ("source_commit", "implementation_commit", "llama_cpp_commit"):
            if not _valid_commit(getattr(result, field)):
                raise OracleFactoryError(f"identity.{field} is malformed")
        for field in (
            "model_sha256",
            "trace_manifest_sha256",
            "graph_sha256",
            "base_model_codec_digest",
        ):
            _require_sha256(getattr(result, field), f"identity.{field}")
        _require(isinstance(result.sequence_id, str) and bool(result.sequence_id), "identity.sequence_id is empty")
        for field in ("token_position", "candidate", "competitor"):
            observed = getattr(result, field)
            _require(
                isinstance(observed, int) and not isinstance(observed, bool) and observed >= 0,
                f"identity.{field} is invalid",
            )
        _require(result.candidate != result.competitor, "candidate equals competitor")
        return result

    def mapping(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class _FactoryPolicy:
    model_path: Path
    expected_model_sha256: str
    expected_model_bytes: int
    expected_source_commit: str
    expected_trace_sha256: str
    expected_graph_sha256: str
    expected_llama_cpp_commit: str
    expected_sequence_id: str
    expected_token_position: int
    expected_candidate: int
    expected_competitor: int
    output_width: int
    down_width: int
    selected_experts: int
    experts_per_layer: int
    genuine: bool
    confine_artifacts_to_work_dir: bool

    def validate_identity(self, identity: FactoryIdentity) -> None:
        expected = {
            "source_commit": self.expected_source_commit,
            "model_sha256": self.expected_model_sha256,
            "trace_manifest_sha256": self.expected_trace_sha256,
            "graph_sha256": self.expected_graph_sha256,
            "llama_cpp_commit": self.expected_llama_cpp_commit,
            "sequence_id": self.expected_sequence_id,
            "token_position": self.expected_token_position,
            "candidate": self.expected_candidate,
            "competitor": self.expected_competitor,
        }
        for field, wanted in expected.items():
            if getattr(identity, field) != wanted:
                raise OracleFactoryError(
                    f"identity.{field} differs: {getattr(identity, field)!r} != {wanted!r}"
                )


_GENUINE_POLICY_REGISTRY: dict[int, "weakref.ReferenceType[_FactoryPolicy]"] = {}


def _production_policy(identity: FactoryIdentity) -> _FactoryPolicy:
    model_resolved = MODEL_PATH.resolve(strict=True)
    head = run_git("rev-parse", "HEAD").stdout.strip()
    if identity.implementation_commit != head:
        raise OracleFactoryError(
            "identity.implementation_commit is not the checked-out implementation commit"
        )
    ancestor = run_git(
        "merge-base", "--is-ancestor", RESOLVED_SOURCE_COMMIT, head, check=False
    )
    if ancestor.returncode != 0:
        raise OracleFactoryError("implementation commit is not descended from the source commit")
    repository_root = WORK_DIR.parents[1]
    factory_relative = Path(__file__).resolve().relative_to(repository_root).as_posix()
    if run_git("ls-files", "--error-unmatch", factory_relative, check=False).returncode != 0:
        raise OracleFactoryError("genuine factory implementation is not tracked at HEAD")
    if run_git("diff", "--quiet", head, "--", factory_relative, check=False).returncode != 0:
        raise OracleFactoryError("genuine factory implementation differs from committed HEAD")
    policy = _FactoryPolicy(
        model_path=model_resolved,
        expected_model_sha256=MODEL_SHA256,
        expected_model_bytes=MODEL_BYTES,
        expected_source_commit=RESOLVED_SOURCE_COMMIT,
        expected_trace_sha256=TRACE_MANIFEST_SHA256,
        expected_graph_sha256=GRAPH_SHA256,
        expected_llama_cpp_commit=LLAMA_CPP_COMMIT,
        expected_sequence_id=SEQUENCE_ID,
        expected_token_position=TOKEN_POSITION,
        expected_candidate=CANDIDATE,
        expected_competitor=COMPETITOR,
        output_width=2048,
        down_width=512,
        selected_experts=8,
        experts_per_layer=256,
        genuine=True,
        confine_artifacts_to_work_dir=True,
    )
    # A caller-created or dataclasses.replace()-mutated policy must not be able
    # to flip a controlled token into a genuine token.  The genuine entry point
    # registers the exact policy object it constructed after checking HEAD.
    _GENUINE_POLICY_REGISTRY[id(policy)] = weakref.ref(policy)
    return policy


def _require_exact_genuine_path(observed: Path, expected: Path, name: str) -> Path:
    """Reject redirection, symlinks, and coherent alternative genuine inputs."""

    try:
        observed_resolved = Path(observed).resolve(strict=True)
        expected_resolved = Path(expected).resolve(strict=True)
    except OSError as exc:
        raise ArtifactAuthenticationError(f"canonical genuine {name} is unavailable") from exc
    if observed_resolved != expected_resolved:
        raise ArtifactAuthenticationError(
            f"genuine {name} must use fixed canonical path {expected_resolved}"
        )
    if Path(observed).is_symlink() or observed_resolved.is_symlink():
        raise ArtifactAuthenticationError(f"canonical genuine {name} must not be a symlink")
    return observed_resolved


def _q8_modules() -> tuple[Any, Any]:
    package_root = WORK_DIR.parents[1] / "rankbounds_codex_pack_real_qwen_v2"
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    try:
        from rankbounds.q8_store import Q8Store, Q8_0_DTYPE
    except (ImportError, RuntimeError) as exc:  # pragma: no cover - installation failure
        raise ProjectionBindingError(f"authoritative Q8 reader is unavailable: {exc}") from exc
    return Q8Store, Q8_0_DTYPE


def derive_gguf_projection_binding(
    model_path: Path,
    layer: int,
    expert: int,
) -> dict[str, Any]:
    """Derive one down-expert binding directly from a GGUF tensor table/source bytes."""

    if layer not in LAYERS:
        raise ProjectionBindingError(f"layer {layer} is outside K=2")
    if isinstance(expert, bool) or not isinstance(expert, int) or expert < 0:
        raise ProjectionBindingError("expert ID is invalid")
    Q8Store, q8_dtype = _q8_modules()
    path = Path(model_path).resolve(strict=True)
    tensor_name = f"blk.{layer}.ffn_down_exps.weight"
    try:
        store = Q8Store(path)
        descriptor = store.tensor(tensor_name)
        with store.expert(descriptor, expert) as view:
            raw_blocks = np.ascontiguousarray(view.raw_blocks)
            scale_bits = np.ascontiguousarray(view.scale_bits)
            codes = np.ascontiguousarray(view.codes)
            _require(raw_blocks.dtype == q8_dtype, "Q8 source block dtype differs")
            _require(scale_bits.dtype == np.dtype("<u2"), "Q8 source scale-bit dtype differs")
            _require(codes.dtype == np.dtype("int8"), "Q8 source code dtype differs")
            binding = {
                "layer": layer,
                "expert": expert,
                "projection": "down",
                "tensor_name": descriptor.name,
                "ggml_type": descriptor.type_name,
                "ggml_type_id": int(descriptor.ggml_type),
                "gguf_tensor_index": int(descriptor.index),
                "gguf_tensor_dimensions": [int(item) for item in descriptor.dimensions],
                "gguf_tensor_data_offset": int(descriptor.data_offset),
                "gguf_tensor_relative_offset": int(descriptor.relative_offset),
                "gguf_tensor_absolute_offset": int(descriptor.absolute_offset),
                "expert_relative_offset": int(expert * view.expert_nbytes),
                "expert_absolute_offset": int(view.absolute_offset),
                "expert_encoded_bytes": int(view.expert_nbytes),
                "logical_shape": [int(view.output_size), int(view.input_size)],
                "blocks_per_row": int(view.blocks_per_row),
                "q8_block_elements": Q8_BLOCK_ELEMENTS,
                "q8_block_bytes": Q8_BLOCK_BYTES,
                "scale_source_dtype": "binary16_le_bits_uint16",
                "codes_source_dtype": "int8",
                "source_expert_sha256": hashlib.sha256(
                    memoryview(raw_blocks).cast("B")
                ).hexdigest(),
                "source_scale_bits_sha256": array_sha256(scale_bits),
                "source_codes_sha256": array_sha256(codes),
                "source_block_array_sha256": array_sha256(raw_blocks),
                "layout": "expert,output,input;GGML_ne0_input_contiguous",
                "transposed": False,
            }
    except (KeyError, IndexError, OSError, ValueError) as exc:
        raise ProjectionBindingError(
            f"cannot bind GGUF down projection layer={layer} expert={expert}: {exc}"
        ) from exc
    binding["binding_sha256"] = canonical_json_sha256(binding)
    return binding


def _verify_projection_inventory(
    *,
    model_path: Path,
    declared: object,
    selected: set[tuple[int, int]],
) -> tuple[Mapping[str, Any], ...]:
    if not isinstance(declared, list):
        raise ProjectionBindingError("manifest.gguf_projection_bindings must be a list")
    observed: dict[tuple[int, int], Mapping[str, Any]] = {}
    for index, item in enumerate(declared):
        if not isinstance(item, Mapping):
            raise ProjectionBindingError(f"projection binding {index} is not an object")
        layer = item.get("layer")
        expert = item.get("expert")
        if isinstance(layer, bool) or not isinstance(layer, int):
            raise ProjectionBindingError(f"projection binding {index} layer is invalid")
        if isinstance(expert, bool) or not isinstance(expert, int):
            raise ProjectionBindingError(f"projection binding {index} expert is invalid")
        key = (layer, expert)
        if key in observed:
            raise ProjectionBindingError(f"duplicate GGUF projection binding {key}")
        derived = derive_gguf_projection_binding(model_path, layer, expert)
        if dict(item) != derived:
            raise ProjectionBindingError(
                f"GGUF projection binding differs from source tensor bytes/offset: layer={layer} expert={expert}"
            )
        observed[key] = MappingProxyType(dict(derived))
    if set(observed) != selected:
        missing = sorted(selected - set(observed))
        extra = sorted(set(observed) - selected)
        raise ProjectionBindingError(
            f"selected GGUF projection inventory differs; missing={missing}, extra={extra}"
        )
    return tuple(observed[key] for key in sorted(observed))


def _artifact_identity(document: Mapping[str, Any], field: str) -> Any:
    if field in document:
        return document[field]
    for container_name in ("identity", "binding"):
        container = document.get(container_name)
        if isinstance(container, Mapping) and field in container:
            return container[field]
    return None


def _require_artifact_identity(
    document: Mapping[str, Any],
    identity: FactoryIdentity,
    fields: Sequence[str],
    artifact_name: str,
) -> None:
    aliases = {
        "source_commit": ("source_commit", "resolved_source_commit"),
        "model_sha256": ("model_sha256", "model_sha"),
        "trace_manifest_sha256": ("trace_manifest_sha256", "trace_sha256", "trace_sha"),
    }
    for field in fields:
        expected = getattr(identity, field)
        candidates = aliases.get(field, (field,))
        observed = None
        for candidate in candidates:
            observed = _artifact_identity(document, candidate)
            if observed is not None:
                break
        if observed != expected:
            raise ArtifactAuthenticationError(
                f"{artifact_name} {field} differs or is absent"
            )


def _validate_gate_a0(document: Mapping[str, Any], identity: FactoryIdentity) -> None:
    _require(document.get("schema") == GATE_A0_SCHEMA, "Gate A0 schema differs")
    _require(document.get("gate_a0_pass") is True, "Gate A0 did not pass")
    for field in ("exact_check_failures", "negative_control_failures", "route_audit_failures"):
        _require(document.get(field) in ([], ()), f"Gate A0 {field} is nonempty")
    _require(document.get("held_out_status") == "closed", "Gate A0 held-out status is not closed")
    _require_artifact_identity(
        document,
        identity,
        ("source_commit", "model_sha256", "trace_manifest_sha256", "llama_cpp_commit"),
        "Gate A0",
    )


def _validate_gate_a1(document: Mapping[str, Any], identity: FactoryIdentity) -> None:
    _require(document.get("schema") == GATE_A1_SCHEMA, "Gate A1 schema differs")
    _require(document.get("gate_a1_pass") is True, "Gate A1 did not pass")
    _require(int(document.get("failed_boundary_count", -1)) == 0, "Gate A1 has failed boundaries")
    _require(document.get("negative_controls_all_rejected") is True, "Gate A1 negative controls were not all rejected")
    _require(document.get("heldout_opened") is False, "Gate A1 opened held-out data")
    source = _artifact_identity(document, "source_commit")
    if source is not None:
        _require(source == identity.source_commit, "Gate A1 source commit differs")


def _validate_cache_alignment(document: Mapping[str, Any], identity: FactoryIdentity) -> None:
    _require(document.get("schema") in CACHE_ALIGNMENT_SCHEMAS, "cache alignment schema differs")
    passed = document.get(
        "cache_forward_alignment_pass", document.get("cache_alignment_pass")
    )
    if passed is None:
        passed = document.get("status") == "pass"
    _require(passed is True, "cache-forward alignment did not pass")
    _require(
        document.get("f0_nominal_surrogate_aligned_for_vjp") is True,
        "F0 was not authorized as the aligned nominal surrogate",
    )
    _require(document.get("literal_fp16_cast_derivative_claimed") is False, "cache artifact claims a derivative through the FP16 cast")
    _require(document.get("straight_through_estimator_used") is False, "cache artifact uses a straight-through estimator")
    _require(document.get("heldout_opened") is False, "cache alignment opened held-out data")
    _require_artifact_identity(
        document,
        identity,
        (
            "source_commit",
            "model_sha256",
            "trace_manifest_sha256",
            "graph_sha256",
            "llama_cpp_commit",
            "sequence_id",
            "token_position",
            "candidate",
            "competitor",
        ),
        "cache alignment",
    )


def _validate_vjp_authorization(
    document: Mapping[str, Any],
    identity: FactoryIdentity,
    *,
    require_codec_identity: bool = True,
    prerequisite_binding_sha256: str | None = None,
) -> None:
    _require(document.get("schema") == VJP_AUTHORIZATION_SCHEMA, "VJP authorization schema differs")
    _require(document.get("status") == "pass", "VJP authorization status is not pass")
    _require(document.get("gate_a2_pass") is True, "Gate A2 did not pass")
    _require(document.get("thresholds_enabled") is True, "VJP thresholds are disabled")
    _require(document.get("scientific_prerequisites") is True, "VJP prerequisites are not scientific")
    _require(document.get("scientific_use_authorized") is True, "VJP is not authorized for scientific use")
    _require(document.get("inventory_missing") in ([], ()), "VJP inventory is missing adjoints")
    _require(document.get("inventory_unexpected") in ([], ()), "VJP inventory contains unexpected adjoints")
    _require(int(document.get("nonfinite_count", -1)) == 0, "VJP authorization contains nonfinite values")
    _require(int(document.get("boundary_count", -1)) == 6, "VJP boundary count differs")
    _require(int(document.get("random_direction_count_per_boundary", -1)) >= 16, "VJP random-direction inventory is too small")
    _require(int(document.get("sampled_coordinate_count_per_boundary", -1)) >= 16, "VJP coordinate inventory is too small")
    _require(document.get("literal_fp16_cast_derivative_claimed") is False, "VJP claims a derivative through the FP16 cast")
    _require(document.get("straight_through_estimator_used") is False, "VJP used a straight-through estimator")
    _require(document.get("held_out_status") == "closed", "VJP held-out status is not closed")
    identity_fields = [
        "source_commit",
        "model_sha256",
        "trace_manifest_sha256",
        "graph_sha256",
        "llama_cpp_commit",
        "sequence_id",
        "token_position",
        "candidate",
        "competitor",
    ]
    if require_codec_identity:
        identity_fields.append("base_model_codec_digest")
    _require_artifact_identity(
        document,
        identity,
        tuple(identity_fields),
        "VJP authorization",
    )
    if prerequisite_binding_sha256 is not None:
        _require(
            document.get("prerequisite_binding_sha256")
            == prerequisite_binding_sha256,
            "VJP authorization is not bound to the canonical genuine prerequisites",
        )
        try:
            from . import vjp_authorization as vjp_contract
        except ImportError:  # pragma: no cover
            import vjp_authorization as vjp_contract  # type: ignore
        expected_fd_count = (
            len(vjp_contract.REQUIRED_BOUNDARIES)
            * (vjp_contract.RANDOM_DIRECTION_COUNT + vjp_contract.SAMPLED_COORDINATE_COUNT)
            * len(vjp_contract.FINITE_DIFFERENCE_STEPS)
        )
        _require(
            document.get("threshold_contract") == dict(vjp_contract.THRESHOLD_CONTRACT)
            and document.get("required_boundaries") == list(vjp_contract.REQUIRED_BOUNDARIES)
            and document.get("finite_difference_steps")
            == list(vjp_contract.FINITE_DIFFERENCE_STEPS)
            and document.get("threshold_config_sha256")
            == vjp_contract.validate_threshold_contract()
            and int(document.get("finite_difference_record_count", -1))
            == expected_fd_count,
            "VJP threshold/step/boundary contract differs",
        )
        q_bindings = document.get("q_selected_bindings")
        _require(
            isinstance(q_bindings, Mapping)
            and set(q_bindings) == {"layer38", "layer39"},
            "VJP q-selected binding inventory differs",
        )
        required_q_fields = {
            "route_ids_sha256",
            "captured_route_weights_raw_payload_sha256",
            "captured_route_weights_sha256",
            "q_aggregate_sha256",
            "q_selected_sha256",
            "source_dtype",
            "output_dtype",
            "route_weight_application_count",
        }
        for layer_name, item in q_bindings.items():
            _require(
                isinstance(item, Mapping)
                and set(item) == required_q_fields
                and item.get("source_dtype") == "float32"
                and item.get("output_dtype") == "float64"
                and item.get("route_weight_application_count") == 1
                and all(
                    _valid_sha256(item.get(field))
                    for field in required_q_fields
                    if field.endswith("sha256")
                ),
                f"VJP {layer_name} q-selected binding differs",
            )


def _validate_genuine_prerequisites(
    *,
    opened: Mapping[str, Mapping[str, Any]],
    hashes: Mapping[str, str],
    identity: FactoryIdentity,
    implementation_commit: str,
) -> None:
    """Validate direct canonical A0/A1/cache/A2 evidence, never wrappers."""

    try:
        from . import replay_authorization
        from .vjp_authorization import authenticate_prerequisite_paths
    except ImportError:  # pragma: no cover - direct script invocation
        import replay_authorization  # type: ignore
        from vjp_authorization import authenticate_prerequisite_paths  # type: ignore

    binding = authenticate_prerequisite_paths(
        gate_a0_path=GENUINE_PREREQUISITE_PATHS["gate_a0"],
        gate_a1_path=GENUINE_PREREQUISITE_PATHS["gate_a1"],
        cache_alignment_path=GENUINE_PREREQUISITE_PATHS["cache_alignment"],
        cache_authorization_path=GENUINE_PREREQUISITE_PATHS["cache_authorization"],
    )
    binding.validate(require_scientific=True)
    _require(
        binding.implementation_commit == implementation_commit,
        "canonical prerequisite implementation is not current committed HEAD",
    )
    expected_hashes = {
        "gate_a0": binding.gate_a0_artifact_sha256,
        "gate_a1": binding.gate_a1_artifact_sha256,
        "cache_alignment": binding.cache_alignment_artifact_sha256,
        "cache_authorization": binding.cache_authorization_artifact_sha256,
    }
    for name, expected in expected_hashes.items():
        if hashes.get(name) != expected:
            raise ArtifactAuthenticationError(
                f"canonical {name} differs from independently authenticated prerequisite binding"
            )

    # Reapply the pre-frozen cache decision to the direct measurement.  This
    # makes a substituted pass-wrapper insufficient even at the canonical path.
    recomputed_cache = replay_authorization.authorize_cache_alignment(
        measurement_path=GENUINE_PREREQUISITE_PATHS["cache_alignment"],
        freeze_path=replay_authorization.CACHE_FREEZE_PATH,
    )
    declared_cache = dict(opened["cache_authorization"])
    for label, value in (
        ("declared", declared_cache),
        ("recomputed", recomputed_cache),
    ):
        declared_digest = value.pop("decision_content_sha256", None)
        if declared_digest != canonical_json_sha256(value):
            raise ArtifactAuthenticationError(
                f"{label} cache authorization content hash differs"
            )
        value.pop("generated_utc", None)
    if recomputed_cache != declared_cache:
        raise ArtifactAuthenticationError(
            "canonical cache authorization differs from independently reapplied frozen decision"
        )

    _validate_gate_a0(opened["gate_a0"], identity)
    _validate_gate_a1(opened["gate_a1"], identity)
    _validate_vjp_authorization(
        opened["vjp_authorization"],
        identity,
        require_codec_identity=False,
        prerequisite_binding_sha256=binding.binding_sha256,
    )
    _validate_genuine_vjp_run_inventory(
        authorization=opened["vjp_authorization"],
        authorization_sha256=hashes["vjp_authorization"],
        prerequisite_binding_sha256=binding.binding_sha256,
    )


def _validate_genuine_vjp_run_inventory(
    *,
    authorization: Mapping[str, Any],
    authorization_sha256: str,
    prerequisite_binding_sha256: str,
) -> None:
    """Authenticate canonical A2 summary, provenance, manifest, and six checkpoints."""

    try:
        from . import vjp_authorization as vjp_contract
        from . import vjp_runner
    except ImportError:  # pragma: no cover
        import vjp_authorization as vjp_contract  # type: ignore
        import vjp_runner  # type: ignore

    summary_path = GENUINE_VJP_RUN_DIR / "summary.json"
    provenance_path = GENUINE_VJP_RUN_DIR / "provenance.json"
    checkpoint_dir = GENUINE_VJP_RUN_DIR / "checkpoints"
    manifest_path = checkpoint_dir / "manifest.json"
    run_summary, run_summary_sha = _read_stable_json(
        summary_path, confined_to_work_dir=True
    )
    if run_summary_sha != authorization_sha256 or run_summary != dict(authorization):
        raise ArtifactAuthenticationError(
            "canonical A2 top artifact is not byte/content identical to run summary"
        )
    provenance, _ = _read_stable_json(provenance_path, confined_to_work_dir=True)
    manifest, manifest_sha = _read_stable_json(
        manifest_path, confined_to_work_dir=True
    )
    if provenance.get("checkpoint_manifest_sha256") != manifest_sha:
        raise ArtifactAuthenticationError("A2 provenance checkpoint-manifest hash differs")
    if provenance.get("implementation_commit") != run_git(
        "rev-parse", "HEAD"
    ).stdout.strip():
        raise ArtifactAuthenticationError("A2 provenance implementation differs from HEAD")
    if (
        provenance.get("prerequisite_binding_sha256")
        != prerequisite_binding_sha256
        or provenance.get("threshold_config_sha256")
        != authorization.get("threshold_config_sha256")
        or provenance.get("source_harness_binding_sha256")
        != authorization.get("source_harness_binding_sha256")
    ):
        raise ArtifactAuthenticationError("A2 provenance prerequisite/threshold/harness binding differs")
    declared_manifest_hash = manifest.get("manifest_content_sha256")
    manifest_content = dict(manifest)
    manifest_content.pop("manifest_content_sha256", None)
    _require(
        declared_manifest_hash == canonical_json_sha256(manifest_content),
        "A2 checkpoint manifest content hash differs",
    )
    expected_names = [
        vjp_runner._checkpoint_filename(index, boundary)
        for index, boundary in enumerate(vjp_runner.REQUIRED_BOUNDARIES)
    ]
    records = manifest.get("checkpoints")
    if (
        manifest.get("schema") != vjp_runner.CHECKPOINT_MANIFEST_SCHEMA
        or manifest.get("boundary_order") != list(vjp_runner.REQUIRED_BOUNDARIES)
        or manifest.get("prerequisite_binding_sha256")
        != prerequisite_binding_sha256
        or manifest.get("source_harness_binding_sha256")
        != authorization.get("source_harness_binding_sha256")
        or manifest.get("threshold_config_sha256")
        != authorization.get("threshold_config_sha256")
        or manifest.get("held_out_status") != "closed"
        or not isinstance(records, list)
        or [item.get("filename") for item in records if isinstance(item, Mapping)]
        != expected_names
    ):
        raise ArtifactAuthenticationError("A2 checkpoint manifest inventory/binding differs")
    expected_q_binding_hash = vjp_runner._q_bindings_sha256(
        authorization.get("q_selected_bindings", {})
    )
    for index, (row, filename) in enumerate(zip(records, expected_names, strict=True)):
        if not isinstance(row, Mapping):
            raise ArtifactAuthenticationError("A2 checkpoint manifest row is malformed")
        checkpoint_path = checkpoint_dir / filename
        checkpoint, checkpoint_sha = _read_stable_json(
            checkpoint_path, confined_to_work_dir=True
        )
        if (
            checkpoint_sha != row.get("sha256")
            or checkpoint_path.stat().st_size != row.get("bytes")
            or checkpoint.get("schema") != vjp_runner.CHECKPOINT_SCHEMA
            or checkpoint.get("boundary_index") != index
            or checkpoint.get("boundary_id") != vjp_runner.REQUIRED_BOUNDARIES[index]
            or checkpoint.get("complete") is not True
            or checkpoint.get("held_out_status") != "closed"
        ):
            raise ArtifactAuthenticationError(f"A2 checkpoint differs: {filename}")
        content_hash = checkpoint.get("checkpoint_content_sha256")
        checkpoint_content = dict(checkpoint)
        checkpoint_content.pop("checkpoint_content_sha256", None)
        if content_hash != canonical_json_sha256(checkpoint_content):
            raise ArtifactAuthenticationError(f"A2 checkpoint content hash differs: {filename}")
        checkpoint_binding = checkpoint.get("bindings")
        if (
            not isinstance(checkpoint_binding, Mapping)
            or checkpoint_binding.get("binding_sha256")
            != canonical_json_sha256(
                {key: value for key, value in checkpoint_binding.items() if key != "binding_sha256"}
            )
            or checkpoint_binding.get("prerequisite_binding_sha256")
            != prerequisite_binding_sha256
            or checkpoint_binding.get("source_harness_binding_sha256")
            != authorization.get("source_harness_binding_sha256")
            or checkpoint_binding.get("threshold_config_sha256")
            != authorization.get("threshold_config_sha256")
            or checkpoint_binding.get("q_selected_bindings_sha256")
            != expected_q_binding_hash
        ):
            raise ArtifactAuthenticationError(f"A2 checkpoint binding differs: {filename}")
        try:
            summary, finite_difference_records, torch_record = (
                vjp_runner._rehydrate_checkpoint(
                    path=checkpoint_path,
                    boundary_index=index,
                    boundary_id=vjp_runner.REQUIRED_BOUNDARIES[index],
                    expected_bindings=checkpoint_binding,
                )
            )
        except Exception as exc:
            raise ArtifactAuthenticationError(
                f"A2 checkpoint scientific record validation failed: {filename}"
            ) from exc
        if (
            not summary.passed
            or summary.missing_adjoint
            or summary.nonfinite_count != 0
            or torch_record.status != "pass"
            or torch_record.nonfinite_count != 0
        ):
            raise ArtifactAuthenticationError(
                f"A2 checkpoint contains a failed derivative audit: {filename}"
            )
        for record in finite_difference_records:
            if record.numeric_derivative is None or record.nonfinite:
                raise ArtifactAuthenticationError(
                    f"A2 checkpoint contains an unavailable derivative: {filename}"
                )
            expected_absolute = abs(
                record.numeric_derivative - record.analytic_derivative
            )
            expected_relative_defined = record.analytic_derivative != 0.0
            expected_relative = (
                expected_absolute / abs(record.analytic_derivative)
                if expected_relative_defined
                else None
            )
            if (
                record.absolute_error != expected_absolute
                or record.true_relative_defined != expected_relative_defined
                or record.true_relative_error != expected_relative
            ):
                raise ArtifactAuthenticationError(
                    f"A2 checkpoint derivative error fields are inconsistent: {filename}"
                )
            if record.selected_step:
                threshold = (
                    vjp_contract.RANDOM_DIRECTION_MAX_RELATIVE_ERROR
                    if record.check_kind == "random_direction"
                    else vjp_contract.SAMPLED_COORDINATE_MAX_RELATIVE_ERROR
                )
                if not vjp_contract._selected_pass(record, threshold):
                    raise ArtifactAuthenticationError(
                        f"A2 checkpoint selected derivative exceeds threshold: {filename}"
                    )


def _authenticate_prerequisites(
    *,
    manifest: Mapping[str, Any],
    identity: FactoryIdentity,
    paths: Mapping[str, Path],
    confined_to_work_dir: bool,
    genuine: bool = False,
    implementation_commit: str | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    expected_names = {
        "gate_a0",
        "gate_a1",
        "cache_alignment",
        "vjp_authorization",
        *({"cache_authorization"} if genuine else set()),
    }
    if set(paths) != expected_names:
        raise ArtifactAuthenticationError(
            f"prerequisite path inventory differs: {sorted(set(paths))}"
        )
    references = manifest.get("prerequisite_artifacts")
    if not isinstance(references, Mapping) or set(references) != expected_names:
        raise ArtifactAuthenticationError("manifest prerequisite-artifact inventory differs")
    opened: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    for name in sorted(expected_names):
        reference = references[name]
        if not isinstance(reference, Mapping):
            raise ArtifactAuthenticationError(f"manifest prerequisite {name} is not an object")
        expected_sha = _require_sha256(reference.get("sha256"), f"prerequisite_artifacts.{name}.sha256")
        document, observed_sha = _read_stable_json(
            paths[name], confined_to_work_dir=confined_to_work_dir
        )
        if observed_sha != expected_sha:
            raise ArtifactAuthenticationError(f"{name} artifact SHA-256 differs")
        opened[name] = document
        hashes[name] = observed_sha

    if genuine:
        _require(implementation_commit is not None, "genuine implementation commit is absent")
        _validate_genuine_prerequisites(
            opened=opened,
            hashes=hashes,
            identity=identity,
            implementation_commit=implementation_commit,
        )
    else:
        _validate_gate_a0(opened["gate_a0"], identity)
        _validate_gate_a1(opened["gate_a1"], identity)
        _validate_cache_alignment(opened["cache_alignment"], identity)
        _validate_vjp_authorization(opened["vjp_authorization"], identity)
    return opened, hashes


@dataclass(frozen=True)
class _AuthenticatedRecord:
    arrays: Mapping[str, np.ndarray]
    payload_sha256: str
    array_sha256: Mapping[str, str]


def _load_record(
    *,
    root: Path,
    reference: object,
    policy: _FactoryPolicy,
    identity: FactoryIdentity,
    gate_a0: Mapping[str, Any],
    vjp: Mapping[str, Any],
) -> _AuthenticatedRecord:
    if not isinstance(reference, Mapping):
        raise ArtifactAuthenticationError("manifest.record is absent")
    allowed_reference_keys = {"payload_file", "payload_sha256", "array_sha256"}
    if set(reference) != allowed_reference_keys:
        raise ArtifactAuthenticationError("manifest.record fields differ from the sealed schema")
    path = _safe_manifest_child(root, reference["payload_file"])
    if policy.genuine:
        _require_exact_genuine_path(path, GENUINE_RECORD_PATH, "oracle record")
    expected_payload_sha = _require_sha256(reference["payload_sha256"], "record.payload_sha256")
    observed_payload_sha = sha256_file(path)
    if observed_payload_sha != expected_payload_sha:
        raise ArtifactAuthenticationError("oracle-record payload SHA-256 differs")
    declared_hashes = reference["array_sha256"]
    if not isinstance(declared_hashes, Mapping) or set(declared_hashes) != RECORD_ARRAY_NAMES:
        raise ArtifactAuthenticationError("oracle-record array hash inventory differs")
    for name, value in declared_hashes.items():
        _require_sha256(value, f"record.array_sha256.{name}")
    try:
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != RECORD_ARRAY_NAMES:
                raise ArtifactAuthenticationError(
                    f"oracle-record arrays differ; missing={sorted(RECORD_ARRAY_NAMES - set(archive.files))}, "
                    f"extra={sorted(set(archive.files) - RECORD_ARRAY_NAMES)}"
                )
            arrays = {name: np.ascontiguousarray(archive[name]) for name in archive.files}
    except (OSError, ValueError) as exc:
        if isinstance(exc, ArtifactAuthenticationError):
            raise
        raise ArtifactAuthenticationError(f"cannot open oracle-record archive: {exc}") from exc
    if sha256_file(path) != observed_payload_sha:
        raise ArtifactAuthenticationError("oracle-record payload changed while opened")

    for name, array in arrays.items():
        if array_sha256(array) != declared_hashes[name]:
            raise ArtifactAuthenticationError(f"oracle-record array SHA-256 differs: {name}")

    expected_dtypes = {
        "competitor_ids": np.dtype("int32"),
        "base_margins": np.dtype("float64"),
        **{
            f"layer{layer}_{role}": np.dtype(dtype)
            for layer in LAYERS
            for role, dtype in (
                ("expert_ids", "int32"),
                ("routing_weights", "float64"),
                ("x_down", "float32"),
                ("q_moe_aggregate", "float64"),
                ("q_selected_down_output", "float64"),
            )
        },
    }
    for name, expected_dtype in expected_dtypes.items():
        if arrays[name].dtype != expected_dtype:
            raise OracleFactoryError(
                f"oracle-record {name} dtype {arrays[name].dtype} != {expected_dtype}"
            )
        if np.issubdtype(expected_dtype, np.floating) and not np.all(np.isfinite(arrays[name])):
            raise OracleFactoryError(f"oracle-record {name} contains nonfinite values")

    competitors = arrays["competitor_ids"]
    base_margins = arrays["base_margins"]
    _require(competitors.ndim == 1 and competitors.size > 0, "competitor_ids shape is invalid")
    _require(base_margins.shape == competitors.shape, "base_margins shape differs")
    _require(len(set(map(int, competitors))) == competitors.size, "competitor IDs are duplicated")
    _require(int(competitors[0]) == identity.competitor, "first competitor identity differs")
    _require(identity.candidate not in set(map(int, competitors)), "candidate occurs among competitors")

    for layer in LAYERS:
        experts = arrays[f"layer{layer}_expert_ids"]
        weights = arrays[f"layer{layer}_routing_weights"]
        x_down = arrays[f"layer{layer}_x_down"]
        q_aggregate = arrays[f"layer{layer}_q_moe_aggregate"]
        q_selected = arrays[f"layer{layer}_q_selected_down_output"]
        _require(experts.shape == (policy.selected_experts,), f"layer {layer} route shape differs")
        _require(weights.shape == experts.shape, f"layer {layer} route-weight shape differs")
        _require(x_down.shape == (policy.selected_experts, policy.down_width), f"layer {layer} captured x_down shape differs")
        _require(q_aggregate.shape == (competitors.size, policy.output_width), f"layer {layer} q aggregate shape differs")
        _require(q_selected.shape == (competitors.size, policy.selected_experts, policy.output_width), f"layer {layer} q selected shape differs")
        _require(len(set(map(int, experts))) == experts.size, f"layer {layer} routes contain duplicates")
        _require(np.all((experts >= 0) & (experts < policy.experts_per_layer)), f"layer {layer} route is outside expert inventory")
        _require(np.all(weights >= 0.0), f"layer {layer} route weight is negative")
        expected_selected = np.multiply(
            q_aggregate[:, None, :], weights[None, :, None], dtype=np.float64
        )
        if not (
            q_selected.shape == expected_selected.shape
            and q_selected.dtype == expected_selected.dtype
            and q_selected.tobytes(order="C") == expected_selected.tobytes(order="C")
        ):
            raise OracleFactoryError(
                f"layer {layer} q_selected != route_weight * q_aggregate bit-exact; route weight must be applied exactly once"
            )

    if not policy.genuine:
        # Controlled fixtures retain explicit cross-artifact inventories.  The
        # real A0/A2 artifacts intentionally contain no caller-added record
        # hashes; genuine mode rederives every array below instead.
        a0_inventory = gate_a0.get("record_exact_input_array_sha256")
        if not isinstance(a0_inventory, Mapping) or set(a0_inventory) != EXACT_INPUT_ARRAY_NAMES:
            raise ArtifactAuthenticationError("Gate A0 exact-input array binding inventory differs")
        expected_a0 = {name: declared_hashes[name] for name in EXACT_INPUT_ARRAY_NAMES}
        if dict(a0_inventory) != expected_a0:
            raise ArtifactAuthenticationError(
                "routes, route weights, or captured materialized x_down differ from Gate A0 bindings"
            )

        vjp_inventory = vjp.get("record_oracle_array_sha256")
        if not isinstance(vjp_inventory, Mapping) or set(vjp_inventory) != VJP_ARRAY_NAMES:
            raise ArtifactAuthenticationError("VJP oracle-array binding inventory differs")
        expected_vjp = {name: declared_hashes[name] for name in VJP_ARRAY_NAMES}
        if dict(vjp_inventory) != expected_vjp:
            raise ArtifactAuthenticationError(
                "competitors, base margins, q aggregate, or q selected differ from VJP bindings"
            )

    frozen: dict[str, np.ndarray] = {}
    for name, array in arrays.items():
        copy = np.array(array, copy=True, order="C")
        copy.setflags(write=False)
        frozen[name] = copy
    return _AuthenticatedRecord(
        arrays=MappingProxyType(frozen),
        payload_sha256=observed_payload_sha,
        array_sha256=MappingProxyType({str(k): str(v) for k, v in declared_hashes.items()}),
    )


def _reconstruct_genuine_record_arrays(
    *, competitor_count: int, implementation_commit: str
) -> Mapping[str, np.ndarray]:
    """Rederive the sealed record from authenticated trace, F0, and GGUF."""

    try:
        from . import k2_down_geometry as geometry
    except ImportError:  # pragma: no cover - direct script invocation
        import k2_down_geometry as geometry  # type: ignore

    competitors, margins, q_by_layer, captured, q8_store, _ = (
        geometry._authenticate_and_extract(
            competitor_limit=competitor_count,
            new_experiment_head=implementation_commit,
        )
    )
    evaluation = geometry.evaluate_authenticated_geometry(
        competitors=competitors,
        nominal_margins=margins,
        q_aggregate_by_layer=q_by_layer,
        captured_inputs=captured,
        q8_store=q8_store,
    )
    arrays: dict[str, np.ndarray] = {
        "competitor_ids": np.ascontiguousarray(evaluation.competitors, dtype=np.int32),
        "base_margins": np.ascontiguousarray(
            evaluation.nominal_linearized_base_margins, dtype=np.float64
        ),
    }
    for layer in LAYERS:
        captured_layer = evaluation.captured_inputs[layer]
        weights64 = np.ascontiguousarray(
            captured_layer.route_weights.astype(np.float64, copy=False)
        )
        q = np.ascontiguousarray(evaluation.q_aggregate[layer], dtype=np.float64)
        q_selected = np.multiply(
            q[:, None, :], weights64[None, :, None], dtype=np.float64
        )
        arrays.update(
            {
                f"layer{layer}_expert_ids": np.ascontiguousarray(
                    captured_layer.routes, dtype=np.int32
                ),
                f"layer{layer}_routing_weights": weights64,
                f"layer{layer}_x_down": np.ascontiguousarray(
                    captured_layer.x_down, dtype=np.float32
                ),
                f"layer{layer}_q_moe_aggregate": q,
                f"layer{layer}_q_selected_down_output": q_selected,
            }
        )
    _require(set(arrays) == RECORD_ARRAY_NAMES, "reconstructed record inventory differs")
    return MappingProxyType(arrays)


def _verify_genuine_record_reconstruction(
    record: _AuthenticatedRecord, *, implementation_commit: str
) -> Mapping[str, str]:
    """Compare every dtype, shape, hash, and byte against authoritative replay."""

    reconstructed = _reconstruct_genuine_record_arrays(
        competitor_count=int(record.arrays["competitor_ids"].size),
        implementation_commit=implementation_commit,
    )
    if set(reconstructed) != RECORD_ARRAY_NAMES:
        raise ArtifactAuthenticationError("authoritative reconstruction inventory differs")
    hashes: dict[str, str] = {}
    for name in sorted(RECORD_ARRAY_NAMES):
        declared = np.asarray(record.arrays[name])
        authoritative = np.asarray(reconstructed[name])
        if declared.dtype != authoritative.dtype:
            raise ArtifactAuthenticationError(
                f"genuine record {name} dtype differs from authoritative reconstruction"
            )
        if declared.shape != authoritative.shape:
            raise ArtifactAuthenticationError(
                f"genuine record {name} shape differs from authoritative reconstruction"
            )
        authoritative_hash = array_sha256(authoritative)
        hashes[name] = authoritative_hash
        if (
            record.array_sha256[name] != authoritative_hash
            or array_sha256(declared) != authoritative_hash
            or declared.tobytes(order="C") != authoritative.tobytes(order="C")
        ):
            raise ArtifactAuthenticationError(
                f"genuine record {name} differs from authoritative trace/F0/model reconstruction"
            )
    # A2 is a pinned-competitor audit.  Bind its independently retained first
    # aggregate/selected adjoint slice directly to the Grade-B1 record.
    authorization, _ = _read_stable_json(
        GENUINE_PREREQUISITE_PATHS["vjp_authorization"],
        confined_to_work_dir=True,
    )
    q_bindings = authorization.get("q_selected_bindings")
    if not isinstance(q_bindings, Mapping):
        raise ArtifactAuthenticationError("A2 q-selected bindings are absent")
    try:
        from . import vjp_authorization
    except ImportError:  # pragma: no cover
        import vjp_authorization  # type: ignore
    for layer in LAYERS:
        binding = q_bindings.get(f"layer{layer}")
        if not isinstance(binding, Mapping):
            raise ArtifactAuthenticationError(f"A2 layer {layer} q binding is absent")
        aggregate = np.ascontiguousarray(
            record.arrays[f"layer{layer}_q_moe_aggregate"][0]
        )
        selected = np.ascontiguousarray(
            record.arrays[f"layer{layer}_q_selected_down_output"][0]
        )
        routes = np.ascontiguousarray(record.arrays[f"layer{layer}_expert_ids"])
        if (
            vjp_authorization._array_sha256(aggregate)
            != binding.get("q_aggregate_sha256")
            or vjp_authorization._array_sha256(selected)
            != binding.get("q_selected_sha256")
            or vjp_authorization._array_sha256(routes)
            != binding.get("route_ids_sha256")
        ):
            raise ArtifactAuthenticationError(
                f"genuine record layer {layer} pinned-competitor adjoint differs from A2"
            )
    return MappingProxyType(hashes)


@dataclass(frozen=True)
class AuthorizedOracleRecord:
    """A detached, read-only view returned only after token verification."""

    competitor_ids: np.ndarray
    base_margins: np.ndarray
    expert_ids: Mapping[int, np.ndarray]
    routing_weights: Mapping[int, np.ndarray]
    x_down: Mapping[int, np.ndarray]
    q_aggregate: Mapping[int, np.ndarray]
    q_selected: Mapping[int, np.ndarray]


@dataclass(frozen=True)
class _SealedState:
    authorization_sha256: str
    audit: Mapping[str, Any]
    record: _AuthenticatedRecord
    genuine: bool


_TOKEN_ISSUER = object()
_TOKEN_SECRET = secrets.token_bytes(32)
_TOKEN_REGISTRY: "weakref.WeakKeyDictionary[GenuineK2OracleToken, _SealedState]" = weakref.WeakKeyDictionary()


class GenuineK2OracleToken:
    """Opaque producer capability; ordinary callers cannot construct one."""

    __slots__ = ("_handle", "_seal", "_locked", "__weakref__")

    def __new__(cls, *args: object, **kwargs: object) -> "GenuineK2OracleToken":
        if kwargs.get("_issuer") is not _TOKEN_ISSUER:
            raise TokenAuthenticationError(
                "GenuineK2OracleToken has no caller-accessible constructor"
            )
        return super().__new__(cls)

    def __init__(self, *, _issuer: object, _handle: str, _seal: str) -> None:
        if _issuer is not _TOKEN_ISSUER:  # defensive; __new__ already checked
            raise TokenAuthenticationError("token issuer differs")
        object.__setattr__(self, "_handle", _handle)
        object.__setattr__(self, "_seal", _seal)
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_locked", False):
            raise TokenAuthenticationError("sealed token is immutable")
        object.__setattr__(self, name, value)

    def __copy__(self) -> "GenuineK2OracleToken":  # pragma: no cover - standard library hook
        raise TokenAuthenticationError("sealed token cannot be copied")

    def __deepcopy__(self, memo: object) -> "GenuineK2OracleToken":  # pragma: no cover
        raise TokenAuthenticationError("sealed token cannot be copied")

    def __reduce__(self) -> object:  # pragma: no cover - pickle hook
        raise TokenAuthenticationError("sealed token cannot be serialized")

    def __repr__(self) -> str:
        return "<GenuineK2OracleToken sealed>"


def _token_mac(handle: str, authorization_sha256: str) -> str:
    return hmac.new(
        _TOKEN_SECRET,
        f"{handle}|{authorization_sha256}".encode("ascii"),
        hashlib.sha256,
    ).hexdigest()


def _issue_token(state: _SealedState) -> GenuineK2OracleToken:
    handle = secrets.token_hex(32)
    seal = _token_mac(handle, state.authorization_sha256)
    token = GenuineK2OracleToken(_issuer=_TOKEN_ISSUER, _handle=handle, _seal=seal)
    _TOKEN_REGISTRY[token] = state
    return token


def _verify_token(token: object, *, require_genuine: bool = True) -> _SealedState:
    if type(token) is not GenuineK2OracleToken:
        raise TokenAuthenticationError("object is not an exact genuine K=2 token")
    state = _TOKEN_REGISTRY.get(token)
    if state is None:
        raise TokenAuthenticationError("token was not issued by the live factory registry")
    expected = _token_mac(token._handle, state.authorization_sha256)
    if not hmac.compare_digest(token._seal, expected):
        raise TokenAuthenticationError("token HMAC differs")
    if require_genuine and not state.genuine:
        raise TokenAuthenticationError("controlled token cannot authorize genuine science")
    return state


def token_audit(
    token: GenuineK2OracleToken, *, allow_controlled_test: bool = False
) -> dict[str, Any]:
    state = _verify_token(token, require_genuine=not allow_controlled_test)
    return json.loads(json.dumps(dict(state.audit), sort_keys=True))


def _readonly_copy(value: np.ndarray) -> np.ndarray:
    result = np.array(value, copy=True, order="C")
    result.setflags(write=False)
    return result


def open_authorized_record(
    token: GenuineK2OracleToken, *, allow_controlled_test: bool = False
) -> AuthorizedOracleRecord:
    """Open a detached record only after validating registry identity and HMAC."""

    state = _verify_token(token, require_genuine=not allow_controlled_test)
    arrays = state.record.arrays
    return AuthorizedOracleRecord(
        competitor_ids=_readonly_copy(arrays["competitor_ids"]),
        base_margins=_readonly_copy(arrays["base_margins"]),
        expert_ids=MappingProxyType(
            {layer: _readonly_copy(arrays[f"layer{layer}_expert_ids"]) for layer in LAYERS}
        ),
        routing_weights=MappingProxyType(
            {layer: _readonly_copy(arrays[f"layer{layer}_routing_weights"]) for layer in LAYERS}
        ),
        x_down=MappingProxyType(
            {layer: _readonly_copy(arrays[f"layer{layer}_x_down"]) for layer in LAYERS}
        ),
        q_aggregate=MappingProxyType(
            {layer: _readonly_copy(arrays[f"layer{layer}_q_moe_aggregate"]) for layer in LAYERS}
        ),
        q_selected=MappingProxyType(
            {layer: _readonly_copy(arrays[f"layer{layer}_q_selected_down_output"]) for layer in LAYERS}
        ),
    )


def _authorize(
    *,
    manifest_path: Path,
    expected_manifest_sha256: str,
    prerequisite_paths: Mapping[str, Path],
    policy: _FactoryPolicy,
) -> GenuineK2OracleToken:
    if policy.genuine:
        registered = _GENUINE_POLICY_REGISTRY.get(id(policy))
        if registered is None or registered() is not policy:
            raise TokenAuthenticationError(
                "genuine authorization requires the exact hard-pinned factory policy"
            )
    expected_manifest_sha256 = _require_sha256(
        expected_manifest_sha256, "expected_manifest_sha256"
    )
    manifest, manifest_sha = _read_stable_json(
        manifest_path, confined_to_work_dir=policy.confine_artifacts_to_work_dir
    )
    if manifest_sha != expected_manifest_sha256:
        raise ArtifactAuthenticationError("oracle factory manifest SHA-256 differs")
    _forbid_decomposition_fields(manifest)
    _forbid_target_fields(manifest)
    _require(manifest.get("schema") == MANIFEST_SCHEMA, "oracle factory manifest schema differs")
    _require(manifest.get("evidence_grade") == EVIDENCE_GRADE, "oracle evidence grade differs")
    _require(manifest.get("heldout_opened") is False, "held-out data was opened")
    _require(manifest.get("complete_vocabulary_status") == COMPLETE_VOCABULARY_STATUS, "complete-vocabulary status differs")
    _require(manifest.get("q_boundary_contract") == Q_BOUNDARY_CONTRACT, "q aggregate boundary contract differs")
    _require(manifest.get("q_selected_contract") == Q_SELECTED_CONTRACT, "q selected contract differs")
    _require(manifest.get("x_down_contract") == X_DOWN_CONTRACT, "captured x_down contract differs")
    identity = FactoryIdentity.from_mapping(manifest.get("identity"))
    policy.validate_identity(identity)

    # All identities and pass statuses are authenticated before the NPZ record
    # is opened.  A malformed/missing identity therefore fails without
    # scientific record access.
    artifacts, artifact_hashes = _authenticate_prerequisites(
        manifest=manifest,
        identity=identity,
        paths=prerequisite_paths,
        confined_to_work_dir=policy.confine_artifacts_to_work_dir,
        genuine=policy.genuine,
        implementation_commit=identity.implementation_commit,
    )

    model_path = policy.model_path.resolve(strict=True)
    if policy.genuine and model_path != MODEL_PATH.resolve(strict=True):
        raise ArtifactAuthenticationError("factory model path is not the authoritative GGUF")
    if model_path.stat().st_size != policy.expected_model_bytes:
        raise ArtifactAuthenticationError("model byte size differs")
    if sha256_file(model_path) != policy.expected_model_sha256:
        raise ArtifactAuthenticationError("model SHA-256 differs")

    root = Path(manifest_path).resolve().parent
    record = _load_record(
        root=root,
        reference=manifest.get("record"),
        policy=policy,
        identity=identity,
        gate_a0=artifacts["gate_a0"],
        vjp=artifacts["vjp_authorization"],
    )
    reconstructed_hashes: Mapping[str, str] | None = None
    if policy.genuine:
        # This model-scale replay is deliberately before projection binding,
        # state creation, registry insertion, and token issuance.  A coherent
        # caller-controlled NPZ/manifest cannot authorize scientific access.
        reconstructed_hashes = _verify_genuine_record_reconstruction(
            record, implementation_commit=identity.implementation_commit
        )
    selected = {
        (layer, int(expert))
        for layer in LAYERS
        for expert in record.arrays[f"layer{layer}_expert_ids"]
    }
    projection_bindings = _verify_projection_inventory(
        model_path=model_path,
        declared=manifest.get("gguf_projection_bindings"),
        selected=selected,
    )
    if sha256_file(model_path) != policy.expected_model_sha256:
        raise ArtifactAuthenticationError(
            "model changed while selected GGUF projections were being bound"
        )

    audit: dict[str, Any] = {
        "schema": TOKEN_AUDIT_SCHEMA,
        "authorization_status": (
            "authenticated_genuine_factory_token"
            if policy.genuine
            else "controlled_factory_token_not_scientific"
        ),
        "scientific_record_access_authorized": policy.genuine,
        "evidence_grade": EVIDENCE_GRADE if policy.genuine else "CONTROLLED_TEST_ONLY",
        "heldout_opened": False,
        "identity": identity.mapping(),
        "manifest_sha256": manifest_sha,
        "prerequisite_artifact_sha256": artifact_hashes,
        "record_payload_sha256": record.payload_sha256,
        "record_array_sha256": dict(record.array_sha256),
        "authoritative_reconstructed_array_sha256": (
            dict(reconstructed_hashes) if reconstructed_hashes is not None else None
        ),
        "all_record_arrays_authoritatively_reconstructed": policy.genuine,
        "base_model_codec_digest": identity.base_model_codec_digest,
        "projection_binding_count": len(projection_bindings),
        "gguf_projection_bindings": [dict(item) for item in projection_bindings],
        "q_selected_recomputed_bit_exact": True,
        "route_weight_application_count": 1,
        "captured_x_down_substitution_allowed": False,
        "caller_supplied_base_or_residual_allowed": False,
        "literal_fp16_cast_derivative_claimed": False,
        "straight_through_estimator_used": False,
        "model_reverified_by_factory": True,
        "model_reverified_after_projection_binding": True,
        "factory_implementation_sha256": sha256_file(Path(__file__)),
    }
    audit["authorization_sha256"] = canonical_json_sha256(audit)
    state = _SealedState(
        authorization_sha256=audit["authorization_sha256"],
        audit=MappingProxyType(audit),
        record=record,
        genuine=policy.genuine,
    )
    return _issue_token(state)


def authorize_genuine_oracle(
    *,
    manifest_path: Path,
    expected_manifest_sha256: str,
    gate_a0_path: Path,
    gate_a1_path: Path,
    cache_alignment_path: Path,
    cache_authorization_path: Path,
    vjp_authorization_path: Path,
) -> GenuineK2OracleToken:
    """Authenticate genuine inputs and issue the sole scientific proof token.

    No base/residual/replacement projection argument exists by design.  The
    manifest digest must be frozen outside the caller-controlled record, and
    every prerequisite digest is cross-bound inside that manifest.
    """

    # Read only enough manifest metadata to establish the pinned implementation
    # before constructing the genuine hard-pinned policy.  Record payloads are
    # not touched by this preflight.
    _require_exact_genuine_path(manifest_path, GENUINE_MANIFEST_PATH, "factory manifest")
    supplied_paths = {
        "gate_a0": gate_a0_path,
        "gate_a1": gate_a1_path,
        "cache_alignment": cache_alignment_path,
        "cache_authorization": cache_authorization_path,
        "vjp_authorization": vjp_authorization_path,
    }
    for name, expected in GENUINE_PREREQUISITE_PATHS.items():
        _require_exact_genuine_path(supplied_paths[name], expected, name)
    document, observed_sha = _read_stable_json(
        GENUINE_MANIFEST_PATH, confined_to_work_dir=True
    )
    if observed_sha != _require_sha256(expected_manifest_sha256, "expected_manifest_sha256"):
        raise ArtifactAuthenticationError("oracle factory manifest SHA-256 differs")
    identity = FactoryIdentity.from_mapping(document.get("identity"))
    policy = _production_policy(identity)
    return _authorize(
        manifest_path=GENUINE_MANIFEST_PATH,
        expected_manifest_sha256=expected_manifest_sha256,
        prerequisite_paths={
            **dict(GENUINE_PREREQUISITE_PATHS),
        },
        policy=policy,
    )


def _authorize_controlled_fixture(
    *,
    manifest_path: Path,
    expected_manifest_sha256: str,
    prerequisite_paths: Mapping[str, Path],
    policy: _FactoryPolicy,
) -> GenuineK2OracleToken:
    if policy.genuine:
        raise OracleFactoryError("controlled entry point refuses a genuine policy")
    return _authorize(
        manifest_path=manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
        prerequisite_paths=prerequisite_paths,
        policy=policy,
    )


__all__ = [
    "ArtifactAuthenticationError",
    "AuthorizedOracleRecord",
    "CACHE_ALIGNMENT_SCHEMAS",
    "EVIDENCE_GRADE",
    "GenuineK2OracleToken",
    "MANIFEST_SCHEMA",
    "OracleFactoryError",
    "ProjectionBindingError",
    "Q_BOUNDARY_CONTRACT",
    "Q_SELECTED_CONTRACT",
    "TOKEN_AUDIT_SCHEMA",
    "TokenAuthenticationError",
    "VJP_AUTHORIZATION_SCHEMA",
    "X_DOWN_CONTRACT",
    "array_sha256",
    "authorize_genuine_oracle",
    "derive_gguf_projection_binding",
    "open_authorized_record",
    "token_audit",
]
