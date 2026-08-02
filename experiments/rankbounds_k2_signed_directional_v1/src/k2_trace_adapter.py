"""Fail-closed metadata adapter for ordinal-qualified K=2 trace records.

This module validates trace *metadata*.  It deliberately has no tensor-payload
reader and never invents a value for a tensor which was not captured.  In
particular, duplicate graph tensor names are disambiguated by callback ordinal
rather than rejected or silently coalesced.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


class TraceSchemaError(ValueError):
    """Raised when trace metadata cannot be interpreted unambiguously."""


REPLAY_INPUT_CAPTURE_MAP_SCHEMA = "rankbounds-k2-replay-input-capture-map-v1"
REPLAY_INPUT_REQUIREMENTS_SCHEMA = (
    "rankbounds-k2-callback-invisible-input-requirements-v1"
)
REPLAY_INPUT_REQUIRED_ROLES = (
    "rope_position_input",
    "k_cache_write_indices",
    "v_cache_write_indices",
    "attention_kq_mask",
    "context_length",
)
REPLAY_INPUT_TENSOR_ROLES = REPLAY_INPUT_REQUIRED_ROLES[:-1]
REPLAY_INPUT_RECORDS_PER_TOKEN = 5
REPLAY_INPUT_PAYLOAD_BYTES_PER_TOKEN = 5_152
REPLAY_INPUT_CONTEXT_ENCODING = "little_endian_i64"
REPLAY_INPUT_CONTEXT_DEFINITION = (
    "one_past_text_rope_position_for_single_sequence_teacher_forced_batch1"
)
REPLAY_INPUT_ATTENTION_KV_EXTENT = 256
REPLAY_INPUT_ATTENTION_KV_EXTENT_DEFINITION = (
    "allocated_attention_mask_and_kv_cache_extent_not_logical_context_length"
)
REPLAY_INPUT_ROPE_CONTEXT_CROSS_CHECK = (
    "rope_positions_equal_p_p_p_zero_and_context_length_equals_p_plus_one"
)

_REPLAY_INPUT_TENSOR_EXPECTATIONS = {
    "rope_position_input": (
        "leaf_70",
        "NONE",
        "i32",
        (4, 1, 1, 1),
        (4, 16, 16, 16),
        16,
        "ROPE",
    ),
    "k_cache_write_indices": (
        "leaf_74",
        "NONE",
        "i64",
        (1, 1, 1, 1),
        (8, 8, 8, 8),
        8,
        "SET_ROWS",
    ),
    "v_cache_write_indices": (
        "leaf_76",
        "NONE",
        "i64",
        (512, 1, 1, 1),
        (8, 4096, 4096, 4096),
        4096,
        "SET_ROWS",
    ),
    "attention_kq_mask": (
        "attn_inp_kq_mask",
        "NONE",
        "f32",
        (256, 1, 1, 1),
        (4, 1024, 1024, 1024),
        1024,
        "SOFT_MAX",
    ),
}


def _integer(value: Any, field: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise TraceSchemaError(f"{field} must be an integer >= {minimum}")
    return value


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise TraceSchemaError(f"{field} must be a non-empty string")
    return value


def _vector4(value: Any, field: str, *, positive: bool) -> tuple[int, int, int, int]:
    if not isinstance(value, list) or len(value) != 4:
        raise TraceSchemaError(f"{field} must be a four-element JSON array")
    minimum = 1 if positive else 0
    result = tuple(_integer(item, f"{field}[{index}]", minimum=minimum) for index, item in enumerate(value))
    return result  # type: ignore[return-value]


@dataclass(frozen=True, order=True)
class SourceIdentity:
    """Metadata identity for one source edge of a captured graph node."""

    name: str
    operation: str
    dtype: str
    shape: tuple[int, int, int, int]
    byte_strides: tuple[int, int, int, int]

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any],
        field: str,
        *,
        allow_empty: bool = False,
    ) -> "SourceIdentity":
        if not isinstance(value, Mapping):
            raise TraceSchemaError(f"{field} must be an object")
        shape = _vector4(value.get("shape"), f"{field}.shape", positive=False)
        empty = any(dimension == 0 for dimension in shape)
        return cls(
            name=_text(value.get("name"), f"{field}.name"),
            operation=_text(value.get("operation"), f"{field}.operation"),
            dtype=_text(value.get("dtype"), f"{field}.dtype"),
            shape=shape,
            byte_strides=_vector4(
                value.get("byte_strides"),
                f"{field}.byte_strides",
                positive=not (allow_empty and empty),
            ),
        )


@dataclass(frozen=True, order=True)
class OrdinalTensorIdentity:
    """Stable identity for a captured tensor without relying on its name alone."""

    token_position: int
    callback_ask_ordinal: int
    local_graph_ordinal: int
    name: str
    operation: str
    dtype: str
    shape: tuple[int, int, int, int]
    byte_strides: tuple[int, int, int, int]
    sources: tuple[SourceIdentity, ...]

    @property
    def graph_signature(self) -> tuple[Any, ...]:
        """Identity expected to repeat from token to token in one graph."""

        return (
            self.local_graph_ordinal,
            self.name,
            self.operation,
            self.dtype,
            self.shape,
            self.byte_strides,
            self.sources,
        )


@dataclass(frozen=True)
class TensorMetadataRecord:
    identity: OrdinalTensorIdentity
    sequence_id: str
    semantic_role: str
    byte_count: int
    payload_file: str
    payload_offset: int
    payload_length: int
    payload_sha256: str
    layer: int | None


@dataclass(frozen=True)
class MetadataValidation:
    record_count: int
    token_positions: tuple[int, ...]
    records_per_token: tuple[tuple[int, int], ...]
    local_graph_ordinals: tuple[int, ...]
    duplicate_names_disambiguated: int
    stable_graph_signature: bool
    payload_files_opened: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_count": self.record_count,
            "token_positions": list(self.token_positions),
            "records_per_token": {str(position): count for position, count in self.records_per_token},
            "local_graph_ordinals": list(self.local_graph_ordinals),
            "duplicate_names_disambiguated": self.duplicate_names_disambiguated,
            "stable_graph_signature": self.stable_graph_signature,
            "payload_files_opened": list(self.payload_files_opened),
            "payload_values_read": 0,
        }


@dataclass(frozen=True, order=True)
class GraphTensorIdentity:
    """Exact identity of one ask=true node in a freshly enumerated graph."""

    local_graph_ordinal: int
    name: str
    operation: str
    dtype: str
    shape: tuple[int, int, int, int]
    byte_strides: tuple[int, int, int, int]
    sources: tuple[SourceIdentity, ...]
    byte_count: int
    layer: int | None

    @property
    def sources_identity_sha256(self) -> str:
        return source_identity_sha256(self.sources)

    @property
    def graph_identity_sha256(self) -> str:
        canonical = (
            "ranktrace-graph-identity-v1\n"
            f"{self.local_graph_ordinal}\n"
            f"{len(self.name.encode('utf-8'))}:{self.name}"
            f"{len(self.operation.encode('utf-8'))}:{self.operation}"
            f"{len(self.dtype.encode('utf-8'))}:{self.dtype}|"
            + ",".join(str(value) for value in self.shape)
            + ",|"
            + ",".join(str(value) for value in self.byte_strides)
            + ",|"
            + self.sources_identity_sha256
            + f"|{self.byte_count}|{self.layer}\n"
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_mapping(self) -> dict[str, Any]:
        return {
            "local_graph_ordinal": self.local_graph_ordinal,
            "name": self.name,
            "operation": self.operation,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "byte_strides": list(self.byte_strides),
            "source_tensors": [
                {
                    "name": source.name,
                    "operation": source.operation,
                    "dtype": source.dtype,
                    "shape": list(source.shape),
                    "byte_strides": list(source.byte_strides),
                }
                for source in self.sources
            ],
            "sources_identity_sha256": self.sources_identity_sha256,
            "graph_identity_sha256": self.graph_identity_sha256,
            "byte_count": self.byte_count,
            "layer": self.layer,
        }


@dataclass(frozen=True)
class GraphMetadataValidation:
    graph_sha256: str
    graph_node_count: int
    records: tuple[GraphTensorIdentity, ...]
    duplicate_name_multiplicities: tuple[tuple[str, int], ...]
    payload_values_read: int = 0

    def inventory(self) -> list[dict[str, Any]]:
        multiplicity = dict(self.duplicate_name_multiplicities)
        rows = []
        for identity in self.records:
            row = identity.to_mapping()
            row["name_multiplicity"] = multiplicity[identity.name]
            rows.append(row)
        return rows


def _length_prefixed(value: str) -> str:
    return f"{len(value.encode('utf-8'))}:{value}"


def source_identity_canonical(sources: Sequence[SourceIdentity]) -> bytes:
    """Canonical source-edge encoding shared with the Linux C++ backend."""

    parts = ["ranktrace-source-identity-v1\n"]
    for source in sources:
        parts.extend(
            (
                _length_prefixed(source.name),
                _length_prefixed(source.operation),
                _length_prefixed(source.dtype),
                "|",
                "".join(f"{value}," for value in source.shape),
                "|",
                "".join(f"{value}," for value in source.byte_strides),
                "\n",
            )
        )
    return "".join(parts).encode("utf-8")


def source_identity_sha256(sources: Sequence[SourceIdentity]) -> str:
    return hashlib.sha256(source_identity_canonical(sources)).hexdigest()


def parse_graph_metadata(record: Mapping[str, Any]) -> GraphTensorIdentity:
    sources_value = record.get("source_tensors")
    if not isinstance(sources_value, list):
        raise TraceSchemaError("source_tensors must be a JSON array")
    shape = _vector4(record.get("shape"), "shape", positive=False)
    empty = any(dimension == 0 for dimension in shape)
    byte_count = _integer(record.get("byte_count"), "byte_count")
    if empty != (byte_count == 0):
        raise TraceSchemaError(
            "graph tensor zero extent and zero byte_count must agree"
        )
    return GraphTensorIdentity(
        local_graph_ordinal=_integer(
            record.get("callback_ask_ordinal"), "callback_ask_ordinal"
        ),
        name=_text(record.get("name"), "name"),
        operation=_text(record.get("operation"), "operation"),
        dtype=_text(record.get("dtype"), "dtype"),
        shape=shape,
        byte_strides=_vector4(
            record.get("byte_strides"), "byte_strides", positive=not empty
        ),
        sources=tuple(
            SourceIdentity.from_mapping(
                source,
                f"source_tensors[{index}]",
                allow_empty=True,
            )
            for index, source in enumerate(sources_value)
        ),
        byte_count=byte_count,
        layer=(
            None
            if record.get("layer") is None
            else _integer(record.get("layer"), "layer")
        ),
    )


def read_and_validate_graph_jsonl(path: Path) -> GraphMetadataValidation:
    """Read a fresh graph enumeration and require consecutive unique ordinals."""

    resolved = path.resolve(strict=True)
    if not resolved.is_file() or resolved.is_symlink():
        raise TraceSchemaError(
            f"graph path must be a regular, non-symlink file: {resolved}"
        )
    raw = resolved.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    records: list[GraphTensorIdentity] = []
    for line_number, raw_line in enumerate(raw.splitlines(), start=1):
        if not raw_line:
            raise TraceSchemaError(f"blank graph JSONL record at line {line_number}")
        try:
            value = json.loads(raw_line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TraceSchemaError(
                f"invalid graph JSON at line {line_number}: {exc}"
            ) from exc
        if not isinstance(value, Mapping):
            raise TraceSchemaError(
                f"graph record at line {line_number} must be an object"
            )
        records.append(parse_graph_metadata(value))
    if not records:
        raise TraceSchemaError("graph enumeration contains no records")
    ordinals = [record.local_graph_ordinal for record in records]
    if ordinals != list(range(len(records))):
        raise TraceSchemaError(
            "graph callback ordinals must be unique, ordered, and consecutive from zero"
        )
    names: dict[str, int] = {}
    for record in records:
        names[record.name] = names.get(record.name, 0) + 1
    return GraphMetadataValidation(
        graph_sha256=digest,
        graph_node_count=len(records),
        records=tuple(records),
        duplicate_name_multiplicities=tuple(sorted(names.items())),
    )


def freeze_ordinal_capture_map(
    graph: GraphMetadataValidation,
    selection: Mapping[str, Any],
    *,
    model_sha256: str,
    llama_cpp_commit: str,
) -> dict[str, Any]:
    """Freeze full identities selected by ordinal plus pre-audited identity hash."""

    if selection.get("schema") != "rankbounds-k2-capture-selection-v1":
        raise TraceSchemaError("unexpected capture-selection schema")
    if selection.get("graph_sha256") != graph.graph_sha256:
        raise TraceSchemaError("capture selection was not made from this graph SHA-256")
    raw_entries = selection.get("entries")
    if not isinstance(raw_entries, list) or not raw_entries:
        raise TraceSchemaError("capture selection must contain entries")
    by_ordinal = {record.local_graph_ordinal: record for record in graph.records}
    selected: list[tuple[GraphTensorIdentity, str]] = []
    ordinals: set[int] = set()
    for index, entry in enumerate(raw_entries):
        if not isinstance(entry, Mapping):
            raise TraceSchemaError(f"selection entry {index} must be an object")
        ordinal = _integer(
            entry.get("local_graph_ordinal"),
            f"entries[{index}].local_graph_ordinal",
        )
        if ordinal in ordinals:
            raise TraceSchemaError(f"duplicate selected graph ordinal: {ordinal}")
        ordinals.add(ordinal)
        identity = by_ordinal.get(ordinal)
        if identity is None:
            raise TraceSchemaError(f"selected ordinal is absent from graph: {ordinal}")
        # Empty cache views are legitimate graph-enumeration metadata when the
        # prompt has no cached prefix.  They have no activation payload and
        # therefore cannot satisfy any scientific capture role.
        if identity.byte_count == 0 or any(dimension == 0 for dimension in identity.shape):
            raise TraceSchemaError(
                f"selected ordinal has an empty tensor payload: {ordinal}"
            )
        if entry.get("graph_identity_sha256") != identity.graph_identity_sha256:
            raise TraceSchemaError(
                f"selection identity SHA-256 mismatch at ordinal {ordinal}"
            )
        role = _text(entry.get("semantic_role"), f"entries[{index}].semantic_role")
        if (
            len(role) > 96
            or not role.replace("_", "a").isalnum()
            or role.lower() != role
        ):
            raise TraceSchemaError(
                f"entries[{index}].semantic_role must use lowercase letters, digits, and underscores"
            )
        selected.append((identity, role))
    selected.sort(key=lambda pair: pair[0].local_graph_ordinal)
    name_counts: dict[str, int] = {}
    for identity, _ in selected:
        name_counts[identity.name] = name_counts.get(identity.name, 0) + 1
    entries = []
    for identity, role in selected:
        entry = identity.to_mapping()
        entry.update(
            {
                "semantic_role": role,
                "expected_per_token": 1,
                "expected_name_multiplicity": name_counts[identity.name],
            }
        )
        entries.append(entry)
    return {
        "schema": "rankbounds-k2-ordinal-capture-map-v1",
        "selection_policy": "ordinal_name_op_dtype_shape_strides_sources",
        "name_only_selection": False,
        "graph_sha256": graph.graph_sha256,
        "graph_node_count": graph.graph_node_count,
        "model_sha256": model_sha256,
        "llama_cpp_commit": llama_cpp_commit,
        "entries": entries,
    }


def _sha256(value: Any, field: str) -> str:
    text = _text(value, field).lower()
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise TraceSchemaError(f"{field} must be a 64-digit SHA-256")
    return text


def _source_payload_byte_count(source: SourceIdentity) -> int:
    item_bytes = {"f32": 4, "i32": 4, "i64": 8}.get(source.dtype)
    if item_bytes is None:
        raise TraceSchemaError(
            f"unsupported replay-input source dtype for byte-span audit: {source.dtype}"
        )
    return item_bytes + sum(
        (dimension - 1) * stride
        for dimension, stride in zip(source.shape, source.byte_strides)
    )


def _canonical_replay_input_metadata(
    capture_map: Mapping[str, Any],
) -> tuple[tuple[str, str], ...]:
    """Validate and flatten the complete-suffix replay-input specification.

    Generic ordinal maps intentionally have no replay-input metadata.  Once a
    complete-suffix contract is attached, however, every field is mandatory
    and is cross-checked against the frozen consumer entries.  This prevents a
    backend from receiving a self-consistent but scientifically different
    sidecar specification.
    """

    suffix = capture_map.get("suffix_contract")
    if suffix is None:
        return ()
    if not isinstance(suffix, Mapping):
        raise TraceSchemaError("suffix_contract must be an object")
    if suffix.get("schema") != "rankbounds-k2-complete-suffix-selection-v1":
        raise TraceSchemaError("unexpected complete-suffix contract schema")
    replay = suffix.get("callback_invisible_replay_inputs")
    if not isinstance(replay, Mapping):
        raise TraceSchemaError("complete suffix is missing callback-invisible replay specs")
    expected_replay_keys = {
        "schema",
        "map_metadata_schema",
        "required_semantic_roles",
        "records_per_token",
        "payload_bytes_per_token",
        "capture_status",
        "replay_readiness",
        "metadata_position_or_shape_inference_allowed",
        "requirements",
        "rope_context_cross_check",
        "blocking_reason",
    }
    if set(replay) != expected_replay_keys:
        raise TraceSchemaError("callback-invisible replay spec fields changed or are incomplete")
    if replay.get("schema") != REPLAY_INPUT_REQUIREMENTS_SCHEMA:
        raise TraceSchemaError("unexpected callback-invisible replay-input schema")
    if replay.get("map_metadata_schema") != REPLAY_INPUT_CAPTURE_MAP_SCHEMA:
        raise TraceSchemaError("unexpected replay-input map-metadata schema")
    if tuple(replay.get("required_semantic_roles", ())) != REPLAY_INPUT_REQUIRED_ROLES:
        raise TraceSchemaError("replay-input semantic roles or canonical order changed")
    if replay.get("records_per_token") != REPLAY_INPUT_RECORDS_PER_TOKEN:
        raise TraceSchemaError("replay-input records_per_token must equal five")
    if replay.get("payload_bytes_per_token") != REPLAY_INPUT_PAYLOAD_BYTES_PER_TOKEN:
        raise TraceSchemaError("replay-input payload_bytes_per_token must equal 5152")
    if replay.get("capture_status") != "blocked_missing_backend_payloads":
        raise TraceSchemaError("unexpected replay-input capture status in frozen map")
    if replay.get("replay_readiness") != "blocked":
        raise TraceSchemaError("frozen map must not claim replay readiness")
    if replay.get("metadata_position_or_shape_inference_allowed") is not False:
        raise TraceSchemaError("replay-input inference must remain explicitly forbidden")
    if replay.get("rope_context_cross_check") != REPLAY_INPUT_ROPE_CONTEXT_CROSS_CHECK:
        raise TraceSchemaError("ROPE/context cross-check definition changed")
    _text(replay.get("blocking_reason"), "callback replay blocking_reason")

    entries_value = capture_map.get("entries")
    if not isinstance(entries_value, list) or not entries_value:
        raise TraceSchemaError("capture map has no entries")
    entries: dict[int, Mapping[str, Any]] = {}
    for entry_index, entry in enumerate(entries_value):
        if not isinstance(entry, Mapping):
            raise TraceSchemaError(f"capture-map entry {entry_index} is not an object")
        ordinal = _integer(
            entry.get("local_graph_ordinal"),
            f"entries[{entry_index}].local_graph_ordinal",
        )
        if ordinal in entries:
            raise TraceSchemaError(f"duplicate capture-map ordinal {ordinal}")
        entries[ordinal] = entry

    requirements_value = replay.get("requirements")
    if not isinstance(requirements_value, list):
        raise TraceSchemaError("replay-input requirements must be an array")
    observed_roles = [
        requirement.get("semantic_role") if isinstance(requirement, Mapping) else None
        for requirement in requirements_value
    ]
    if tuple(observed_roles) != REPLAY_INPUT_REQUIRED_ROLES:
        if len(set(observed_roles)) != len(observed_roles):
            raise TraceSchemaError("duplicate replay-input semantic-role spec")
        raise TraceSchemaError("replay-input specs are missing, changed, or out of order")
    requirements = {
        str(requirement["semantic_role"]): requirement
        for requirement in requirements_value
        if isinstance(requirement, Mapping)
    }

    metadata: list[tuple[str, str]] = [
        ("replay_input_schema", REPLAY_INPUT_CAPTURE_MAP_SCHEMA),
        ("replay_input_records_per_token", str(REPLAY_INPUT_RECORDS_PER_TOKEN)),
        (
            "replay_input_payload_bytes_per_token",
            str(REPLAY_INPUT_PAYLOAD_BYTES_PER_TOKEN),
        ),
        (
            "replay_input_required_semantic_roles",
            ",".join(REPLAY_INPUT_REQUIRED_ROLES),
        ),
    ]
    tensor_consumers: dict[str, tuple[int, str]] = {}
    tensor_payload_total = 0
    for role in REPLAY_INPUT_TENSOR_ROLES:
        requirement = requirements[role]
        expected_keys = {
            "semantic_role",
            "record_kind",
            "consumer_ordinal",
            "consumer_identity_sha256",
            "source_index",
            "source_tensor",
            "source_identity_sha256",
            "expected_per_token",
            "encoding",
            "payload_required",
            "capture_status",
        }
        if role == "rope_position_input":
            expected_keys.update(
                {
                    "verifier_consumer_ordinal",
                    "verifier_consumer_identity_sha256",
                }
            )
        if set(requirement) != expected_keys:
            raise TraceSchemaError(f"{role} replay-input spec fields changed or are incomplete")
        if requirement.get("record_kind") != "tensor_graph_input":
            raise TraceSchemaError(f"{role} record_kind must be tensor_graph_input")
        if requirement.get("source_index") != 1:
            raise TraceSchemaError(f"{role} source_index must equal one")
        if requirement.get("expected_per_token") != 1:
            raise TraceSchemaError(f"{role} expected_per_token must equal one")
        if requirement.get("encoding") != "raw_tensor_bytes":
            raise TraceSchemaError(f"{role} encoding must be raw_tensor_bytes")
        if requirement.get("payload_required") is not True:
            raise TraceSchemaError(f"{role} payload must remain required")
        if requirement.get("capture_status") != "blocked":
            raise TraceSchemaError(f"{role} frozen-map capture status changed")

        consumer_ordinal = _integer(
            requirement.get("consumer_ordinal"), f"{role}.consumer_ordinal"
        )
        consumer = entries.get(consumer_ordinal)
        if consumer is None:
            raise TraceSchemaError(f"{role} consumer ordinal is absent from capture map")
        consumer_hash = _sha256(
            requirement.get("consumer_identity_sha256"),
            f"{role}.consumer_identity_sha256",
        )
        if consumer_hash != consumer.get("graph_identity_sha256"):
            raise TraceSchemaError(f"{role} consumer identity differs from capture map")
        expected = _REPLAY_INPUT_TENSOR_EXPECTATIONS[role]
        if consumer.get("operation") != expected[6]:
            raise TraceSchemaError(f"{role} consumer operation changed")
        sources = consumer.get("source_tensors")
        if not isinstance(sources, list) or len(sources) <= 1:
            raise TraceSchemaError(f"{role} consumer has no authenticated source_index=1")
        source_mapping = requirement.get("source_tensor")
        if not isinstance(source_mapping, Mapping):
            raise TraceSchemaError(f"{role}.source_tensor must be an object")
        expected_source_keys = {
            "name",
            "operation",
            "dtype",
            "shape",
            "byte_strides",
            "byte_count",
        }
        if set(source_mapping) != expected_source_keys:
            raise TraceSchemaError(f"{role} source spec fields changed or are incomplete")
        source_without_bytes = {
            key: source_mapping[key]
            for key in ("name", "operation", "dtype", "shape", "byte_strides")
        }
        if source_without_bytes != sources[1]:
            raise TraceSchemaError(f"{role} source spec differs from consumer source_index=1")
        source = SourceIdentity.from_mapping(source_without_bytes, f"{role}.source_tensor")
        source_bytes = _integer(source_mapping.get("byte_count"), f"{role}.source_byte_count")
        if source_bytes != _source_payload_byte_count(source):
            raise TraceSchemaError(f"{role} source byte_count differs from strided span")
        if (
            source.name,
            source.operation,
            source.dtype,
            source.shape,
            source.byte_strides,
            source_bytes,
        ) != expected[:6]:
            raise TraceSchemaError(f"{role} authoritative source identity changed")
        source_hash = _sha256(
            requirement.get("source_identity_sha256"),
            f"{role}.source_identity_sha256",
        )
        if source_hash != source_identity_sha256((source,)):
            raise TraceSchemaError(f"{role} singleton source identity SHA-256 differs")

        prefix = f"replay_input_{role}"
        metadata.extend(
            (
                (f"{prefix}_consumer_ordinal", str(consumer_ordinal)),
                (f"{prefix}_consumer_identity_sha256", consumer_hash),
            )
        )
        if role == "rope_position_input":
            verifier_ordinal = _integer(
                requirement.get("verifier_consumer_ordinal"),
                f"{role}.verifier_consumer_ordinal",
            )
            if verifier_ordinal == consumer_ordinal:
                raise TraceSchemaError("ROPE verifier consumer must differ from capture consumer")
            verifier = entries.get(verifier_ordinal)
            if verifier is None or verifier.get("operation") != "ROPE":
                raise TraceSchemaError("ROPE verifier consumer is absent or changed")
            verifier_hash = _sha256(
                requirement.get("verifier_consumer_identity_sha256"),
                f"{role}.verifier_consumer_identity_sha256",
            )
            if verifier_hash != verifier.get("graph_identity_sha256"):
                raise TraceSchemaError("ROPE verifier consumer identity differs from capture map")
            verifier_sources = verifier.get("source_tensors")
            if not isinstance(verifier_sources, list) or len(verifier_sources) <= 1:
                raise TraceSchemaError("ROPE verifier lacks source_index=1")
            if verifier_sources[1] != source_without_bytes:
                raise TraceSchemaError("Q/K ROPE source_index=1 identities differ")
            metadata.extend(
                (
                    (f"{prefix}_verifier_consumer_ordinal", str(verifier_ordinal)),
                    (
                        f"{prefix}_verifier_consumer_identity_sha256",
                        verifier_hash,
                    ),
                )
            )
        metadata.extend(
            (
                (f"{prefix}_source_index", "1"),
                (f"{prefix}_source_name", source.name),
                (f"{prefix}_source_operation", source.operation),
                (f"{prefix}_source_dtype", source.dtype),
                (f"{prefix}_source_shape", ",".join(map(str, source.shape))),
                (
                    f"{prefix}_source_byte_strides",
                    ",".join(map(str, source.byte_strides)),
                ),
                (f"{prefix}_source_byte_count", str(source_bytes)),
                (f"{prefix}_source_identity_sha256", source_hash),
                (f"{prefix}_expected_per_token", "1"),
                (f"{prefix}_encoding", "raw_tensor_bytes"),
            )
        )
        tensor_consumers[role] = (consumer_ordinal, consumer_hash)
        tensor_payload_total += source_bytes

    context = requirements["context_length"]
    context_keys = {
        "semantic_role",
        "record_kind",
        "source_index",
        "source_tensor",
        "consumer_ordinals",
        "consumer_identities_sha256",
        "capture_anchor_ordinal",
        "capture_anchor_identity_sha256",
        "dtype",
        "shape",
        "byte_strides",
        "byte_count",
        "encoding",
        "definition",
        "attention_kv_extent",
        "attention_kv_extent_definition",
        "expected_per_token",
        "payload_required",
        "capture_status",
    }
    if set(context) != context_keys:
        raise TraceSchemaError("context_length replay-input spec fields changed or are incomplete")
    if context.get("record_kind") != "context_scalar":
        raise TraceSchemaError("context_length record_kind must be context_scalar")
    if context.get("source_index") is not None or context.get("source_tensor") is not None:
        raise TraceSchemaError("context_length must not claim a graph source tensor")
    expected_context_ordinals = [
        tensor_consumers[role][0]
        for role in (
            "k_cache_write_indices",
            "v_cache_write_indices",
            "attention_kq_mask",
        )
    ]
    if context.get("consumer_ordinals") != expected_context_ordinals:
        raise TraceSchemaError("context_length consumer ordinals changed")
    identities = context.get("consumer_identities_sha256")
    expected_identity_objects = [
        {
            "local_graph_ordinal": tensor_consumers[role][0],
            "graph_identity_sha256": tensor_consumers[role][1],
        }
        for role in (
            "k_cache_write_indices",
            "v_cache_write_indices",
            "attention_kq_mask",
        )
    ]
    if identities != expected_identity_objects:
        raise TraceSchemaError("context_length consumer identities changed")
    anchor_ordinal = tensor_consumers["attention_kq_mask"][0]
    anchor_hash = tensor_consumers["attention_kq_mask"][1]
    if context.get("capture_anchor_ordinal") != anchor_ordinal:
        raise TraceSchemaError("context_length capture anchor ordinal changed")
    if context.get("capture_anchor_identity_sha256") != anchor_hash:
        raise TraceSchemaError("context_length capture anchor identity changed")
    if context.get("dtype") != "i64":
        raise TraceSchemaError("context_length dtype must be i64")
    if context.get("shape") != [1, 1, 1, 1]:
        raise TraceSchemaError("context_length shape changed")
    if context.get("byte_strides") != [8, 8, 8, 8]:
        raise TraceSchemaError("context_length byte strides changed")
    if context.get("byte_count") != 8:
        raise TraceSchemaError("context_length byte count must equal eight")
    if context.get("encoding") != REPLAY_INPUT_CONTEXT_ENCODING:
        raise TraceSchemaError("context_length encoding changed")
    if context.get("definition") != REPLAY_INPUT_CONTEXT_DEFINITION:
        raise TraceSchemaError("context_length definition changed")
    if context.get("attention_kv_extent") != REPLAY_INPUT_ATTENTION_KV_EXTENT:
        raise TraceSchemaError("attention/KV allocated extent changed")
    if (
        context.get("attention_kv_extent_definition")
        != REPLAY_INPUT_ATTENTION_KV_EXTENT_DEFINITION
    ):
        raise TraceSchemaError("attention/KV extent definition changed")
    if context.get("expected_per_token") != 1:
        raise TraceSchemaError("context_length expected_per_token must equal one")
    if context.get("payload_required") is not True:
        raise TraceSchemaError("context_length payload must remain required")
    if context.get("capture_status") != "blocked":
        raise TraceSchemaError("context_length frozen-map capture status changed")
    if tensor_payload_total + context["byte_count"] != REPLAY_INPUT_PAYLOAD_BYTES_PER_TOKEN:
        raise TraceSchemaError("replay-input payload-byte total changed")

    metadata.extend(
        (
            (
                "replay_input_context_length_consumer_ordinals",
                ",".join(map(str, expected_context_ordinals)),
            ),
            (
                "replay_input_context_length_consumer_identities_sha256",
                ",".join(
                    f"{item['local_graph_ordinal']}:{item['graph_identity_sha256']}"
                    for item in expected_identity_objects
                ),
            ),
            ("replay_input_context_length_capture_anchor_ordinal", str(anchor_ordinal)),
            ("replay_input_context_length_capture_anchor_identity_sha256", anchor_hash),
            ("replay_input_context_length_dtype", "i64"),
            ("replay_input_context_length_shape", "1,1,1,1"),
            ("replay_input_context_length_byte_strides", "8,8,8,8"),
            ("replay_input_context_length_byte_count", "8"),
            ("replay_input_context_length_encoding", REPLAY_INPUT_CONTEXT_ENCODING),
            ("replay_input_context_length_definition", REPLAY_INPUT_CONTEXT_DEFINITION),
            (
                "replay_input_context_length_attention_kv_extent",
                str(REPLAY_INPUT_ATTENTION_KV_EXTENT),
            ),
            (
                "replay_input_context_length_attention_kv_extent_definition",
                REPLAY_INPUT_ATTENTION_KV_EXTENT_DEFINITION,
            ),
            ("replay_input_context_length_expected_per_token", "1"),
            ("replay_input_rope_context_cross_check", REPLAY_INPUT_ROPE_CONTEXT_CROSS_CHECK),
        )
    )
    keys = [key for key, _ in metadata]
    if len(set(keys)) != len(keys):
        raise TraceSchemaError("duplicate canonical replay-input metadata key")
    if any(
        any(separator in field for separator in ("\t", "\r", "\n"))
        for pair in metadata
        for field in pair
    ):
        raise TraceSchemaError("replay-input metadata cannot contain control separators")
    return tuple(metadata)


def validate_ordinal_capture_map(
    graph: GraphMetadataValidation,
    capture_map: Mapping[str, Any],
) -> None:
    if capture_map.get("schema") != "rankbounds-k2-ordinal-capture-map-v1":
        raise TraceSchemaError("unexpected ordinal capture-map schema")
    if capture_map.get("name_only_selection") is not False:
        raise TraceSchemaError("capture map must explicitly forbid name-only selection")
    if capture_map.get("graph_sha256") != graph.graph_sha256:
        raise TraceSchemaError("capture map graph SHA-256 mismatch")
    if capture_map.get("graph_node_count") != graph.graph_node_count:
        raise TraceSchemaError("capture map graph-node count mismatch")
    entries = capture_map.get("entries")
    if not isinstance(entries, list) or not entries:
        raise TraceSchemaError("capture map has no entries")
    by_ordinal = {record.local_graph_ordinal: record for record in graph.records}
    observed_ordinals: set[int] = set()
    name_counts: dict[str, int] = {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise TraceSchemaError(f"capture-map entry {index} is not an object")
        ordinal = _integer(
            entry.get("local_graph_ordinal"),
            f"entries[{index}].local_graph_ordinal",
        )
        if ordinal in observed_ordinals:
            raise TraceSchemaError(f"duplicate capture-map ordinal {ordinal}")
        observed_ordinals.add(ordinal)
        identity = by_ordinal.get(ordinal)
        if identity is None:
            raise TraceSchemaError(f"capture-map ordinal absent from graph: {ordinal}")
        if identity.byte_count == 0 or any(dimension == 0 for dimension in identity.shape):
            raise TraceSchemaError(
                f"capture-map ordinal has an empty tensor payload: {ordinal}"
            )
        expected = identity.to_mapping()
        for field in (
            "name",
            "operation",
            "dtype",
            "shape",
            "byte_strides",
            "source_tensors",
            "sources_identity_sha256",
            "graph_identity_sha256",
            "byte_count",
            "layer",
        ):
            if entry.get(field) != expected[field]:
                raise TraceSchemaError(
                    f"capture-map field {field} differs from graph at ordinal {ordinal}"
                )
        if entry.get("expected_per_token") != 1:
            raise TraceSchemaError("expected_per_token must equal one")
        name_counts[identity.name] = name_counts.get(identity.name, 0) + 1
    for entry in entries:
        if entry.get("expected_name_multiplicity") != name_counts[entry["name"]]:
            raise TraceSchemaError(
                f"expected name multiplicity is inconsistent for {entry['name']}"
            )
    _canonical_replay_input_metadata(capture_map)


def ordinal_capture_map_tsv(capture_map: Mapping[str, Any]) -> str:
    """Serialize a validated JSON capture map for the C++ backend."""

    entries = capture_map.get("entries")
    if not isinstance(entries, list) or not entries:
        raise TraceSchemaError("capture map has no entries")
    metadata = (
        ("schema", "rankbounds-k2-backend-capture-map-v1"),
        ("graph_node_count", str(capture_map["graph_node_count"])),
        ("graph_sha256", str(capture_map["graph_sha256"])),
        ("model_sha256", str(capture_map["model_sha256"])),
        ("llama_cpp_commit", str(capture_map["llama_cpp_commit"])),
    ) + _canonical_replay_input_metadata(capture_map)
    lines = [f"#{key}\t{value}" for key, value in metadata]
    lines.append(
        "\t".join(
            (
                "local_graph_ordinal",
                "name",
                "operation",
                "dtype",
                "shape",
                "byte_strides",
                "sources_identity_sha256",
                "semantic_role",
                "expected_per_token",
                "expected_name_multiplicity",
            )
        )
    )
    for entry in entries:
        fields = (
            str(entry["local_graph_ordinal"]),
            str(entry["name"]),
            str(entry["operation"]),
            str(entry["dtype"]),
            ",".join(str(value) for value in entry["shape"]),
            ",".join(str(value) for value in entry["byte_strides"]),
            str(entry["sources_identity_sha256"]),
            str(entry["semantic_role"]),
            str(entry["expected_per_token"]),
            str(entry["expected_name_multiplicity"]),
        )
        if any("\t" in field or "\r" in field or "\n" in field for field in fields):
            raise TraceSchemaError("capture-map TSV fields cannot contain control separators")
        lines.append("\t".join(fields))
    return "\n".join(lines) + "\n"


def audit_captured_metadata_against_map(
    tensors_jsonl: Path,
    capture_map: Mapping[str, Any],
) -> dict[str, Any]:
    """Authenticate raw capture metadata against the frozen ordinal map.

    The referenced binary payload is deliberately not opened.  This function
    is the only semantic assembly path for K=2 smoke traces; names alone are
    never used as keys.
    """

    graph_node_count = _integer(
        capture_map.get("graph_node_count"), "capture_map.graph_node_count", minimum=1
    )
    entries_value = capture_map.get("entries")
    if not isinstance(entries_value, list) or not entries_value:
        raise TraceSchemaError("capture map has no entries")
    entries: dict[int, Mapping[str, Any]] = {}
    for index, entry in enumerate(entries_value):
        if not isinstance(entry, Mapping):
            raise TraceSchemaError(f"capture-map entry {index} is not an object")
        ordinal = _integer(
            entry.get("local_graph_ordinal"),
            f"capture_map.entries[{index}].local_graph_ordinal",
        )
        if ordinal in entries:
            raise TraceSchemaError(f"duplicate capture-map ordinal: {ordinal}")
        entries[ordinal] = entry

    resolved = tensors_jsonl.resolve(strict=True)
    if not resolved.is_file() or resolved.is_symlink():
        raise TraceSchemaError(
            f"tensor metadata path must be a regular non-symlink file: {resolved}"
        )
    mappings: list[Mapping[str, Any]] = []
    with resolved.open("r", encoding="utf-8", newline="") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise TraceSchemaError(f"blank tensor JSONL line {line_number}")
            value = json.loads(line)
            if not isinstance(value, Mapping):
                raise TraceSchemaError(f"tensor JSONL line {line_number} is not an object")
            mappings.append(value)
    validation = validate_tensor_metadata_records(
        mappings,
        graph_node_count=graph_node_count,
        require_stable_graph_signature=True,
    )
    observed: dict[tuple[int, int], int] = {}
    for mapping in mappings:
        record = parse_tensor_metadata(mapping, graph_node_count=graph_node_count)
        identity = record.identity
        entry = entries.get(identity.local_graph_ordinal)
        if entry is None:
            raise TraceSchemaError(
                f"captured ordinal {identity.local_graph_ordinal} is absent from frozen map"
            )
        expected_sources_value = entry.get("source_tensors")
        if not isinstance(expected_sources_value, list):
            raise TraceSchemaError("capture-map source_tensors must be an array")
        expected_sources = tuple(
            SourceIdentity.from_mapping(source, f"capture_map.source_tensors[{index}]")
            for index, source in enumerate(expected_sources_value)
        )
        comparisons = {
            "name": (identity.name, entry.get("name")),
            "operation": (identity.operation, entry.get("operation")),
            "dtype": (identity.dtype, entry.get("dtype")),
            "shape": (list(identity.shape), entry.get("shape")),
            "byte_strides": (
                list(identity.byte_strides),
                entry.get("byte_strides"),
            ),
            "source_tensors": (identity.sources, expected_sources),
            "sources_identity_sha256": (
                source_identity_sha256(identity.sources),
                entry.get("sources_identity_sha256"),
            ),
            "semantic_role": (record.semantic_role, entry.get("semantic_role")),
        }
        for field, (actual, expected) in comparisons.items():
            if actual != expected:
                raise TraceSchemaError(
                    f"captured {field} differs from frozen map at token "
                    f"{identity.token_position}, ordinal {identity.local_graph_ordinal}"
                )
        key = (identity.token_position, identity.local_graph_ordinal)
        observed[key] = observed.get(key, 0) + 1

    for token_position in validation.token_positions:
        for ordinal, entry in entries.items():
            expected_count = _integer(
                entry.get("expected_per_token"),
                f"capture_map ordinal {ordinal} expected_per_token",
                minimum=1,
            )
            actual = observed.get((token_position, ordinal), 0)
            if actual != expected_count:
                raise TraceSchemaError(
                    f"capture multiplicity mismatch at token {token_position}, ordinal "
                    f"{ordinal}: expected {expected_count}, observed {actual}"
                )
    return {
        "status": "pass",
        "records": validation.record_count,
        "token_positions": list(validation.token_positions),
        "selected_ordinals": sorted(entries),
        "ordinal_qualified": True,
        "name_only_selection": False,
        "payload_files_opened": [],
        "payload_values_read": 0,
    }


def parse_tensor_metadata(record: Mapping[str, Any], *, graph_node_count: int) -> TensorMetadataRecord:
    """Parse and validate one raw-v1 tensor metadata record.

    ``graph_node_count`` is required so global callback ordinals can be reduced
    to their per-graph ordinal.  It must come from authenticated enumeration;
    this function never guesses it from tensor names.
    """

    graph_node_count = _integer(graph_node_count, "graph_node_count", minimum=1)
    token_position = _integer(record.get("token_position"), "token_position")
    callback_ask_ordinal = _integer(record.get("callback_ask_ordinal"), "callback_ask_ordinal")
    sources_value = record.get("source_tensors")
    if not isinstance(sources_value, list):
        raise TraceSchemaError("source_tensors must be a JSON array")
    sources = tuple(
        SourceIdentity.from_mapping(value, f"source_tensors[{index}]")
        for index, value in enumerate(sources_value)
    )
    byte_count = _integer(record.get("byte_count"), "byte_count")
    payload_length = _integer(record.get("payload_length"), "payload_length")
    if payload_length != byte_count:
        raise TraceSchemaError(
            f"payload_length {payload_length} differs from byte_count {byte_count}"
        )
    payload_sha256 = _text(record.get("payload_sha256"), "payload_sha256").lower()
    if len(payload_sha256) != 64 or any(char not in "0123456789abcdef" for char in payload_sha256):
        raise TraceSchemaError("payload_sha256 must be 64 lowercase or uppercase hexadecimal characters")
    layer_value = record.get("layer")
    layer = None if layer_value is None else _integer(layer_value, "layer")
    identity = OrdinalTensorIdentity(
        token_position=token_position,
        callback_ask_ordinal=callback_ask_ordinal,
        local_graph_ordinal=callback_ask_ordinal % graph_node_count,
        name=_text(record.get("name"), "name"),
        operation=_text(record.get("operation"), "operation"),
        dtype=_text(record.get("dtype"), "dtype"),
        shape=_vector4(record.get("shape"), "shape", positive=False),
        byte_strides=_vector4(record.get("byte_strides"), "byte_strides", positive=True),
        sources=sources,
    )
    return TensorMetadataRecord(
        identity=identity,
        sequence_id=_text(record.get("sequence_id"), "sequence_id"),
        semantic_role=_text(record.get("semantic_role"), "semantic_role"),
        byte_count=byte_count,
        payload_file=_text(record.get("payload_file"), "payload_file"),
        payload_offset=_integer(record.get("payload_offset"), "payload_offset"),
        payload_length=payload_length,
        payload_sha256=payload_sha256,
        layer=layer,
    )


def validate_tensor_metadata_records(
    records: Iterable[Mapping[str, Any]],
    *,
    graph_node_count: int,
    require_stable_graph_signature: bool = True,
) -> MetadataValidation:
    """Validate an iterable of metadata records without opening payload files."""

    parsed = [parse_tensor_metadata(record, graph_node_count=graph_node_count) for record in records]
    if not parsed:
        raise TraceSchemaError("tensor metadata contains no records")

    identities: set[OrdinalTensorIdentity] = set()
    ordinal_keys: set[tuple[int, int]] = set()
    intervals: dict[tuple[int, str], list[tuple[int, int]]] = {}
    names_by_token: dict[tuple[int, str], int] = {}
    signatures_by_token: dict[int, set[tuple[Any, ...]]] = {}
    for item in parsed:
        identity = item.identity
        if identity in identities:
            raise TraceSchemaError(
                "duplicate ordinal-qualified tensor identity: "
                f"token={identity.token_position} ordinal={identity.callback_ask_ordinal} name={identity.name}"
            )
        identities.add(identity)
        ordinal_key = (identity.token_position, identity.callback_ask_ordinal)
        if ordinal_key in ordinal_keys:
            raise TraceSchemaError(
                f"callback ordinal reused within token: token={ordinal_key[0]} ordinal={ordinal_key[1]}"
            )
        ordinal_keys.add(ordinal_key)
        names_by_token[(identity.token_position, identity.name)] = (
            names_by_token.get((identity.token_position, identity.name), 0) + 1
        )
        signatures_by_token.setdefault(identity.token_position, set()).add(identity.graph_signature)
        interval_key = (identity.token_position, item.payload_file)
        intervals.setdefault(interval_key, []).append(
            (item.payload_offset, item.payload_offset + item.payload_length)
        )

    for (token_position, payload_file), spans in intervals.items():
        spans.sort()
        for previous, current in zip(spans, spans[1:]):
            if current[0] < previous[1]:
                raise TraceSchemaError(
                    "overlapping payload spans: "
                    f"token={token_position} file={payload_file} spans={previous},{current}"
                )

    token_positions = tuple(sorted(signatures_by_token))
    first_signature = signatures_by_token[token_positions[0]]
    stable = all(signatures_by_token[position] == first_signature for position in token_positions[1:])
    if require_stable_graph_signature and len(token_positions) > 1 and not stable:
        raise TraceSchemaError("ordinal-qualified graph signature differs across token positions")

    duplicate_names = sum(max(count - 1, 0) for count in names_by_token.values())
    records_per_token = tuple(
        (position, sum(1 for item in parsed if item.identity.token_position == position))
        for position in token_positions
    )
    return MetadataValidation(
        record_count=len(parsed),
        token_positions=token_positions,
        records_per_token=records_per_token,
        local_graph_ordinals=tuple(sorted({item.identity.local_graph_ordinal for item in parsed})),
        duplicate_names_disambiguated=duplicate_names,
        stable_graph_signature=stable,
    )


def read_and_validate_jsonl_metadata(
    path: Path,
    *,
    graph_node_count: int,
    require_stable_graph_signature: bool = True,
) -> MetadataValidation:
    """Read JSON metadata only; referenced tensor payloads are never opened."""

    path = path.resolve(strict=True)
    if not path.is_file() or path.is_symlink():
        raise TraceSchemaError(f"metadata path must be a regular, non-symlink file: {path}")
    records: list[Mapping[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise TraceSchemaError(f"blank JSONL record at {path}:{line_number}")
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise TraceSchemaError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, Mapping):
                raise TraceSchemaError(f"record at {path}:{line_number} must be an object")
            records.append(value)
    return validate_tensor_metadata_records(
        records,
        graph_node_count=graph_node_count,
        require_stable_graph_signature=require_stable_graph_signature,
    )


def assert_names_are_ordinal_qualified(records: Sequence[TensorMetadataRecord]) -> None:
    """Reject a consumer which would collapse distinct ordinal identities by name."""

    by_name: dict[tuple[int, str], list[TensorMetadataRecord]] = {}
    for record in records:
        by_name.setdefault((record.identity.token_position, record.identity.name), []).append(record)
    for (token_position, name), matches in by_name.items():
        ordinals = {record.identity.callback_ask_ordinal for record in matches}
        if len(ordinals) != len(matches):
            raise TraceSchemaError(
                f"ambiguous name-only identity for token={token_position} name={name}"
            )


__all__ = [
    "GraphMetadataValidation",
    "GraphTensorIdentity",
    "MetadataValidation",
    "OrdinalTensorIdentity",
    "REPLAY_INPUT_ATTENTION_KV_EXTENT",
    "REPLAY_INPUT_ATTENTION_KV_EXTENT_DEFINITION",
    "REPLAY_INPUT_CAPTURE_MAP_SCHEMA",
    "REPLAY_INPUT_CONTEXT_DEFINITION",
    "REPLAY_INPUT_CONTEXT_ENCODING",
    "REPLAY_INPUT_PAYLOAD_BYTES_PER_TOKEN",
    "REPLAY_INPUT_RECORDS_PER_TOKEN",
    "REPLAY_INPUT_REQUIRED_ROLES",
    "REPLAY_INPUT_REQUIREMENTS_SCHEMA",
    "REPLAY_INPUT_ROPE_CONTEXT_CROSS_CHECK",
    "SourceIdentity",
    "TensorMetadataRecord",
    "TraceSchemaError",
    "audit_captured_metadata_against_map",
    "assert_names_are_ordinal_qualified",
    "freeze_ordinal_capture_map",
    "ordinal_capture_map_tsv",
    "parse_graph_metadata",
    "parse_tensor_metadata",
    "read_and_validate_jsonl_metadata",
    "read_and_validate_graph_jsonl",
    "source_identity_canonical",
    "source_identity_sha256",
    "validate_ordinal_capture_map",
    "validate_tensor_metadata_records",
]
