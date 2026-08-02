"""Strict callback-disabled versus callback-enabled K=2 equivalence audit.

The real callback-disabled backend installs no ``cb_eval`` callback.  It can
therefore authenticate committed token IDs and the full logits copied after
``llama_decode``, but it cannot produce callback-only recurrent, routed or
hidden boundaries.  This module never treats those missing arrays as zeros or
as if they had been captured.  In the absence of an independently instrumented
non-``cb_eval`` reference, output equivalence can pass while the scientific
instrumentation-equivalence gate remains explicitly blocked.

Required semantic roles, once per committed token position, are:

* ``layer38_recurrent_state_before``
* ``layer38_recurrent_state_after``
* ``layer38_routed_aggregate``
* ``layer39_routed_aggregate``
* ``final_hidden_state``
* ``final_logits`` (F32, exactly 248,320 values)

The current backend manifest contract is ``llama-ranktrace-raw-v1``.  A legacy
``llama-ranktrace-k2-equivalence-v1`` reader remains for enabled controlled
fixtures, but a legacy disabled fixture containing callback tensors is rejected
as physically impossible.  Controlled fixtures may exercise the in-memory
comparator; the artifact writer accepts genuine backend captures only.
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
from typing import Any, Final, Iterable, Mapping, Sequence

import numpy as np

from k2_trace_adapter import (
    OrdinalTensorIdentity,
    TensorMetadataRecord,
    TraceSchemaError,
    parse_tensor_metadata,
    validate_tensor_metadata_records,
)


MANIFEST_FORMAT: Final[str] = "llama-ranktrace-k2-equivalence-v1"
RAW_MANIFEST_FORMAT: Final[str] = "llama-ranktrace-raw-v1"
GENUINE_DATA_CLASS: Final[str] = "genuine_backend_capture"
CONTROLLED_DATA_CLASS: Final[str] = "controlled_test_fixture"
VOCABULARY_ROWS: Final[int] = 248_320
TENSOR_INDEX_NAME: Final[str] = "tensors.jsonl"


class InstrumentationEquivalenceError(RuntimeError):
    """Base class for all fail-closed capture comparison errors."""


class CaptureContractError(InstrumentationEquivalenceError):
    """A capture directory or manifest does not satisfy the input contract."""


class MissingBoundaryError(InstrumentationEquivalenceError):
    """A required semantic role is unavailable."""


class AmbiguousBoundaryError(InstrumentationEquivalenceError):
    """A semantic role resolves to more than one ordinal-qualified record."""


class InputIdentityMismatch(InstrumentationEquivalenceError):
    """The two runs did not execute the same authenticated input."""


@dataclass(frozen=True)
class BoundarySpec:
    semantic_role: str
    layer: int | None
    allowed_layers: frozenset[int | None]


BOUNDARY_SPECS: Final[tuple[BoundarySpec, ...]] = (
    BoundarySpec("layer38_recurrent_state_before", 38, frozenset((38,))),
    BoundarySpec("layer38_recurrent_state_after", 38, frozenset((38,))),
    BoundarySpec("layer38_routed_aggregate", 38, frozenset((38,))),
    BoundarySpec("layer39_routed_aggregate", 39, frozenset((39,))),
    BoundarySpec("final_hidden_state", 39, frozenset((39, None))),
    BoundarySpec("final_logits", None, frozenset((39, None))),
)
BOUNDARY_BY_ROLE: Final[dict[str, BoundarySpec]] = {
    spec.semantic_role: spec for spec in BOUNDARY_SPECS
}
INTERNAL_BOUNDARY_SPECS: Final[tuple[BoundarySpec, ...]] = BOUNDARY_SPECS[:-1]
OUTPUT_BOUNDARY_SPEC: Final[BoundarySpec] = BOUNDARY_SPECS[-1]


@dataclass(frozen=True)
class TensorPayload:
    metadata: TensorMetadataRecord | None
    values: np.ndarray


@dataclass(frozen=True)
class CaptureDirectory:
    directory: Path
    manifest: Mapping[str, Any]
    input_identity: Mapping[str, Any]
    input_identity_sha256: str
    directory_content_sha256: str
    mode: str
    data_class: str
    committed_token_positions: tuple[int, ...]
    committed_token_ids: tuple[int, ...]
    queue_stalls: int
    dropped_records: int
    boundaries: Mapping[tuple[int, str], TensorPayload]
    independent_internal_reference: bool = False
    internal_reference_mechanism: str = "none"


@dataclass(frozen=True)
class BoundaryComparison:
    boundary: str
    layer: int | None
    token_positions: int
    local_graph_ordinal: int
    dtype: str
    shape_per_position: str
    values: int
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
    ulp_p50: float
    ulp_p90: float
    ulp_p99: float
    ulp_max: int
    callback_disabled_sha256: str
    callback_enabled_sha256: str
    status: str


@dataclass(frozen=True)
class EquivalenceResult:
    status: str
    output_equivalence_status: str
    internal_equivalence_status: str
    scientific_use_authorized: bool
    missing_independent_boundaries: tuple[str, ...]
    bit_exact_required: bool
    committed_token_ids_match: bool
    committed_token_positions: tuple[int, ...]
    callback_disabled_token_ids: tuple[int, ...]
    callback_enabled_token_ids: tuple[int, ...]
    callback_disabled_queue_stalls: int
    callback_enabled_queue_stalls: int
    callback_disabled_dropped_records: int
    callback_enabled_dropped_records: int
    model_sha256: str
    llama_cpp_commit: str
    operation_graph_sha256: str
    sequence_id: str
    callback_disabled_directory_sha256: str
    callback_enabled_directory_sha256: str
    comparisons: tuple[BoundaryComparison, ...]
    used_for_timing: bool = False

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["committed_token_positions"] = list(self.committed_token_positions)
        result["callback_disabled_token_ids"] = list(self.callback_disabled_token_ids)
        result["callback_enabled_token_ids"] = list(self.callback_enabled_token_ids)
        result["comparisons"] = [asdict(item) for item in self.comparisons]
        result["missing_independent_boundaries"] = list(
            self.missing_independent_boundaries
        )
        result["empirical_only"] = True
        result["universal_backend_error_bound"] = "not_established"
        return result


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CaptureContractError(message)


def _required(mapping: Mapping[str, Any], field: str, context: str) -> Any:
    if field not in mapping:
        raise CaptureContractError(f"missing {context}.{field}")
    return mapping[field]


def _nonnegative_integer(value: object, field: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CaptureContractError(f"{field} must be an integer")
    minimum = 1 if positive else 0
    if value < minimum:
        qualifier = "positive" if positive else "nonnegative"
        raise CaptureContractError(f"{field} must be {qualifier}")
    return value


def _integer_vector(value: object, field: str, *, nonempty: bool = True) -> tuple[int, ...]:
    if not isinstance(value, list) or (nonempty and not value):
        raise CaptureContractError(f"{field} must be a non-empty integer array")
    result = tuple(_nonnegative_integer(item, f"{field}[{index}]") for index, item in enumerate(value))
    return result


def _valid_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_file(path: Path, *, chunk_bytes: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(values))
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def compute_input_identity_sha256(input_identity: Mapping[str, Any]) -> str:
    """Content-address the complete identity object, including extra fields."""

    return hashlib.sha256(canonical_json(dict(input_identity))).hexdigest()


def _validate_input_identity(value: object) -> tuple[dict[str, Any], str]:
    _require(isinstance(value, Mapping), "manifest.input_identity must be an object")
    identity = dict(value)
    required_fields = (
        "observed_model_sha256",
        "llama_cpp_commit",
        "build_flags",
        "prompt_token_ids",
        "planned_committed_token_ids",
        "sequence_id",
        "teacher_forced",
        "operation_graph_sha256",
        "graph_node_count",
        "backend_arithmetic_contract",
        "batch_size",
        "ubatch_size",
    )
    for field in required_fields:
        _required(identity, field, "manifest.input_identity")
    _require(_valid_sha256(identity["observed_model_sha256"]), "input model SHA-256 is malformed")
    _require(_valid_sha256(identity["operation_graph_sha256"]), "operation graph SHA-256 is malformed")
    commit = identity["llama_cpp_commit"]
    _require(
        isinstance(commit, str)
        and len(commit) == 40
        and all(character in "0123456789abcdef" for character in commit.lower()),
        "llama.cpp commit must be a 40-character hexadecimal commit",
    )
    prompt_tokens = _integer_vector(
        identity["prompt_token_ids"], "input_identity.prompt_token_ids", nonempty=False
    )
    planned_tokens = _integer_vector(
        identity["planned_committed_token_ids"],
        "input_identity.planned_committed_token_ids",
    )
    _require(
        all(token < VOCABULARY_ROWS for token in (*prompt_tokens, *planned_tokens)),
        "input identity contains an out-of-vocabulary token ID",
    )
    _require(identity["teacher_forced"] is True, "instrumentation equivalence requires teacher forcing")
    _nonnegative_integer(identity["graph_node_count"], "input_identity.graph_node_count", positive=True)
    _nonnegative_integer(identity["batch_size"], "input_identity.batch_size", positive=True)
    _nonnegative_integer(identity["ubatch_size"], "input_identity.ubatch_size", positive=True)
    _require(identity["batch_size"] == 1, "instrumentation equivalence requires batch_size=1")
    _require(identity["ubatch_size"] == 1, "instrumentation equivalence requires ubatch_size=1")
    for field in ("sequence_id", "backend_arithmetic_contract"):
        _require(
            isinstance(identity[field], str) and bool(identity[field].strip()),
            f"input_identity.{field} must be non-empty",
        )
    return identity, compute_input_identity_sha256(identity)


def _regular_child(root: Path, relative_name: str) -> Path:
    relative = Path(relative_name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise CaptureContractError(f"capture file path escapes directory: {relative_name!r}")
    candidate = root.joinpath(relative).resolve(strict=True)
    if root != candidate and root not in candidate.parents:
        raise CaptureContractError(f"capture file escaped directory: {relative_name!r}")
    if not candidate.is_file() or candidate.is_symlink():
        raise CaptureContractError(f"capture file is not a regular non-symlink: {candidate}")
    return candidate


def _read_json(path: Path, context: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CaptureContractError(f"cannot read {context} {path}: {exc}") from exc
    _require(isinstance(value, dict), f"{context} must be a JSON object")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                raise CaptureContractError(f"blank tensor metadata record at {path}:{line_number}")
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CaptureContractError(f"invalid tensor metadata at {path}:{line_number}: {exc}") from exc
            _require(isinstance(value, dict), f"tensor metadata at {path}:{line_number} must be an object")
            records.append(value)
    if not records:
        raise CaptureContractError("tensors.jsonl contains no records")
    return records


def _declared_files(
    root: Path,
    manifest: Mapping[str, Any],
    *,
    required_files: Iterable[str] = (),
) -> tuple[dict[str, Path], str]:
    raw_files = _required(manifest, "raw_files", "manifest")
    _require(isinstance(raw_files, list) and raw_files, "manifest.raw_files must be non-empty")
    paths: dict[str, Path] = {}
    digest_rows: list[tuple[str, str]] = []
    for index, raw_entry in enumerate(raw_files):
        _require(isinstance(raw_entry, Mapping), f"manifest.raw_files[{index}] must be an object")
        name = _required(raw_entry, "path", f"manifest.raw_files[{index}]")
        _require(isinstance(name, str) and bool(name), f"manifest.raw_files[{index}].path is invalid")
        _require(name not in paths, f"duplicate raw file declaration: {name}")
        path = _regular_child(root, name)
        expected_bytes = _nonnegative_integer(
            _required(raw_entry, "bytes", f"manifest.raw_files[{index}]"),
            f"manifest.raw_files[{index}].bytes",
        )
        _require(path.stat().st_size == expected_bytes, f"raw file byte count differs: {name}")
        expected_sha = _required(raw_entry, "sha256", f"manifest.raw_files[{index}]")
        _require(_valid_sha256(expected_sha), f"raw file SHA-256 is malformed: {name}")
        observed_sha = sha256_file(path)
        _require(observed_sha == str(expected_sha).lower(), f"raw file SHA-256 differs: {name}")
        paths[name] = path
        digest_rows.append((name, observed_sha))
    for required_file in required_files:
        _require(
            required_file in paths,
            f"manifest does not declare {required_file}",
        )
    digest_rows.append(("manifest.json", sha256_file(root / "manifest.json")))
    directory_digest = hashlib.sha256(canonical_json(sorted(digest_rows))).hexdigest()
    return paths, directory_digest


def _numpy_dtype(dtype: str) -> np.dtype[Any]:
    normalized = dtype.strip().lower()
    aliases = {
        "f16": np.dtype("<f2"),
        "float16": np.dtype("<f2"),
        "f32": np.dtype("<f4"),
        "float32": np.dtype("<f4"),
        "f64": np.dtype("<f8"),
        "float64": np.dtype("<f8"),
    }
    try:
        return aliases[normalized]
    except KeyError as exc:
        raise CaptureContractError(f"unsupported floating tensor dtype {dtype!r}") from exc


def _load_tensor_payload(root: Path, files: Mapping[str, Path], item: TensorMetadataRecord) -> np.ndarray:
    if item.payload_file not in files:
        raise CaptureContractError(f"tensor payload file is not declared: {item.payload_file}")
    path = files[item.payload_file]
    dtype = _numpy_dtype(item.identity.dtype)
    element_count = math.prod(item.identity.shape)
    expected_bytes = element_count * dtype.itemsize
    _require(
        item.payload_length == expected_bytes,
        f"tensor payload is not a complete contiguous logical array for {item.semantic_role}",
    )
    _require(
        item.payload_offset + item.payload_length <= path.stat().st_size,
        f"tensor payload exceeds file bounds for {item.semantic_role}",
    )
    with path.open("rb", buffering=0) as stream:
        stream.seek(item.payload_offset)
        payload = stream.read(item.payload_length)
    _require(len(payload) == item.payload_length, f"short tensor payload for {item.semantic_role}")
    _require(
        hashlib.sha256(payload).hexdigest() == item.payload_sha256,
        f"tensor payload SHA-256 differs for {item.semantic_role}",
    )
    values = np.frombuffer(payload, dtype=dtype).copy().reshape(item.identity.shape)
    _require(np.all(np.isfinite(values)), f"non-finite tensor payload for {item.semantic_role}")
    values.setflags(write=False)
    return values


def _load_legacy_capture_directory(
    directory: Path,
    *,
    expected_modes: Iterable[str],
    allow_controlled_test: bool = False,
) -> CaptureDirectory:
    """Authenticate and load all required boundaries from one directory."""

    unresolved_root = Path(directory)
    if unresolved_root.is_symlink():
        raise CaptureContractError(f"capture root must not be a symlink: {unresolved_root}")
    try:
        root = unresolved_root.resolve(strict=True)
    except OSError as exc:
        raise CaptureContractError(f"capture root is unavailable: {unresolved_root}") from exc
    _require(root.is_dir(), f"capture root is not a directory: {root}")
    manifest_path = _regular_child(root, "manifest.json")
    manifest = _read_json(manifest_path, "manifest")
    _require(manifest.get("format") == MANIFEST_FORMAT, "unexpected capture manifest format")
    mode = _required(manifest, "mode", "manifest")
    allowed_modes = tuple(expected_modes)
    _require(mode in allowed_modes, f"capture mode {mode!r} is not one of {allowed_modes}")
    expected_callback_enabled = mode != "disabled"
    _require(
        manifest.get("callback_enabled") is expected_callback_enabled,
        "manifest callback_enabled flag disagrees with capture mode",
    )
    _require(manifest.get("run_status") == "complete", "capture run is not complete")
    _require(manifest.get("model_sha256_verified_by_tool") is True, "capture did not verify model SHA-256")
    _require(manifest.get("used_for_timing") is False, "equivalence captures must have used_for_timing=false")

    data_class = _required(manifest, "data_class", "manifest")
    _require(data_class in {GENUINE_DATA_CLASS, CONTROLLED_DATA_CLASS}, "unknown capture data_class")
    if data_class == CONTROLLED_DATA_CLASS and not allow_controlled_test:
        raise CaptureContractError(
            "controlled fixtures are refused unless allow_controlled_test=True"
        )

    input_identity, observed_identity_sha = _validate_input_identity(
        _required(manifest, "input_identity", "manifest")
    )
    declared_identity_sha = _required(manifest, "input_identity_sha256", "manifest")
    _require(_valid_sha256(declared_identity_sha), "manifest.input_identity_sha256 is malformed")
    _require(
        observed_identity_sha == str(declared_identity_sha).lower(),
        "manifest input identity SHA-256 differs",
    )

    token_positions = _integer_vector(
        _required(manifest, "committed_token_positions", "manifest"),
        "manifest.committed_token_positions",
    )
    token_ids = _integer_vector(
        _required(manifest, "committed_token_ids", "manifest"),
        "manifest.committed_token_ids",
    )
    _require(
        all(token < VOCABULARY_ROWS for token in token_ids),
        "manifest contains an out-of-vocabulary committed token ID",
    )
    _require(len(token_positions) == len(token_ids), "committed token positions/IDs differ in length")
    _require(len(set(token_positions)) == len(token_positions), "committed token positions are not unique")

    queue = _required(manifest, "queue", "manifest")
    _require(isinstance(queue, Mapping), "manifest.queue must be an object")
    stalls = _nonnegative_integer(
        _required(queue, "stall_count", "manifest.queue"), "manifest.queue.stall_count"
    )
    drops = _nonnegative_integer(
        _required(queue, "dropped_record_count", "manifest.queue"),
        "manifest.queue.dropped_record_count",
    )
    _require(drops == 0, "capture contains dropped callback records")

    if mode == "disabled":
        raise CaptureContractError(
            "a callback-disabled run cannot declare callback tensor boundaries; "
            "use the raw backend final-logits contract"
        )
    files, directory_digest = _declared_files(
        root, manifest, required_files=(TENSOR_INDEX_NAME,)
    )
    raw_records = _read_jsonl(files[TENSOR_INDEX_NAME])
    graph_node_count = int(input_identity["graph_node_count"])
    try:
        validate_tensor_metadata_records(
            raw_records,
            graph_node_count=graph_node_count,
            require_stable_graph_signature=True,
        )
        parsed = [
            parse_tensor_metadata(record, graph_node_count=graph_node_count)
            for record in raw_records
        ]
    except TraceSchemaError as exc:
        raise CaptureContractError(f"ordinal-qualified tensor metadata is invalid: {exc}") from exc

    sequence_id = str(input_identity["sequence_id"])
    metadata_positions = {item.identity.token_position for item in parsed}
    _require(metadata_positions == set(token_positions), "tensor metadata/token-position identity mismatch")
    for item in parsed:
        _require(item.sequence_id == sequence_id, "tensor metadata sequence identity mismatch")
        _require(item.payload_file in files, f"undeclared tensor payload file: {item.payload_file}")

    # The adapter checks overlap per token.  A payload file is append-only, so
    # also reject overlap between different token positions.
    intervals: dict[str, list[tuple[int, int, str]]] = {}
    for item in parsed:
        intervals.setdefault(item.payload_file, []).append(
            (
                item.payload_offset,
                item.payload_offset + item.payload_length,
                item.semantic_role,
            )
        )
    for payload_file, spans in intervals.items():
        spans.sort()
        for previous, current in zip(spans, spans[1:]):
            _require(
                current[0] >= previous[1],
                f"overlapping tensor payloads in {payload_file}: {previous} and {current}",
            )

    by_role: dict[tuple[int, str], list[TensorMetadataRecord]] = {}
    for item in parsed:
        if item.semantic_role in BOUNDARY_BY_ROLE:
            by_role.setdefault(
                (item.identity.token_position, item.semantic_role), []
            ).append(item)

    boundaries: dict[tuple[int, str], TensorPayload] = {}
    for token_position in token_positions:
        for spec in BOUNDARY_SPECS:
            key = (token_position, spec.semantic_role)
            matches = by_role.get(key, [])
            if not matches:
                raise MissingBoundaryError(
                    f"missing semantic role {spec.semantic_role} at token {token_position}"
                )
            if len(matches) != 1:
                ordinals = [item.identity.callback_ask_ordinal for item in matches]
                raise AmbiguousBoundaryError(
                    f"ambiguous semantic role {spec.semantic_role} at token "
                    f"{token_position}; ordinals={ordinals}"
                )
            item = matches[0]
            _require(
                item.layer in spec.allowed_layers,
                f"semantic role {spec.semantic_role} has invalid layer {item.layer}",
            )
            values = _load_tensor_payload(root, files, item)
            if spec.semantic_role == "final_logits":
                _require(values.dtype == np.dtype("<f4"), "final logits must be raw F32")
                _require(
                    values.shape == (VOCABULARY_ROWS, 1, 1, 1),
                    f"final logits must have shape [{VOCABULARY_ROWS},1,1,1]",
                )
            boundaries[key] = TensorPayload(item, values)

    return CaptureDirectory(
        directory=root,
        manifest=manifest,
        input_identity=input_identity,
        input_identity_sha256=observed_identity_sha,
        directory_content_sha256=directory_digest,
        mode=str(mode),
        data_class=str(data_class),
        committed_token_positions=token_positions,
        committed_token_ids=token_ids,
        queue_stalls=stalls,
        dropped_records=drops,
        boundaries=boundaries,
        independent_internal_reference=False,
        internal_reference_mechanism="cb_eval",
    )


def _raw_input_identity(manifest: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    """Build the mode-invariant identity shared by real disabled/capture runs."""

    execution = _required(manifest, "execution", "manifest")
    _require(isinstance(execution, Mapping), "manifest.execution must be an object")
    arithmetic = _required(manifest, "q8_avx2_arithmetic_contract", "manifest")
    _require(
        isinstance(arithmetic, Mapping),
        "manifest.q8_avx2_arithmetic_contract must be an object",
    )
    backend = _required(manifest, "backend", "manifest")
    _require(isinstance(backend, Mapping), "manifest.backend must be an object")
    graph_scope_sha = hashlib.sha256(
        b"callback-disabled-output-equivalence-excludes-cb-eval-graph-v1"
    ).hexdigest()
    identity = {
        "observed_model_sha256": _required(
            manifest, "observed_model_sha256", "manifest"
        ),
        "llama_cpp_commit": _required(manifest, "llama_cpp_commit", "manifest"),
        "build_flags": [
            str(_required(manifest, "llama_build_info", "manifest")),
            str(arithmetic.get("source_commit", "")),
        ],
        "prompt_token_ids": _required(manifest, "prompt_token_ids", "manifest"),
        "planned_committed_token_ids": _required(
            manifest, "planned_committed_token_ids", "manifest"
        ),
        "resume_replay_token_ids": _required(
            manifest, "resume_replay_token_ids", "manifest"
        ),
        "sequence_id": _required(manifest, "sequence_id", "manifest"),
        "sample_id": _required(manifest, "sample_id", "manifest"),
        "prompt_domain": _required(manifest, "prompt_domain", "manifest"),
        "capture_token_offset": _required(
            manifest, "capture_token_offset", "manifest"
        ),
        "teacher_forced": execution.get("teacher_forced"),
        # The callback graph is deliberately outside the identity common to a
        # run that has no callback.  The enabled graph is audited separately.
        "operation_graph_sha256": graph_scope_sha,
        "operation_graph_scope": "excluded_from_output_equivalence_no_callback_peer",
        "graph_node_count": 1,
        "backend_arithmetic_contract": _required(
            arithmetic, "contract_id", "manifest.q8_avx2_arithmetic_contract"
        ),
        "batch_size": execution.get("n_batch"),
        "ubatch_size": execution.get("n_ubatch"),
        "context_size": execution.get("n_ctx"),
        "threads": execution.get("threads"),
        "expected_model_sha256": _required(
            manifest, "expected_model_sha256", "manifest"
        ),
        "model_open_policy": _required(manifest, "model_open_policy", "manifest"),
        "backend": dict(backend),
    }
    validated, digest = _validate_input_identity(identity)
    _nonnegative_integer(
        identity["capture_token_offset"], "input_identity.capture_token_offset"
    )
    _integer_vector(
        identity["resume_replay_token_ids"],
        "input_identity.resume_replay_token_ids",
        nonempty=False,
    )
    _require(
        isinstance(identity["sample_id"], str) and bool(identity["sample_id"]),
        "input_identity.sample_id must be non-empty",
    )
    _require(
        isinstance(identity["prompt_domain"], str)
        and bool(identity["prompt_domain"]),
        "input_identity.prompt_domain must be non-empty",
    )
    return validated, digest


def _load_raw_final_logits(
    root: Path,
    files: Mapping[str, Path],
    manifest: Mapping[str, Any],
) -> tuple[tuple[int, ...], tuple[int, ...], dict[tuple[int, str], TensorPayload]]:
    records = _read_jsonl(files["final_logits.jsonl"])
    manifest_tokens = _integer_vector(
        _required(manifest, "committed_token_ids", "manifest"),
        "manifest.committed_token_ids",
    )
    _require(
        len(records) == len(manifest_tokens),
        "final-logit records/committed tokens differ in length",
    )
    declared_hashes = _required(
        manifest, "final_logits_raw_f32_sha256", "manifest"
    )
    _require(
        isinstance(declared_hashes, list) and len(declared_hashes) == len(records),
        "manifest final-logit hash inventory differs",
    )
    positions: list[int] = []
    token_ids: list[int] = []
    boundaries: dict[tuple[int, str], TensorPayload] = {}
    previous_end = 0
    sequence_id = str(_required(manifest, "sequence_id", "manifest"))
    binary = files["final_logits.f32"]
    for index, item in enumerate(records):
        context = f"final_logits.jsonl[{index}]"
        position = _nonnegative_integer(
            _required(item, "token_position", context), f"{context}.token_position"
        )
        token_id = _nonnegative_integer(
            _required(item, "token_id", context), f"{context}.token_id"
        )
        _require(token_id < VOCABULARY_ROWS, f"{context}.token_id is outside vocabulary")
        _require(token_id == manifest_tokens[index], f"{context}.token_id differs from manifest")
        _require(item.get("sequence_id") == sequence_id, f"{context}.sequence_id differs")
        _require(str(item.get("dtype", "")).upper() == "F32", f"{context}.dtype must be F32")
        _require(item.get("shape") == [VOCABULARY_ROWS], f"{context}.shape must cover the vocabulary")
        _require(item.get("byte_strides") == [4], f"{context}.byte_strides must be [4]")
        _require(item.get("payload_file") == "final_logits.f32", f"{context}.payload_file differs")
        offset = _nonnegative_integer(
            _required(item, "payload_offset", context), f"{context}.payload_offset"
        )
        length = _nonnegative_integer(
            _required(item, "payload_length", context),
            f"{context}.payload_length",
            positive=True,
        )
        _require(length == VOCABULARY_ROWS * 4, f"{context}.payload_length differs")
        _require(offset == previous_end, f"{context} is not contiguous in final_logits.f32")
        _require(offset + length <= binary.stat().st_size, f"{context} exceeds final_logits.f32")
        expected_sha = _required(item, "payload_sha256", context)
        _require(_valid_sha256(expected_sha), f"{context}.payload_sha256 is malformed")
        _require(
            str(expected_sha).lower() == str(declared_hashes[index]).lower(),
            f"{context} hash differs from manifest inventory",
        )
        with binary.open("rb", buffering=0) as stream:
            stream.seek(offset)
            payload = stream.read(length)
        _require(len(payload) == length, f"{context} payload is short")
        _require(hashlib.sha256(payload).hexdigest() == str(expected_sha).lower(), f"{context} payload hash differs")
        values = np.frombuffer(payload, dtype="<f4").copy().reshape(
            VOCABULARY_ROWS, 1, 1, 1
        )
        _require(np.all(np.isfinite(values)), f"{context} contains non-finite logits")
        values.setflags(write=False)
        key = (position, "final_logits")
        _require(key not in boundaries, f"duplicate final logits at token {position}")
        boundaries[key] = TensorPayload(None, values)
        positions.append(position)
        token_ids.append(token_id)
        previous_end = offset + length
    _require(previous_end == binary.stat().st_size, "unindexed bytes remain in final_logits.f32")
    _require(len(set(positions)) == len(positions), "final-logit token positions are not unique")
    return tuple(positions), tuple(token_ids), boundaries


def _load_raw_capture_directory(
    directory: Path,
    *,
    expected_modes: Iterable[str],
    allow_controlled_test: bool,
) -> CaptureDirectory:
    unresolved_root = Path(directory)
    if unresolved_root.is_symlink():
        raise CaptureContractError(f"capture root must not be a symlink: {unresolved_root}")
    try:
        root = unresolved_root.resolve(strict=True)
    except OSError as exc:
        raise CaptureContractError(f"capture root is unavailable: {unresolved_root}") from exc
    _require(root.is_dir(), f"capture root is not a directory: {root}")
    manifest = _read_json(_regular_child(root, "manifest.json"), "manifest")
    _require(manifest.get("format") == RAW_MANIFEST_FORMAT, "unexpected raw manifest format")
    mode = _required(manifest, "mode", "manifest")
    allowed_modes = tuple(expected_modes)
    _require(mode in allowed_modes, f"capture mode {mode!r} is not one of {allowed_modes}")
    _require(mode in {"disabled", "capture"}, "raw equivalence mode must be disabled/capture")
    _require(manifest.get("run_status") == "complete", "capture run is not complete")
    _require(manifest.get("model_sha256_verified_by_tool") is True, "capture did not verify model SHA-256")
    _require(manifest.get("used_for_timing") is False, "equivalence captures must have used_for_timing=false")
    _require(manifest.get("final_logits_written") is True, "full final logits were not written")
    data_class = str(manifest.get("data_class", GENUINE_DATA_CLASS))
    _require(data_class in {GENUINE_DATA_CLASS, CONTROLLED_DATA_CLASS}, "unknown capture data_class")
    if data_class == CONTROLLED_DATA_CLASS and not allow_controlled_test:
        raise CaptureContractError("controlled fixtures are refused unless allow_controlled_test=True")

    queue = _required(manifest, "queue", "manifest")
    _require(isinstance(queue, Mapping), "manifest.queue must be an object")
    stalls = _nonnegative_integer(
        _required(queue, "stall_count", "manifest.queue"), "manifest.queue.stall_count"
    )
    drops = _nonnegative_integer(
        _required(queue, "dropped_record_count", "manifest.queue"),
        "manifest.queue.dropped_record_count",
    )
    _require(drops == 0, "capture contains dropped callback records")
    required_files = ["final_logits.jsonl", "final_logits.f32"]
    if mode == "capture":
        required_files.extend((TENSOR_INDEX_NAME, "tensors.bin"))
    files, directory_digest = _declared_files(
        root, manifest, required_files=required_files
    )
    if mode == "disabled":
        fabricated = sorted({TENSOR_INDEX_NAME, "tensors.bin"} & set(files))
        _require(
            not fabricated,
            "callback-disabled raw capture cannot contain callback tensor files: "
            + ",".join(fabricated),
        )
        _require(
            _nonnegative_integer(manifest.get("records_written", 0), "manifest.records_written") == 0,
            "callback-disabled raw capture reports callback records",
        )

    input_identity, input_identity_sha = _raw_input_identity(manifest)
    positions, token_ids, boundaries = _load_raw_final_logits(root, files, manifest)
    if mode == "capture":
        raw_records = _read_jsonl(files[TENSOR_INDEX_NAME])
        capture_selection = _required(manifest, "capture_selection", "manifest")
        _require(isinstance(capture_selection, Mapping), "manifest.capture_selection must be an object")
        graph_node_count = _nonnegative_integer(
            _required(capture_selection, "graph_node_count", "manifest.capture_selection"),
            "manifest.capture_selection.graph_node_count",
            positive=True,
        )
        try:
            validate_tensor_metadata_records(
                raw_records,
                graph_node_count=graph_node_count,
                require_stable_graph_signature=True,
            )
            parsed = [
                parse_tensor_metadata(record, graph_node_count=graph_node_count)
                for record in raw_records
            ]
        except TraceSchemaError as exc:
            raise CaptureContractError(f"ordinal-qualified tensor metadata is invalid: {exc}") from exc
        _require(
            {item.identity.token_position for item in parsed} == set(positions),
            "tensor metadata/token-position identity mismatch",
        )
        by_role: dict[tuple[int, str], list[TensorMetadataRecord]] = {}
        for item in parsed:
            _require(item.sequence_id == str(input_identity["sequence_id"]), "tensor metadata sequence identity mismatch")
            if item.semantic_role in {spec.semantic_role for spec in INTERNAL_BOUNDARY_SPECS}:
                by_role.setdefault((item.identity.token_position, item.semantic_role), []).append(item)
        for position in positions:
            for spec in INTERNAL_BOUNDARY_SPECS:
                matches = by_role.get((position, spec.semantic_role), [])
                if not matches:
                    raise MissingBoundaryError(
                        f"missing semantic role {spec.semantic_role} at token {position}"
                    )
                if len(matches) != 1:
                    raise AmbiguousBoundaryError(
                        f"ambiguous semantic role {spec.semantic_role} at token {position}; "
                        f"ordinals={[item.identity.callback_ask_ordinal for item in matches]}"
                    )
                item = matches[0]
                _require(item.layer in spec.allowed_layers, f"semantic role {spec.semantic_role} has invalid layer {item.layer}")
                boundaries[(position, spec.semantic_role)] = TensorPayload(
                    item, _load_tensor_payload(root, files, item)
                )

    manifest_count = _nonnegative_integer(
        _required(manifest, "committed_token_count", "manifest"),
        "manifest.committed_token_count",
        positive=True,
    )
    _require(manifest_count == len(token_ids), "manifest committed-token count differs")
    return CaptureDirectory(
        directory=root,
        manifest=manifest,
        input_identity=input_identity,
        input_identity_sha256=input_identity_sha,
        directory_content_sha256=directory_digest,
        mode=str(mode),
        data_class=data_class,
        committed_token_positions=positions,
        committed_token_ids=token_ids,
        queue_stalls=stalls,
        dropped_records=drops,
        boundaries=boundaries,
        independent_internal_reference=False,
        internal_reference_mechanism="none" if mode == "disabled" else "cb_eval",
    )


def load_capture_directory(
    directory: Path,
    *,
    expected_modes: Iterable[str],
    allow_controlled_test: bool = False,
) -> CaptureDirectory:
    """Load a real raw capture or a legacy enabled fixture fail-closed."""

    unresolved = Path(directory)
    if unresolved.is_symlink():
        raise CaptureContractError(f"capture root must not be a symlink: {unresolved}")
    try:
        root = unresolved.resolve(strict=True)
    except OSError as exc:
        raise CaptureContractError(f"capture root is unavailable: {unresolved}") from exc
    manifest = _read_json(_regular_child(root, "manifest.json"), "manifest")
    if manifest.get("format") == RAW_MANIFEST_FORMAT:
        return _load_raw_capture_directory(
            root,
            expected_modes=expected_modes,
            allow_controlled_test=allow_controlled_test,
        )
    return _load_legacy_capture_directory(
        root,
        expected_modes=expected_modes,
        allow_controlled_test=allow_controlled_test,
    )


def _ordered_float_bits(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype == np.float16:
        raw = array.view(np.uint16).astype(np.uint64)
        sign_mask = 1 << 15
        full_mask = (1 << 16) - 1
    elif array.dtype == np.float32:
        raw = array.view(np.uint32).astype(np.uint64)
        sign_mask = 1 << 31
        full_mask = (1 << 32) - 1
    elif array.dtype == np.float64:
        raw64 = array.view(np.uint64).reshape(-1)
        keys = np.empty(raw64.size, dtype=object)
        full_mask = (1 << 64) - 1
        sign_mask = 1 << 63
        flat = array.reshape(-1)
        for index, raw_value in enumerate(raw64):
            integer = int(raw_value)
            keys[index] = (
                sign_mask
                if flat[index] == 0
                else full_mask - integer
                if integer & sign_mask
                else integer + sign_mask
            )
        return keys.reshape(array.shape)
    else:
        raise CaptureContractError("ULP comparison requires float16, float32, or float64")
    keys = np.where((raw & sign_mask) != 0, full_mask - raw, raw + sign_mask)
    return np.where(array == 0, sign_mask, keys)


def ulp_distances(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    disabled = np.asarray(left)
    enabled = np.asarray(right)
    _require(disabled.shape == enabled.shape, "ULP arrays differ in shape")
    _require(disabled.dtype == enabled.dtype, "ULP arrays differ in dtype")
    _require(np.all(np.isfinite(disabled)) and np.all(np.isfinite(enabled)), "ULP arrays must be finite")
    ordered_disabled = _ordered_float_bits(disabled)
    ordered_enabled = _ordered_float_bits(enabled)
    if ordered_disabled.dtype == object:
        values = np.fromiter(
            (
                abs(int(a) - int(b))
                for a, b in zip(
                    ordered_disabled.flat, ordered_enabled.flat, strict=True
                )
            ),
            dtype=np.float64,
            count=disabled.size,
        )
        return values.reshape(disabled.shape)
    return np.abs(
        ordered_disabled.astype(np.int64) - ordered_enabled.astype(np.int64)
    ).astype(np.uint64)


def _percentile(values: np.ndarray, probability: float) -> float:
    return float(np.percentile(values, probability)) if values.size else 0.0


def compare_float_arrays(
    boundary: str,
    layer: int | None,
    token_positions: Sequence[int],
    disabled_arrays: Sequence[np.ndarray],
    enabled_arrays: Sequence[np.ndarray],
    identities: Sequence[OrdinalTensorIdentity] | None,
) -> BoundaryComparison:
    _require(bool(disabled_arrays), f"no arrays supplied for boundary {boundary}")
    _require(len(disabled_arrays) == len(enabled_arrays), f"array count differs for {boundary}")
    if identities is not None:
        _require(len(disabled_arrays) == len(identities), f"identity count differs for {boundary}")
    reference_shape = disabled_arrays[0].shape
    reference_dtype = disabled_arrays[0].dtype
    for disabled, enabled in zip(disabled_arrays, enabled_arrays, strict=True):
        _require(disabled.shape == reference_shape, f"disabled shapes vary for {boundary}")
        _require(enabled.shape == reference_shape, f"enabled shapes vary for {boundary}")
        _require(disabled.dtype == reference_dtype, f"disabled dtypes vary for {boundary}")
        _require(enabled.dtype == reference_dtype, f"enabled dtype differs for {boundary}")
    local_ordinals = (
        {identity.local_graph_ordinal for identity in identities}
        if identities is not None
        else {-1}
    )
    _require(len(local_ordinals) == 1, f"local graph ordinal varies for {boundary}")

    disabled = np.concatenate([array.reshape(-1) for array in disabled_arrays])
    enabled = np.concatenate([array.reshape(-1) for array in enabled_arrays])
    raw_disabled = disabled.view(np.uint8).reshape(disabled.size, disabled.dtype.itemsize)
    raw_enabled = enabled.view(np.uint8).reshape(enabled.size, enabled.dtype.itemsize)
    exact = np.all(raw_disabled == raw_enabled, axis=1)
    absolute = np.abs(disabled.astype(np.float64) - enabled.astype(np.float64))
    denominator = np.maximum.reduce(
        (
            np.abs(disabled.astype(np.float64)),
            np.abs(enabled.astype(np.float64)),
            np.full(disabled.shape, np.finfo(np.float64).tiny),
        )
    )
    relative = absolute / denominator
    ulps = ulp_distances(disabled, enabled)
    exact_fraction = float(np.mean(exact))
    return BoundaryComparison(
        boundary=boundary,
        layer=layer,
        token_positions=len(token_positions),
        local_graph_ordinal=next(iter(local_ordinals)),
        dtype=disabled.dtype.str,
        shape_per_position=json.dumps(list(reference_shape), separators=(",", ":")),
        values=int(disabled.size),
        exact_match_fraction=exact_fraction,
        absolute_error_mean=float(np.mean(absolute)),
        absolute_error_p50=_percentile(absolute, 50),
        absolute_error_p90=_percentile(absolute, 90),
        absolute_error_p99=_percentile(absolute, 99),
        absolute_error_max=float(np.max(absolute)),
        relative_error_mean=float(np.mean(relative)),
        relative_error_p50=_percentile(relative, 50),
        relative_error_p90=_percentile(relative, 90),
        relative_error_p99=_percentile(relative, 99),
        relative_error_max=float(np.max(relative)),
        ulp_p50=_percentile(ulps, 50),
        ulp_p90=_percentile(ulps, 90),
        ulp_p99=_percentile(ulps, 99),
        ulp_max=int(np.max(ulps)),
        callback_disabled_sha256=array_sha256(disabled),
        callback_enabled_sha256=array_sha256(enabled),
        status="pass_bit_exact" if exact_fraction == 1.0 else "fail_difference",
    )


def _identity_difference(left: Mapping[str, Any], right: Mapping[str, Any]) -> str | None:
    keys = sorted(set(left) | set(right))
    for key in keys:
        if left.get(key) != right.get(key):
            return key
    return None


def compare_capture_directories(
    callback_disabled: Path,
    callback_enabled: Path,
    *,
    allow_controlled_test: bool = False,
    require_bit_exact: bool = True,
) -> tuple[EquivalenceResult, CaptureDirectory, CaptureDirectory]:
    """Compare two authenticated directories without writing outputs."""

    disabled = load_capture_directory(
        callback_disabled,
        expected_modes=("disabled",),
        allow_controlled_test=allow_controlled_test,
    )
    enabled = load_capture_directory(
        callback_enabled,
        expected_modes=("capture", "enabled"),
        allow_controlled_test=allow_controlled_test,
    )
    _require(disabled.data_class == enabled.data_class, "capture data classes differ")
    difference = _identity_difference(disabled.input_identity, enabled.input_identity)
    if difference is not None:
        raise InputIdentityMismatch(f"callback comparison input differs at {difference}")
    if disabled.committed_token_positions != enabled.committed_token_positions:
        raise InputIdentityMismatch("callback comparison committed token positions differ")

    comparisons: list[BoundaryComparison] = []
    positions = disabled.committed_token_positions
    independent_internal = disabled.independent_internal_reference
    specs_to_compare = (
        (*INTERNAL_BOUNDARY_SPECS, OUTPUT_BOUNDARY_SPEC)
        if independent_internal
        else (OUTPUT_BOUNDARY_SPEC,)
    )
    for spec in specs_to_compare:
        disabled_arrays: list[np.ndarray] = []
        enabled_arrays: list[np.ndarray] = []
        identities: list[OrdinalTensorIdentity] = []
        for position in positions:
            left = disabled.boundaries[(position, spec.semantic_role)]
            right = enabled.boundaries[(position, spec.semantic_role)]
            if left.metadata is not None and right.metadata is not None:
                if left.metadata.identity.graph_signature != right.metadata.identity.graph_signature:
                    raise InputIdentityMismatch(
                        f"ordinal-qualified graph identity differs for "
                        f"{spec.semantic_role} at token {position}"
                    )
                identities.append(left.metadata.identity)
            elif spec.semantic_role != "final_logits":
                raise MissingBoundaryError(
                    f"independent metadata is absent for {spec.semantic_role} at token {position}"
                )
            disabled_arrays.append(left.values)
            enabled_arrays.append(right.values)
        comparisons.append(
            compare_float_arrays(
                spec.semantic_role,
                spec.layer,
                positions,
                disabled_arrays,
                enabled_arrays,
                identities if identities else None,
            )
        )

    tokens_match = disabled.committed_token_ids == enabled.committed_token_ids
    logits = next(item for item in comparisons if item.boundary == "final_logits")
    output_exact = logits.exact_match_fraction == 1.0
    output_passed = tokens_match and (output_exact if require_bit_exact else True)
    internal_comparisons = [
        item for item in comparisons if item.boundary != "final_logits"
    ]
    if independent_internal:
        internal_exact = all(
            item.exact_match_fraction == 1.0 for item in internal_comparisons
        )
        internal_status = (
            "pass" if (internal_exact if require_bit_exact else True) else "fail"
        )
        missing_independent: tuple[str, ...] = ()
    else:
        internal_status = "blocked_no_independent_non_cb_eval_reference"
        missing_independent = tuple(
            spec.semantic_role for spec in INTERNAL_BOUNDARY_SPECS
        )
    scientific_use_authorized = output_passed and internal_status == "pass"
    status = (
        "pass"
        if scientific_use_authorized
        else "fail"
        if not output_passed or internal_status == "fail"
        else "blocked"
    )
    identity = disabled.input_identity
    result = EquivalenceResult(
        status=status,
        output_equivalence_status="pass" if output_passed else "fail",
        internal_equivalence_status=internal_status,
        scientific_use_authorized=scientific_use_authorized,
        missing_independent_boundaries=missing_independent,
        bit_exact_required=require_bit_exact,
        committed_token_ids_match=tokens_match,
        committed_token_positions=positions,
        callback_disabled_token_ids=disabled.committed_token_ids,
        callback_enabled_token_ids=enabled.committed_token_ids,
        callback_disabled_queue_stalls=disabled.queue_stalls,
        callback_enabled_queue_stalls=enabled.queue_stalls,
        callback_disabled_dropped_records=disabled.dropped_records,
        callback_enabled_dropped_records=enabled.dropped_records,
        model_sha256=str(identity["observed_model_sha256"]),
        llama_cpp_commit=str(identity["llama_cpp_commit"]),
        operation_graph_sha256=str(identity["operation_graph_sha256"]),
        sequence_id=str(identity["sequence_id"]),
        callback_disabled_directory_sha256=disabled.directory_content_sha256,
        callback_enabled_directory_sha256=enabled.directory_content_sha256,
        comparisons=tuple(comparisons),
    )
    return result, disabled, enabled


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def _csv_text(result: EquivalenceResult) -> str:
    common = {
        "overall_status": result.status,
        "output_equivalence_status": result.output_equivalence_status,
        "internal_equivalence_status": result.internal_equivalence_status,
        "scientific_use_authorized": result.scientific_use_authorized,
        "missing_independent_boundaries": ";".join(
            result.missing_independent_boundaries
        ),
        "model_sha256": result.model_sha256,
        "llama_cpp_commit": result.llama_cpp_commit,
        "operation_graph_sha256": result.operation_graph_sha256,
        "sequence_id": result.sequence_id,
        "committed_token_ids_match": result.committed_token_ids_match,
        "callback_disabled_queue_stalls": result.callback_disabled_queue_stalls,
        "callback_enabled_queue_stalls": result.callback_enabled_queue_stalls,
        "callback_disabled_dropped_records": result.callback_disabled_dropped_records,
        "callback_enabled_dropped_records": result.callback_enabled_dropped_records,
        "callback_disabled_directory_sha256": result.callback_disabled_directory_sha256,
        "callback_enabled_directory_sha256": result.callback_enabled_directory_sha256,
        "used_for_timing": False,
        "evidence_grade": "empirical_callback_equivalence",
    }
    rows = [{**common, **asdict(comparison)} for comparison in result.comparisons]
    fields = list(rows[0])
    from io import StringIO

    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _markdown_text(
    result: EquivalenceResult, disabled: CaptureDirectory, enabled: CaptureDirectory
) -> str:
    lines = [
        "# Instrumentation equivalence",
        "",
        f"Status: **{result.status.upper()}**",
        "",
        f"- Token/full-logit output equivalence: {result.output_equivalence_status}",
        f"- Internal-boundary equivalence: {result.internal_equivalence_status}",
        f"- Scientific trace use authorized: {str(result.scientific_use_authorized).lower()}",
        f"- Callback-disabled directory: `{disabled.directory}`",
        f"- Callback-enabled directory: `{enabled.directory}`",
        f"- Sequence: `{result.sequence_id}`",
        f"- Committed token IDs match: {result.committed_token_ids_match}",
        f"- Committed positions: {len(result.committed_token_positions)}",
        "- Full-logit vocabulary rows per position: 248,320",
        f"- Dropped records (disabled/enabled): "
        f"{result.callback_disabled_dropped_records}/{result.callback_enabled_dropped_records}",
        f"- Queue stalls (disabled/enabled): "
        f"{result.callback_disabled_queue_stalls}/{result.callback_enabled_queue_stalls}",
        "- Used for timing: false",
        "",
        "| Boundary | Layer | Values | Exact fraction | Max abs | Max relative | ULP p50 | ULP p90 | ULP p99 | ULP max | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in result.comparisons:
        layer = "final" if item.layer is None else str(item.layer)
        lines.append(
            f"| {item.boundary} | {layer} | {item.values} | "
            f"{item.exact_match_fraction:.9g} | {item.absolute_error_max:.9g} | "
            f"{item.relative_error_max:.9g} | {item.ulp_p50:.9g} | "
            f"{item.ulp_p90:.9g} | {item.ulp_p99:.9g} | {item.ulp_max} | "
            f"{item.status} |"
        )
    lines.extend(
        (
            "",
            "The callback-disabled backend installs no cb_eval callback. Its full logits "
            "are a valid independent output reference, but recurrent state, routed "
            "aggregates, and final hidden state remain unaudited unless a separate "
            "non-cb_eval capture mechanism supplies them.",
            "",
            "This is empirical equivalence evidence for one authenticated fixed input. "
            "Observed maxima are not universal arithmetic bounds.",
            "",
        )
    )
    return "\n".join(lines)


def write_instrumentation_equivalence(
    callback_disabled: Path,
    callback_enabled: Path,
    output_directory: Path,
) -> tuple[Path, Path, EquivalenceResult]:
    """Emit CSV/Markdown only for two genuine, contract-valid directories."""

    result, disabled, enabled = compare_capture_directories(
        callback_disabled,
        callback_enabled,
        allow_controlled_test=False,
        require_bit_exact=True,
    )
    if disabled.data_class != GENUINE_DATA_CLASS or enabled.data_class != GENUINE_DATA_CLASS:
        raise CaptureContractError("artifact emission requires two genuine backend captures")

    output = Path(output_directory).resolve()
    csv_path = output / "instrumentation_equivalence.csv"
    markdown_path = output / "INSTRUMENTATION_EQUIVALENCE.md"
    csv_value = _csv_text(result)
    markdown_value = _markdown_text(result, disabled, enabled)
    _atomic_text(csv_path, csv_value)
    _atomic_text(markdown_path, markdown_value)
    return csv_path, markdown_path, result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--callback-disabled", required=True, type=Path)
    parser.add_argument("--callback-enabled", required=True, type=Path)
    parser.add_argument("--output-directory", required=True, type=Path)
    arguments = parser.parse_args()
    csv_path, markdown_path, result = write_instrumentation_equivalence(
        arguments.callback_disabled,
        arguments.callback_enabled,
        arguments.output_directory,
    )
    print(
        json.dumps(
            {
                "status": result.status,
                "instrumentation_equivalence_csv": csv_path.as_posix(),
                "instrumentation_equivalence_markdown": markdown_path.as_posix(),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if result.status == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
