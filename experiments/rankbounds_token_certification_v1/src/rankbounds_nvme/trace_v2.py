"""Compact, checksummed activation traces for the NVMe sealing experiment.

The v2 format deliberately keeps the tensors needed by the offline evaluator
separate from the much larger calibration-only reference tensors.  NPZ is used
as a simple immutable shard container: shards are written once, are never
overwritten by this module, and are authenticated by SHA-256 before any array
is returned.  Every NPZ is opened with ``allow_pickle=False``.

The reader also accepts the upstream ``rankbounds-qwen-trace-v1`` format.  A
v1 ``swiglu_reference`` is exposed as ``x_down`` because that is the genuine
materialized input of the down projection in the v1 contract.  New traces must
always be written as v2.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from types import MappingProxyType
from typing import Iterator, Mapping, Sequence
import uuid
import zipfile

import numpy as np


TRACE_FORMAT = "rankbounds-qwen-trace-v2"
LEGACY_TRACE_FORMAT = "rankbounds-qwen-trace-v1"
SUPPORTED_TRACE_FORMATS = (TRACE_FORMAT, LEGACY_TRACE_FORMAT)
AUTHORITATIVE_MODEL_SHA256 = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)

QWEN_GEOMETRY: dict[str, int] = {
    "layers": 40,
    "experts": 256,
    "experts_per_token": 8,
    "hidden_size": 2048,
    "expert_size": 512,
}

KEY_ARRAYS = (
    "sample_id",
    "sequence_id",
    "token_position",
    "prompt_domain",
    "context_length",
    "layer",
)
COMPACT_TENSOR_ARRAYS = (
    "x_gu",
    "selected_experts",
    "routing_weights",
    "x_down",
)
COMPACT_ARRAYS = KEY_ARRAYS + COMPACT_TENSOR_ARRAYS
CALIBRATION_ARRAYS = (
    "gate_reference",
    "up_reference",
    "swiglu_reference",
    "down_reference",
    "aggregate_reference",
)
FINAL_OUTPUT_ARRAYS = ("final_logits", "final_output_checksum")
ALLOWED_ARRAYS = set(COMPACT_ARRAYS + CALIBRATION_ARRAYS + FINAL_OUTPUT_ARRAYS)
FLOAT_TENSOR_ARRAYS = (
    "x_gu",
    "routing_weights",
    "x_down",
    "gate_reference",
    "up_reference",
    "swiglu_reference",
    "down_reference",
    "aggregate_reference",
    "final_logits",
)

LEGACY_MANDATORY_ARRAYS = (
    "sample_id",
    "sequence_id",
    "token_position",
    "prompt_domain",
    "context_length",
    "layer",
    "x_gu",
    "selected_experts",
    "routing_weights",
    "gate_reference",
    "up_reference",
    "swiglu_reference",
    "down_reference",
    "aggregate_reference",
)

REQUIRED_BACKEND_FIELDS = (
    "llama_cpp_commit",
    "build_flags",
    "cpu_backend",
    "gpu_backend",
    "kernel_or_operation_identifiers",
    "graph_tensor_names",
    "callback_enabled_disabled_comparison",
    "used_for_timing",
)
REQUIRED_SEMANTICS_FIELDS = (
    "target_output_dtype",
    "raw_array_dtypes",
    "raw_array_byte_strides",
    "dimensions",
    "routing_weight_normalization_scaling_point",
    "gate_up_fusion_semantics",
    "swiglu_materialization_semantics",
    "down_reduction_semantics",
)


def sha256_file(
    path: str | Path, chunk_size: int = 8 * 1024 * 1024
) -> str:
    """Return the lowercase SHA-256 digest of *path* without reading it whole."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            block = stream.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _is_sha256(value: object) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(character in "0123456789abcdef" for character in value)


def _as_text(value: object) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8", errors="strict")
    return str(value)


def _json_clone(value: object) -> object:
    """Make metadata JSON-safe and detach it from caller-owned dictionaries."""

    return json.loads(json.dumps(value))


def _path_within(path: Path, directory: Path) -> bool:
    try:
        path.resolve().relative_to(directory.resolve())
    except ValueError:
        return False
    return True


def _array_description(array: np.ndarray) -> dict[str, object]:
    contiguous = np.ascontiguousarray(array)
    return {
        "dtype": contiguous.dtype.str,
        "shape": [int(value) for value in contiguous.shape],
        "storage_byte_strides": [int(value) for value in contiguous.strides],
    }


def _expected_dimensions(
    geometry: Mapping[str, int], capture_mode: str
) -> dict[str, tuple[int, ...]]:
    active = int(geometry["experts_per_token"])
    hidden = int(geometry["hidden_size"])
    expert = int(geometry["expert_size"])
    result = {
        "x_gu": (hidden,),
        "selected_experts": (active,),
        "routing_weights": (active,),
        "x_down": (active, expert),
    }
    if capture_mode == "calibration_full":
        result.update(
            {
                "gate_reference": (active, expert),
                "up_reference": (active, expert),
                "swiglu_reference": (active, expert),
                "down_reference": (active, hidden),
                "aggregate_reference": (hidden,),
            }
        )
    return result


@dataclass(frozen=True)
class TraceShard:
    """An immutable shard declaration stored in a trace manifest."""

    path: Path
    sha256: str
    records: int
    arrays: Mapping[str, Mapping[str, object]]


@dataclass(frozen=True)
class TraceManifest:
    """Loaded v2 (or read-only legacy v1) manifest."""

    path: Path
    source_format: str
    capture_mode: str
    model_sha256: str
    model_path: str
    geometry: Mapping[str, int]
    backend: Mapping[str, object]
    semantics: Mapping[str, object]
    shards: tuple[TraceShard, ...]

    @property
    def is_legacy(self) -> bool:
        return self.source_format == LEGACY_TRACE_FORMAT

    @classmethod
    def load(
        cls, path: str | Path, *, allow_legacy_v1: bool = True
    ) -> "TraceManifest":
        manifest_path = Path(path).resolve()
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("trace manifest root must be a JSON object")
        source_format = raw.get("format")
        if source_format == LEGACY_TRACE_FORMAT and not allow_legacy_v1:
            raise ValueError("legacy rankbounds-qwen-trace-v1 is disabled")
        if source_format not in SUPPORTED_TRACE_FORMATS:
            raise ValueError(
                f"unsupported trace format {source_format!r}; expected "
                f"{TRACE_FORMAT!r}"
            )

        try:
            geometry = {
                key: int(value)
                for key, value in dict(raw["geometry"]).items()
            }
            model_sha256 = str(raw["model_sha256"]).lower()
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("trace manifest has invalid model or geometry") from exc

        shards: list[TraceShard] = []
        raw_shards = raw.get("shards")
        if not isinstance(raw_shards, list):
            raise ValueError("trace manifest shards must be a list")
        for index, entry in enumerate(raw_shards):
            if not isinstance(entry, dict):
                raise ValueError(f"trace shard entry {index} must be an object")
            relative = Path(str(entry.get("path", "")))
            if not str(relative) or relative.is_absolute():
                raise ValueError(f"trace shard {index} path must be relative")
            resolved = (manifest_path.parent / relative).resolve()
            if not _path_within(resolved, manifest_path.parent):
                raise ValueError(
                    f"trace shard {index} escapes the manifest directory"
                )
            declared_arrays = entry.get("arrays", {})
            if not isinstance(declared_arrays, dict):
                raise ValueError(f"trace shard {index} arrays must be an object")
            try:
                shards.append(
                    TraceShard(
                        path=resolved,
                        sha256=str(entry["sha256"]).lower(),
                        records=int(entry["records"]),
                        arrays=MappingProxyType(
                            {
                                str(name): MappingProxyType(dict(description))
                                for name, description in declared_arrays.items()
                            }
                        ),
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid trace shard entry {index}") from exc

        capture_mode = str(
            raw.get(
                "capture_mode",
                "calibration_full"
                if source_format == LEGACY_TRACE_FORMAT
                else "",
            )
        )
        return cls(
            path=manifest_path,
            source_format=str(source_format),
            capture_mode=capture_mode,
            model_sha256=model_sha256,
            model_path=str(raw.get("model_path", "")),
            geometry=MappingProxyType(geometry),
            backend=MappingProxyType(dict(raw.get("backend", {}))),
            semantics=MappingProxyType(dict(raw.get("semantics", {}))),
            shards=tuple(shards),
        )


@dataclass(frozen=True)
class TraceValidation:
    format: str
    capture_mode: str
    shards: int
    records: int
    sequences: int
    committed_tokens: int
    layers: tuple[int, ...]
    finite_fraction: float


@dataclass(frozen=True, order=True)
class TraceLocation:
    shard: int
    row: int


@dataclass(frozen=True, order=True)
class ProjectionOccurrence:
    """Location and selected-expert slot for one projection occurrence."""

    shard: int
    row: int
    selected_slot: int
    sequence_id: str
    token_position: int
    layer: int
    projection: str
    expert: int


@dataclass(frozen=True)
class TraceIndex:
    """Small metadata-only lookup index for out-of-core evaluation."""

    by_key: Mapping[tuple[str, int, int], TraceLocation]
    by_layer: Mapping[int, tuple[TraceLocation, ...]]
    by_sequence: Mapping[str, tuple[TraceLocation, ...]]
    by_projection_expert: Mapping[
        tuple[int, str, int], tuple[ProjectionOccurrence, ...]
    ]

    def occurrences(
        self, layer: int, projection: str, expert: int
    ) -> tuple[ProjectionOccurrence, ...]:
        if projection not in {"gate", "up", "down"}:
            raise ValueError("projection must be gate, up, or down")
        return self.by_projection_expert.get(
            (int(layer), projection, int(expert)), ()
        )


class TraceDataset:
    """Read and validate an immutable compact trace without enabling pickle."""

    def __init__(
        self,
        manifest: TraceManifest,
        *,
        expected_model_sha256: str | None = None,
        expected_geometry: Mapping[str, int] | None = None,
    ):
        self.manifest = manifest
        self.expected_model_sha256 = (
            None
            if expected_model_sha256 is None
            else expected_model_sha256.lower()
        )
        self.expected_geometry = (
            None
            if expected_geometry is None
            else {key: int(value) for key, value in expected_geometry.items()}
        )

    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        expected_model_sha256: str | None = None,
        expected_geometry: Mapping[str, int] | None = None,
        allow_legacy_v1: bool = True,
    ) -> "TraceDataset":
        manifest = TraceManifest.load(
            path, allow_legacy_v1=allow_legacy_v1
        )
        expected = (
            None
            if expected_model_sha256 is None
            else expected_model_sha256.lower()
        )
        if expected is not None and manifest.model_sha256 != expected:
            raise ValueError(
                "trace model SHA-256 does not match the authoritative GGUF"
            )
        return cls(
            manifest,
            expected_model_sha256=expected,
            expected_geometry=expected_geometry,
        )

    def _verified_archive(
        self, shard: TraceShard
    ) -> dict[str, np.ndarray]:
        if not shard.path.is_file():
            raise FileNotFoundError(shard.path)
        if not _is_sha256(shard.sha256):
            raise ValueError(f"invalid shard SHA-256 declaration: {shard.path}")
        actual = sha256_file(shard.path)
        if actual != shard.sha256:
            raise ValueError(f"trace shard checksum mismatch: {shard.path}")

        # A duplicate ZIP member can otherwise make the logical array selected
        # by a reader ambiguous even though the whole-file hash is valid.
        try:
            with zipfile.ZipFile(shard.path, "r") as zipped:
                members = [
                    name[:-4]
                    for name in zipped.namelist()
                    if name.endswith(".npy")
                ]
                if len(members) != len(set(members)):
                    raise ValueError(
                        f"duplicate NPZ array member in {shard.path}"
                    )
        except zipfile.BadZipFile as exc:
            raise ValueError(f"invalid NPZ shard: {shard.path}") from exc

        try:
            with np.load(shard.path, allow_pickle=False) as archive:
                arrays = {
                    name: np.asarray(archive[name]) for name in archive.files
                }
        except (OSError, ValueError, EOFError) as exc:
            raise ValueError(
                f"could not safely read NPZ shard {shard.path}"
            ) from exc
        if self.manifest.is_legacy and "x_down" not in arrays:
            if "swiglu_reference" not in arrays:
                raise ValueError(
                    f"legacy shard has no swiglu_reference: {shard.path}"
                )
            arrays["x_down"] = arrays["swiglu_reference"]
        return arrays

    def iter_shards(self) -> Iterator[dict[str, np.ndarray]]:
        for shard in self.manifest.shards:
            yield self._verified_archive(shard)

    def read_shard(self, index: int) -> dict[str, np.ndarray]:
        try:
            shard = self.manifest.shards[index]
        except IndexError as exc:
            raise IndexError(f"trace shard index out of range: {index}") from exc
        return self._verified_archive(shard)

    def validate(
        self,
        *,
        require_complete_layers: bool = True,
        require_callback_equivalence: bool = True,
    ) -> TraceValidation:
        self._validate_manifest_contract(
            require_callback_equivalence=require_callback_equivalence
        )
        geometry = self.manifest.geometry
        record_total = 0
        finite_values = 0
        numeric_values = 0
        sequences: set[str] = set()
        layers_seen: set[int] = set()
        seen_keys: set[tuple[str, int, int]] = set()
        token_layers: dict[tuple[str, int], set[int]] = defaultdict(set)
        token_metadata: dict[
            tuple[str, int], tuple[str, str, int]
        ] = {}

        for shard_number, (spec, arrays) in enumerate(
            zip(self.manifest.shards, self.iter_shards(), strict=True)
        ):
            records = self._validate_shard_declaration(
                spec, arrays, shard_number
            )
            self._validate_shapes_and_types(arrays, records, spec.path)

            layer_values = arrays["layer"].astype(np.int64, copy=False)
            token_values = arrays["token_position"].astype(
                np.int64, copy=False
            )
            context_values = arrays["context_length"].astype(
                np.int64, copy=False
            )
            for row in range(records):
                sequence = _as_text(arrays["sequence_id"][row])
                domain = _as_text(arrays["prompt_domain"][row])
                sample = _as_text(arrays["sample_id"][row])
                token = int(token_values[row])
                layer = int(layer_values[row])
                key = (sequence, token, layer)
                if key in seen_keys:
                    raise ValueError(f"duplicate trace record key {key}")
                seen_keys.add(key)
                token_key = (sequence, token)
                metadata = (sample, domain, int(context_values[row]))
                previous = token_metadata.setdefault(token_key, metadata)
                if previous != metadata:
                    raise ValueError(
                        "sample/domain/context metadata differs across layers "
                        f"for committed token {token_key}"
                    )
                token_layers[token_key].add(layer)
                sequences.add(sequence)
                layers_seen.add(layer)

            for name in FLOAT_TENSOR_ARRAYS:
                if name not in arrays:
                    continue
                values = arrays[name]
                numeric_values += int(values.size)
                finite = int(np.count_nonzero(np.isfinite(values)))
                finite_values += finite
                if finite != values.size:
                    raise ValueError(
                        f"nonfinite values in {name} of {spec.path}"
                    )
            record_total += records

        if require_complete_layers:
            expected = set(range(int(geometry["layers"])))
            incomplete = [
                (key, tuple(sorted(expected - observed)))
                for key, observed in token_layers.items()
                if observed != expected
            ]
            if incomplete:
                key, missing = incomplete[0]
                raise ValueError(
                    f"committed token {key} is missing layer records {missing}"
                )

        return TraceValidation(
            format=self.manifest.source_format,
            capture_mode=self.manifest.capture_mode,
            shards=len(self.manifest.shards),
            records=record_total,
            sequences=len(sequences),
            committed_tokens=len(token_layers),
            layers=tuple(sorted(layers_seen)),
            finite_fraction=(
                finite_values / numeric_values if numeric_values else 1.0
            ),
        )

    def _validate_manifest_contract(
        self, *, require_callback_equivalence: bool
    ) -> None:
        manifest = self.manifest
        if not _is_sha256(manifest.model_sha256):
            raise ValueError(
                "trace model_sha256 must be 64 lowercase hexadecimal digits"
            )
        if (
            self.expected_model_sha256 is not None
            and manifest.model_sha256 != self.expected_model_sha256
        ):
            raise ValueError(
                "trace model SHA-256 does not match the authoritative GGUF"
            )
        if not manifest.shards:
            raise ValueError("trace manifest has no shards")

        required_geometry = set(QWEN_GEOMETRY)
        missing_geometry = required_geometry - set(manifest.geometry)
        if missing_geometry:
            raise ValueError(
                "trace geometry misses: "
                + ", ".join(sorted(missing_geometry))
            )
        if any(
            int(manifest.geometry[name]) <= 0 for name in required_geometry
        ):
            raise ValueError("trace geometry values must be positive")
        if self.expected_geometry is not None:
            mismatches = {
                key: (
                    self.expected_geometry[key],
                    manifest.geometry.get(key),
                )
                for key in self.expected_geometry
                if manifest.geometry.get(key) != self.expected_geometry[key]
            }
            if mismatches:
                raise ValueError(
                    "trace geometry does not match authoritative model: "
                    f"{mismatches}"
                )

        if manifest.is_legacy:
            self._validate_legacy_contract()
            return
        if manifest.capture_mode not in {"compact", "calibration_full"}:
            raise ValueError(
                "capture_mode must be compact or calibration_full"
            )
        if not manifest.model_path.strip():
            raise ValueError("v2 manifest must record the model path")

        missing_backend = [
            field
            for field in REQUIRED_BACKEND_FIELDS
            if field not in manifest.backend
        ]
        if missing_backend:
            raise ValueError(
                "trace backend metadata misses: "
                + ", ".join(missing_backend)
            )
        for field in (
            "llama_cpp_commit",
            "cpu_backend",
            "gpu_backend",
        ):
            value = manifest.backend[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"trace backend {field} must be a nonempty string"
                )
        flags = manifest.backend["build_flags"]
        if not isinstance(flags, (list, dict)):
            raise ValueError(
                "trace backend build_flags must be a list or mapping"
            )
        for field in (
            "kernel_or_operation_identifiers",
            "graph_tensor_names",
        ):
            value = manifest.backend[field]
            if not isinstance(value, dict) or not value:
                raise ValueError(
                    f"trace backend {field} must be a nonempty mapping"
                )
        graph_names = manifest.backend["graph_tensor_names"]
        required_graph_names = set(COMPACT_TENSOR_ARRAYS)
        if manifest.capture_mode == "calibration_full":
            required_graph_names.update(CALIBRATION_ARRAYS)
        missing_names = required_graph_names - set(graph_names)
        if missing_names:
            raise ValueError(
                "graph_tensor_names misses: "
                + ", ".join(sorted(missing_names))
            )
        for name in required_graph_names:
            value = graph_names[name]
            if isinstance(value, str):
                valid = bool(value.strip())
            elif isinstance(value, list):
                valid = bool(value) and all(
                    isinstance(item, str) and item.strip() for item in value
                )
            else:
                valid = False
            if not valid:
                raise ValueError(
                    f"graph tensor name for {name} is not documented"
                )
        if manifest.backend["used_for_timing"] is not False:
            raise ValueError(
                "trace callback build must declare used_for_timing=false"
            )
        comparison = manifest.backend[
            "callback_enabled_disabled_comparison"
        ]
        if not isinstance(comparison, dict):
            raise ValueError(
                "callback enabled/disabled comparison must be a mapping"
            )
        if (
            require_callback_equivalence
            and comparison.get("status") != "pass"
        ):
            raise ValueError(
                "callback enabled/disabled comparison has not passed"
            )

        missing_semantics = [
            field
            for field in REQUIRED_SEMANTICS_FIELDS
            if field not in manifest.semantics
        ]
        if missing_semantics:
            raise ValueError(
                "trace semantics metadata misses: "
                + ", ".join(missing_semantics)
            )
        try:
            target_dtype = np.dtype(
                manifest.semantics["target_output_dtype"]
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid target_output_dtype") from exc
        if target_dtype not in (np.dtype("float16"), np.dtype("float32")):
            raise ValueError(
                "target_output_dtype must be float16 or float32"
            )

        expected_dimensions = _expected_dimensions(
            manifest.geometry, manifest.capture_mode
        )
        dimensions = manifest.semantics["dimensions"]
        raw_dtypes = manifest.semantics["raw_array_dtypes"]
        raw_strides = manifest.semantics["raw_array_byte_strides"]
        for label, mapping in (
            ("dimensions", dimensions),
            ("raw_array_dtypes", raw_dtypes),
            ("raw_array_byte_strides", raw_strides),
        ):
            if not isinstance(mapping, dict):
                raise ValueError(f"trace semantics {label} must be a mapping")
        for name, expected in expected_dimensions.items():
            if name not in dimensions:
                raise ValueError(f"trace dimensions misses {name}")
            declared_dimensions = tuple(int(v) for v in dimensions[name])
            if declared_dimensions != expected:
                raise ValueError(
                    f"declared dimensions for {name} are "
                    f"{declared_dimensions}, expected {expected}"
                )
            if name not in raw_dtypes:
                raise ValueError(f"raw_array_dtypes misses {name}")
            try:
                dtype = np.dtype(raw_dtypes[name])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"invalid raw dtype declaration for {name}"
                ) from exc
            if name == "selected_experts":
                if dtype.kind not in "iu":
                    raise ValueError(
                        "selected_experts raw dtype must be integer"
                    )
            elif dtype.kind != "f":
                raise ValueError(f"{name} raw dtype must be floating")
            if name not in raw_strides:
                raise ValueError(f"raw_array_byte_strides misses {name}")
            strides = tuple(int(v) for v in raw_strides[name])
            if len(strides) != len(expected) or any(v <= 0 for v in strides):
                raise ValueError(
                    f"raw byte strides for {name} are invalid"
                )

        for field in (
            "routing_weight_normalization_scaling_point",
            "gate_up_fusion_semantics",
            "swiglu_materialization_semantics",
            "down_reduction_semantics",
        ):
            value = manifest.semantics[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"trace semantics {field} must be a nonempty string"
                )

    def _validate_legacy_contract(self) -> None:
        backend = self.manifest.backend
        semantics = self.manifest.semantics
        if backend.get("used_for_timing") is not False:
            raise ValueError(
                "legacy trace must declare used_for_timing=false"
            )
        comparison = backend.get("instrumented_output_match")
        if (
            not isinstance(comparison, dict)
            or comparison.get("status") != "pass"
        ):
            raise ValueError(
                "legacy instrumented_output_match must record a pass"
            )
        declared = semantics.get("array_dtypes")
        if not isinstance(declared, dict):
            raise ValueError(
                "legacy trace semantics must declare array_dtypes"
            )

    def _validate_shard_declaration(
        self,
        spec: TraceShard,
        arrays: Mapping[str, np.ndarray],
        shard_number: int,
    ) -> int:
        if spec.records <= 0:
            raise ValueError(f"trace shard has no records: {spec.path}")
        mandatory = (
            LEGACY_MANDATORY_ARRAYS
            if self.manifest.is_legacy
            else COMPACT_ARRAYS
        )
        missing = [name for name in mandatory if name not in arrays]
        if missing:
            raise ValueError(
                f"trace shard {spec.path} misses arrays: "
                + ", ".join(missing)
            )
        if not self.manifest.is_legacy:
            unknown = set(arrays) - ALLOWED_ARRAYS
            if unknown:
                raise ValueError(
                    f"trace shard {spec.path} has unknown arrays: "
                    + ", ".join(sorted(unknown))
                )
            has_calibration = {
                name for name in CALIBRATION_ARRAYS if name in arrays
            }
            if self.manifest.capture_mode == "compact" and has_calibration:
                raise ValueError(
                    "compact shard unexpectedly contains calibration arrays"
                )
            if self.manifest.capture_mode == "calibration_full":
                missing_calibration = set(CALIBRATION_ARRAYS) - set(arrays)
                if missing_calibration:
                    raise ValueError(
                        "calibration_full shard misses: "
                        + ", ".join(sorted(missing_calibration))
                    )
                if not any(name in arrays for name in FINAL_OUTPUT_ARRAYS):
                    raise ValueError(
                        "calibration_full requires final_logits or "
                        "final_output_checksum"
                    )
            if not spec.arrays:
                raise ValueError(
                    f"v2 shard {shard_number} lacks array declarations"
                )
            if set(spec.arrays) != set(arrays):
                raise ValueError(
                    f"manifest array set differs from shard {spec.path}"
                )
            for name, array in arrays.items():
                declaration = spec.arrays[name]
                try:
                    declared_dtype = np.dtype(declaration["dtype"])
                    declared_shape = tuple(
                        int(value) for value in declaration["shape"]
                    )
                    declared_strides = tuple(
                        int(value)
                        for value in declaration["storage_byte_strides"]
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"invalid declaration for {name} in {spec.path}"
                    ) from exc
                contiguous = np.ascontiguousarray(array)
                if array.dtype != declared_dtype:
                    raise ValueError(
                        f"{name} dtype {array.dtype} does not match manifest "
                        f"{declared_dtype} in {spec.path}"
                    )
                if array.shape != declared_shape:
                    raise ValueError(
                        f"{name} shape does not match shard declaration"
                    )
                if contiguous.strides != declared_strides:
                    raise ValueError(
                        f"{name} storage strides do not match declaration"
                    )
                if array.dtype.kind == "O":
                    raise ValueError(
                        f"object array is forbidden in {spec.path}: {name}"
                    )
        else:
            declared = self.manifest.semantics["array_dtypes"]
            for name in LEGACY_MANDATORY_ARRAYS:
                if name not in declared:
                    raise ValueError(
                        f"legacy array_dtypes misses {name}"
                    )
                if arrays[name].dtype != np.dtype(declared[name]):
                    raise ValueError(
                        f"legacy dtype mismatch for {name} in {spec.path}"
                    )

        counts = {
            name: int(arrays[name].shape[0])
            for name in mandatory
            if arrays[name].ndim >= 1
        }
        if len(counts) != len(mandatory) or len(set(counts.values())) != 1:
            raise ValueError(
                f"inconsistent leading dimensions in {spec.path}"
            )
        records = next(iter(counts.values()))
        for optional in set(arrays) - set(mandatory):
            if arrays[optional].ndim < 1 or arrays[optional].shape[0] != records:
                raise ValueError(
                    f"{optional} leading dimension differs in {spec.path}"
                )
        if records != spec.records:
            raise ValueError(
                f"manifest says {spec.records} records but {spec.path} "
                f"contains {records}"
            )
        return records

    def _validate_shapes_and_types(
        self,
        arrays: Mapping[str, np.ndarray],
        records: int,
        path: Path,
    ) -> None:
        geometry = self.manifest.geometry
        expected = {
            name: (records,) for name in KEY_ARRAYS
        }
        for name, tail in _expected_dimensions(
            geometry,
            "calibration_full"
            if self.manifest.is_legacy
            else self.manifest.capture_mode,
        ).items():
            expected[name] = (records, *tail)
        for name, shape in expected.items():
            if arrays[name].shape != shape:
                raise ValueError(
                    f"{name} has shape {arrays[name].shape}, expected {shape}"
                )

        for name in ("sample_id",):
            if arrays[name].dtype.kind not in "SUiu":
                raise ValueError(
                    f"{name} must be string or integer in {path}"
                )
        for name in ("sequence_id", "prompt_domain"):
            if arrays[name].dtype.kind not in "SU":
                raise ValueError(f"{name} must be a string array in {path}")
            if any(not _as_text(value).strip() for value in arrays[name]):
                raise ValueError(f"{name} contains an empty value in {path}")
        for name in ("token_position", "context_length", "layer"):
            if arrays[name].dtype.kind not in "iu":
                raise ValueError(f"{name} must be integer in {path}")
        if np.any(arrays["token_position"] < 0):
            raise ValueError(f"token_position must be nonnegative in {path}")
        if np.any(arrays["context_length"] <= 0):
            raise ValueError(f"context_length must be positive in {path}")
        if np.any(arrays["layer"] < 0) or np.any(
            arrays["layer"] >= int(geometry["layers"])
        ):
            raise ValueError(f"layer out of range in {path}")

        selected = arrays["selected_experts"]
        if selected.dtype.kind not in "iu":
            raise ValueError(f"selected_experts must be integer in {path}")
        if np.any(selected < 0) or np.any(
            selected >= int(geometry["experts"])
        ):
            raise ValueError(f"expert ID out of range in {path}")
        if any(np.unique(row).size != row.size for row in selected):
            raise ValueError(
                f"duplicate selected experts within a record in {path}"
            )

        for name in FLOAT_TENSOR_ARRAYS:
            if name in arrays and arrays[name].dtype.kind != "f":
                raise ValueError(f"{name} must have floating dtype in {path}")
        if np.any(arrays["routing_weights"] < 0):
            raise ValueError(
                f"routing_weights must be nonnegative in {path}"
            )

        if not self.manifest.is_legacy:
            raw_dtypes = self.manifest.semantics["raw_array_dtypes"]
            expected_names = set(COMPACT_TENSOR_ARRAYS)
            if self.manifest.capture_mode == "calibration_full":
                expected_names.update(CALIBRATION_ARRAYS)
            for name in expected_names:
                if arrays[name].dtype != np.dtype(raw_dtypes[name]):
                    raise ValueError(
                        f"{name} dtype {arrays[name].dtype} does not match raw "
                        f"backend dtype {np.dtype(raw_dtypes[name])}"
                    )

        if "final_logits" in arrays:
            logits = arrays["final_logits"]
            if logits.ndim != 2 or logits.shape[1] <= 0:
                raise ValueError(
                    f"final_logits must have shape [N, vocabulary] in {path}"
                )
        if "final_output_checksum" in arrays:
            checksums = arrays["final_output_checksum"]
            if checksums.shape != (records,) or checksums.dtype.kind not in "SU":
                raise ValueError(
                    f"final_output_checksum must be a string [N] array in {path}"
                )
            for checksum in checksums:
                if not _is_sha256(_as_text(checksum).lower()):
                    raise ValueError(
                        f"invalid final output checksum in {path}"
                    )


def _prepare_arrays(
    arrays: Mapping[str, object],
) -> dict[str, np.ndarray]:
    if not isinstance(arrays, Mapping):
        raise TypeError("trace shard arrays must be a mapping")
    unknown = set(arrays) - ALLOWED_ARRAYS
    if unknown:
        raise ValueError(
            "unknown trace arrays: " + ", ".join(sorted(unknown))
        )
    missing = set(COMPACT_ARRAYS) - set(arrays)
    if missing:
        raise ValueError(
            "trace shard misses compact arrays: "
            + ", ".join(sorted(missing))
        )
    prepared: dict[str, np.ndarray] = {}
    for name, value in arrays.items():
        array = np.asarray(value)
        if array.dtype.kind == "O":
            raise ValueError(
                f"object dtype is forbidden because allow_pickle=False: {name}"
            )
        if array.ndim < 1:
            raise ValueError(f"trace array must have a record dimension: {name}")
        prepared[name] = np.ascontiguousarray(array)
    counts = {name: array.shape[0] for name, array in prepared.items()}
    if len(set(counts.values())) != 1:
        raise ValueError("all trace arrays must have the same leading dimension")
    if next(iter(counts.values())) <= 0:
        raise ValueError("trace shard must contain at least one record")
    return prepared


def write_trace_shard(
    path: str | Path,
    arrays: Mapping[str, object],
    *,
    compressed: bool = True,
) -> TraceShard:
    """Atomically create a write-once NPZ shard and return its declaration.

    The destination is never overwritten.  A later modification is detected
    by :class:`TraceDataset` through the returned whole-file SHA-256.
    """

    destination = Path(path).resolve()
    if destination.suffix.lower() != ".npz":
        raise ValueError("trace shards must use the .npz extension")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"immutable trace shard already exists: {destination}")
    prepared = _prepare_arrays(arrays)
    temporary = destination.with_name(
        f".{destination.name}.{uuid.uuid4().hex}.tmp.npz"
    )
    try:
        save = np.savez_compressed if compressed else np.savez
        with temporary.open("xb") as stream:
            save(stream, **prepared)
            stream.flush()
            os.fsync(stream.fileno())
        # os.rename refuses an existing destination on Windows.  The explicit
        # check preserves write-once behaviour on platforms where rename may
        # otherwise replace.
        if destination.exists():
            raise FileExistsError(
                f"immutable trace shard already exists: {destination}"
            )
        os.rename(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()

    return TraceShard(
        path=destination,
        sha256=sha256_file(destination),
        records=int(next(iter(prepared.values())).shape[0]),
        arrays=MappingProxyType(
            {
                name: MappingProxyType(_array_description(array))
                for name, array in prepared.items()
            }
        ),
    )


def _serialise_shard(
    shard: TraceShard, manifest_directory: Path
) -> dict[str, object]:
    resolved = shard.path.resolve()
    if not _path_within(resolved, manifest_directory):
        raise ValueError(
            f"trace shard must be inside manifest directory: {resolved}"
        )
    relative = resolved.relative_to(manifest_directory.resolve())
    return {
        "path": relative.as_posix(),
        "sha256": shard.sha256.lower(),
        "records": int(shard.records),
        "arrays": {
            name: dict(description)
            for name, description in shard.arrays.items()
        },
    }


def write_trace_manifest(
    path: str | Path,
    *,
    capture_mode: str,
    model_sha256: str,
    model_path: str | Path,
    geometry: Mapping[str, int],
    backend: Mapping[str, object],
    semantics: Mapping[str, object],
    shards: Sequence[TraceShard],
) -> Path:
    """Atomically write a v2 manifest without overwriting an existing one."""

    destination = Path(path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(
            f"immutable trace manifest already exists: {destination}"
        )
    lowered_hash = model_sha256.lower()
    if not _is_sha256(lowered_hash):
        raise ValueError("model_sha256 must be 64 hexadecimal digits")
    if capture_mode not in {"compact", "calibration_full"}:
        raise ValueError("capture_mode must be compact or calibration_full")
    if not shards:
        raise ValueError("cannot write a trace manifest without shards")
    payload = {
        "format": TRACE_FORMAT,
        "format_version": 2,
        "capture_mode": capture_mode,
        "model_sha256": lowered_hash,
        "model_path": str(Path(model_path)),
        "geometry": {key: int(value) for key, value in geometry.items()},
        "backend": _json_clone(dict(backend)),
        "semantics": _json_clone(dict(semantics)),
        "shards": [
            _serialise_shard(shard, destination.parent) for shard in shards
        ],
    }
    temporary = destination.with_name(
        f".{destination.name}.{uuid.uuid4().hex}.tmp"
    )
    try:
        encoded = (
            json.dumps(payload, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
        with temporary.open("xb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        if destination.exists():
            raise FileExistsError(
                f"immutable trace manifest already exists: {destination}"
            )
        os.rename(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


class TraceWriter:
    """Convenience write-once builder for one trace manifest."""

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        capture_mode: str,
        model_sha256: str,
        model_path: str | Path,
        geometry: Mapping[str, int],
        backend: Mapping[str, object],
        semantics: Mapping[str, object],
        compressed: bool = True,
    ):
        self.manifest_path = Path(manifest_path).resolve()
        self.capture_mode = capture_mode
        self.model_sha256 = model_sha256
        self.model_path = model_path
        self.geometry = dict(geometry)
        self.backend = dict(backend)
        self.semantics = dict(semantics)
        self.compressed = compressed
        self._shards: list[TraceShard] = []
        self._finalized = False

    @property
    def shards(self) -> tuple[TraceShard, ...]:
        return tuple(self._shards)

    def add_shard(
        self, filename: str, arrays: Mapping[str, object]
    ) -> TraceShard:
        if self._finalized:
            raise RuntimeError("trace writer is already finalized")
        relative = Path(filename)
        if (
            relative.is_absolute()
            or relative.name != str(relative)
            or relative.suffix.lower() != ".npz"
        ):
            raise ValueError("shard filename must be a plain relative .npz name")
        shard = write_trace_shard(
            self.manifest_path.parent / relative,
            arrays,
            compressed=self.compressed,
        )
        self._shards.append(shard)
        return shard

    def finalize(self) -> Path:
        if self._finalized:
            raise RuntimeError("trace writer is already finalized")
        result = write_trace_manifest(
            self.manifest_path,
            capture_mode=self.capture_mode,
            model_sha256=self.model_sha256,
            model_path=self.model_path,
            geometry=self.geometry,
            backend=self.backend,
            semantics=self.semantics,
            shards=self._shards,
        )
        self._finalized = True
        return result


def build_trace_index(
    dataset: TraceDataset,
    *,
    validate: bool = True,
    require_complete_layers: bool = True,
) -> TraceIndex:
    """Build a compact layer/projection/expert index without retaining tensors."""

    if validate:
        dataset.validate(require_complete_layers=require_complete_layers)
    by_key: dict[tuple[str, int, int], TraceLocation] = {}
    by_layer: dict[int, list[TraceLocation]] = defaultdict(list)
    by_sequence: dict[str, list[TraceLocation]] = defaultdict(list)
    by_projection_expert: dict[
        tuple[int, str, int], list[ProjectionOccurrence]
    ] = defaultdict(list)

    for shard_number, arrays in enumerate(dataset.iter_shards()):
        records = arrays["layer"].shape[0]
        for row in range(records):
            sequence = _as_text(arrays["sequence_id"][row])
            token = int(arrays["token_position"][row])
            layer = int(arrays["layer"][row])
            location = TraceLocation(shard_number, row)
            key = (sequence, token, layer)
            if key in by_key:
                raise ValueError(f"duplicate trace record key {key}")
            by_key[key] = location
            by_layer[layer].append(location)
            by_sequence[sequence].append(location)
            for selected_slot, selected_expert in enumerate(
                arrays["selected_experts"][row]
            ):
                expert = int(selected_expert)
                for projection in ("gate", "up", "down"):
                    occurrence = ProjectionOccurrence(
                        shard=shard_number,
                        row=row,
                        selected_slot=selected_slot,
                        sequence_id=sequence,
                        token_position=token,
                        layer=layer,
                        projection=projection,
                        expert=expert,
                    )
                    by_projection_expert[
                        (layer, projection, expert)
                    ].append(occurrence)

    return TraceIndex(
        by_key=MappingProxyType(dict(by_key)),
        by_layer=MappingProxyType(
            {key: tuple(value) for key, value in by_layer.items()}
        ),
        by_sequence=MappingProxyType(
            {key: tuple(value) for key, value in by_sequence.items()}
        ),
        by_projection_expert=MappingProxyType(
            {
                key: tuple(value)
                for key, value in by_projection_expert.items()
            }
        ),
    )


def validate_trace(
    manifest_path: str | Path,
    *,
    expected_model_sha256: str | None = None,
    expected_geometry: Mapping[str, int] | None = None,
    require_complete_layers: bool = True,
    require_callback_equivalence: bool = True,
) -> TraceValidation:
    """Open and fully validate a trace in one call."""

    return TraceDataset.open(
        manifest_path,
        expected_model_sha256=expected_model_sha256,
        expected_geometry=expected_geometry,
    ).validate(
        require_complete_layers=require_complete_layers,
        require_callback_equivalence=require_callback_equivalence,
    )


__all__ = [
    "ALLOWED_ARRAYS",
    "AUTHORITATIVE_MODEL_SHA256",
    "CALIBRATION_ARRAYS",
    "COMPACT_ARRAYS",
    "COMPACT_TENSOR_ARRAYS",
    "KEY_ARRAYS",
    "LEGACY_TRACE_FORMAT",
    "ProjectionOccurrence",
    "QWEN_GEOMETRY",
    "TRACE_FORMAT",
    "TraceDataset",
    "TraceIndex",
    "TraceLocation",
    "TraceManifest",
    "TraceShard",
    "TraceValidation",
    "TraceWriter",
    "build_trace_index",
    "sha256_file",
    "validate_trace",
    "write_trace_manifest",
    "write_trace_shard",
]
