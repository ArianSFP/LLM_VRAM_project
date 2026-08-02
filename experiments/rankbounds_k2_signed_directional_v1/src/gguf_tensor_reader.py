"""Self-contained, read-only GGUF/Q8_0 tensor reader for suffix replay.

The GGUF is opened through ``mmap.ACCESS_READ``.  Tensor payload access maps
only the requested byte range and dequantizes only requested logical rows or
one expert projection.  No upstream experiment runtime is imported and no
method can return a writable view of the source file.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from math import prod
import mmap
import os
from pathlib import Path
import re
import struct
from types import MappingProxyType
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np


GGUF_MAGIC = b"GGUF"
SUPPORTED_GGUF_VERSIONS = (2, 3)
DEFAULT_ALIGNMENT = 32
Q8_0_BLOCK_ELEMENTS = 32
Q8_0_BLOCK_BYTES = 34
EXPECTED_MODEL_SHA256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
EXPECTED_MODEL_BYTES = 36_903_140_320


class GGUFReadError(ValueError):
    """Malformed, unsupported, or scientifically unexpected GGUF content."""


class GGUFValueType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


class GGMLType(IntEnum):
    F32 = 0
    F16 = 1
    Q8_0 = 8
    I8 = 24
    I16 = 25
    I32 = 26
    I64 = 27
    F64 = 28
    BF16 = 30


GGML_BLOCK_LAYOUTS: Mapping[int, tuple[int, int]] = MappingProxyType(
    {
        int(GGMLType.F32): (1, 4),
        int(GGMLType.F16): (1, 2),
        int(GGMLType.Q8_0): (Q8_0_BLOCK_ELEMENTS, Q8_0_BLOCK_BYTES),
        int(GGMLType.I8): (1, 1),
        int(GGMLType.I16): (1, 2),
        int(GGMLType.I32): (1, 4),
        int(GGMLType.I64): (1, 8),
        int(GGMLType.F64): (1, 8),
        int(GGMLType.BF16): (1, 2),
    }
)
_SCALAR_FORMATS: Mapping[GGUFValueType, str] = MappingProxyType(
    {
        GGUFValueType.UINT8: "<B",
        GGUFValueType.INT8: "<b",
        GGUFValueType.UINT16: "<H",
        GGUFValueType.INT16: "<h",
        GGUFValueType.UINT32: "<I",
        GGUFValueType.INT32: "<i",
        GGUFValueType.FLOAT32: "<f",
        GGUFValueType.BOOL: "<B",
        GGUFValueType.UINT64: "<Q",
        GGUFValueType.INT64: "<q",
        GGUFValueType.FLOAT64: "<d",
    }
)
Q8_0_DTYPE = np.dtype(
    [("scale_bits", "<u2"), ("codes", "i1", (Q8_0_BLOCK_ELEMENTS,))],
    align=False,
)
if Q8_0_DTYPE.itemsize != Q8_0_BLOCK_BYTES:  # pragma: no cover
    raise RuntimeError("Q8_0 structured dtype does not match the GGML layout")

_ROUTED_PATTERN = re.compile(
    r"^blk\.(?P<layer>[0-9]+)\.ffn_(?P<projection>gate|up|down)_exps\.weight$"
)


@dataclass(frozen=True)
class GGUFArraySummary:
    element_type: GGUFValueType
    length: int
    values: tuple[Any, ...] | None


@dataclass(frozen=True)
class TensorDescriptor:
    index: int
    name: str
    dimensions: tuple[int, ...]
    ggml_type: int
    relative_offset: int
    absolute_offset: int
    encoded_bytes: int

    @property
    def element_count(self) -> int:
        return prod(self.dimensions)

    @property
    def end_offset_exclusive(self) -> int:
        return self.absolute_offset + self.encoded_bytes

    @property
    def type_name(self) -> str:
        try:
            return GGMLType(self.ggml_type).name
        except ValueError:
            return f"TYPE_{self.ggml_type}"

    @property
    def logical_shape(self) -> tuple[int, ...]:
        """NumPy order, reversing GGML's contiguous-ne0 dimension order."""

        return tuple(reversed(self.dimensions))


@dataclass(frozen=True)
class GGUFIndex:
    path: Path
    version: int
    metadata: Mapping[str, Any]
    metadata_types: Mapping[str, GGUFValueType]
    tensors: tuple[TensorDescriptor, ...]
    data_offset: int
    alignment: int
    file_size: int
    access_mode: str = "read_only_file_backed_mmap"

    def tensor(self, name: str) -> TensorDescriptor:
        for descriptor in self.tensors:
            if descriptor.name == name:
                return descriptor
        raise KeyError(name)


@dataclass(frozen=True)
class GGUFReadLimits:
    max_tensors: int = 1_000_000
    max_metadata_entries: int = 1_000_000
    max_string_bytes: int = 64 * 1024 * 1024
    max_array_elements: int = 100_000_000
    max_materialized_array_elements: int = 64
    max_dequantized_bytes: int = 256 * 1024 * 1024
    max_encoded_request_bytes: int = 128 * 1024 * 1024


@dataclass(frozen=True)
class QwenGeometryExpectations:
    architecture: str = "qwen35moe"
    layers: int = 40
    experts: int = 256
    selected_experts: int = 8
    hidden_width: int = 2048
    expert_intermediate_width: int = 512
    vocabulary_rows: int = 248_320


@dataclass(frozen=True)
class QwenGeometryValidation:
    architecture: str
    layers: int
    experts: int
    selected_experts: int
    hidden_width: int
    expert_intermediate_width: int
    vocabulary_rows: int
    routed_tensor_count: int
    layer38_attention_kind: str
    layer39_attention_kind: str
    validated_tensor_names: tuple[str, ...]
    metadata_only: bool = True


class _MMapReader:
    def __init__(self, mapped: mmap.mmap, limits: GGUFReadLimits):
        self.mapped = mapped
        self.limits = limits
        self.position = 0

    def _need(self, size: int) -> None:
        if size < 0 or self.position + size > len(self.mapped):
            raise GGUFReadError(
                f"unexpected EOF at byte {self.position}: need {size} bytes"
            )

    def read(self, size: int) -> bytes:
        self._need(size)
        start = self.position
        self.position += size
        return self.mapped[start : start + size]

    def skip(self, size: int) -> None:
        self._need(size)
        self.position += size

    def unpack(self, fmt: str) -> Any:
        size = struct.calcsize(fmt)
        self._need(size)
        value = struct.unpack_from(fmt, self.mapped, self.position)[0]
        self.position += size
        return value

    def uint32(self) -> int:
        return int(self.unpack("<I"))

    def uint64(self) -> int:
        return int(self.unpack("<Q"))

    def string(self, *, materialize: bool = True) -> str | None:
        length = self.uint64()
        if length > self.limits.max_string_bytes:
            raise GGUFReadError(f"GGUF string length {length} exceeds the limit")
        if not materialize:
            self.skip(length)
            return None
        raw = self.read(length)
        try:
            return raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise GGUFReadError("GGUF string is not valid UTF-8") from exc


def _value_type(value: int, context: str) -> GGUFValueType:
    try:
        return GGUFValueType(value)
    except ValueError as exc:
        raise GGUFReadError(f"unknown metadata type {value} in {context}") from exc


def _scalar(reader: _MMapReader, value_type: GGUFValueType) -> Any:
    if value_type == GGUFValueType.STRING:
        return reader.string()
    fmt = _SCALAR_FORMATS.get(value_type)
    if fmt is None:
        raise GGUFReadError(f"{value_type.name} is not a scalar metadata type")
    result = reader.unpack(fmt)
    return bool(result) if value_type == GGUFValueType.BOOL else result


def _metadata_value(reader: _MMapReader, value_type: GGUFValueType) -> Any:
    if value_type != GGUFValueType.ARRAY:
        return _scalar(reader, value_type)
    element_type = _value_type(reader.uint32(), "array element")
    if element_type == GGUFValueType.ARRAY:
        raise GGUFReadError("nested GGUF metadata arrays are unsupported")
    length = reader.uint64()
    if length > reader.limits.max_array_elements:
        raise GGUFReadError(f"GGUF array length {length} exceeds the limit")
    if length <= reader.limits.max_materialized_array_elements:
        values = tuple(_scalar(reader, element_type) for _ in range(length))
    elif element_type == GGUFValueType.STRING:
        for _ in range(length):
            reader.string(materialize=False)
        values = None
    else:
        fmt = _SCALAR_FORMATS.get(element_type)
        if fmt is None:
            raise GGUFReadError(f"unsupported array element type {element_type.name}")
        reader.skip(struct.calcsize(fmt) * length)
        values = None
    return GGUFArraySummary(element_type, length, values)


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _encoded_bytes(ggml_type: int, dimensions: Sequence[int], name: str) -> int:
    layout = GGML_BLOCK_LAYOUTS.get(ggml_type)
    if layout is None:
        raise GGUFReadError(
            f"tensor {name!r} uses unsupported GGML type {ggml_type}; "
            "its byte range cannot be authenticated"
        )
    block_elements, block_bytes = layout
    elements = prod(dimensions)
    if elements % block_elements:
        raise GGUFReadError(
            f"tensor {name!r} element count is not divisible by its block size"
        )
    return elements // block_elements * block_bytes


def read_gguf_index(
    path: str | os.PathLike[str], *, limits: GGUFReadLimits = GGUFReadLimits()
) -> GGUFIndex:
    source = Path(path).resolve(strict=True)
    if not source.is_file() or source.is_symlink():
        raise GGUFReadError("GGUF path must be a regular, non-symlink file")
    if limits.max_materialized_array_elements < 0:
        raise ValueError("metadata materialization limit must be nonnegative")
    file_size = source.stat().st_size
    with source.open("rb", buffering=0) as handle:
        with mmap.mmap(handle.fileno(), length=0, access=mmap.ACCESS_READ) as mapped:
            reader = _MMapReader(mapped, limits)
            if reader.read(4) != GGUF_MAGIC:
                raise GGUFReadError("file does not start with GGUF magic")
            version = reader.uint32()
            if version not in SUPPORTED_GGUF_VERSIONS:
                raise GGUFReadError(f"unsupported GGUF version {version}")
            tensor_count = reader.uint64()
            metadata_count = reader.uint64()
            if tensor_count > limits.max_tensors:
                raise GGUFReadError("tensor count exceeds the configured limit")
            if metadata_count > limits.max_metadata_entries:
                raise GGUFReadError("metadata count exceeds the configured limit")

            metadata: dict[str, Any] = {}
            metadata_types: dict[str, GGUFValueType] = {}
            for _ in range(metadata_count):
                key = reader.string()
                assert key is not None
                if key in metadata:
                    raise GGUFReadError(f"duplicate metadata key {key!r}")
                value_type = _value_type(reader.uint32(), f"metadata {key!r}")
                metadata[key] = _metadata_value(reader, value_type)
                metadata_types[key] = value_type

            raw_tensors: list[tuple[int, str, tuple[int, ...], int, int]] = []
            names: set[str] = set()
            for index in range(tensor_count):
                name = reader.string()
                assert name is not None
                if name in names:
                    raise GGUFReadError(f"duplicate tensor name {name!r}")
                names.add(name)
                dimension_count = reader.uint32()
                if not 1 <= dimension_count <= 4:
                    raise GGUFReadError(
                        f"tensor {name!r} has invalid dimension count {dimension_count}"
                    )
                dimensions = tuple(reader.uint64() for _ in range(dimension_count))
                if any(value <= 0 for value in dimensions):
                    raise GGUFReadError(f"tensor {name!r} has nonpositive dimensions")
                ggml_type = reader.uint32()
                relative_offset = reader.uint64()
                raw_tensors.append(
                    (index, name, dimensions, ggml_type, relative_offset)
                )

            alignment = metadata.get("general.alignment", DEFAULT_ALIGNMENT)
            if (
                isinstance(alignment, bool)
                or not isinstance(alignment, int)
                or alignment <= 0
                or alignment & (alignment - 1)
                or alignment > 1024 * 1024
            ):
                raise GGUFReadError(f"invalid general.alignment {alignment!r}")
            data_offset = _align_up(reader.position, alignment)
            if data_offset > file_size:
                raise GGUFReadError("aligned tensor-data offset exceeds file size")

    tensors: list[TensorDescriptor] = []
    ranges: list[tuple[int, int, str]] = []
    for index, name, dimensions, ggml_type, relative_offset in raw_tensors:
        if relative_offset % alignment:
            raise GGUFReadError(f"tensor {name!r} is not payload-aligned")
        encoded = _encoded_bytes(ggml_type, dimensions, name)
        absolute = data_offset + relative_offset
        end = absolute + encoded
        if absolute < data_offset or end > file_size:
            raise GGUFReadError(f"tensor {name!r} byte range exceeds the file")
        tensors.append(
            TensorDescriptor(
                index, name, dimensions, ggml_type, relative_offset, absolute, encoded
            )
        )
        ranges.append((absolute, end, name))
    ranges.sort()
    for previous, current in zip(ranges, ranges[1:]):
        if current[0] < previous[1]:
            raise GGUFReadError(
                f"tensor overlap between {previous[2]!r} and {current[2]!r}"
            )
    return GGUFIndex(
        path=source,
        version=version,
        metadata=MappingProxyType(metadata),
        metadata_types=MappingProxyType(metadata_types),
        tensors=tuple(tensors),
        data_offset=data_offset,
        alignment=alignment,
        file_size=file_size,
    )


def _require_tensor(
    index: GGUFIndex,
    name: str,
    dimensions: tuple[int, ...],
    ggml_type: GGMLType,
) -> TensorDescriptor:
    try:
        tensor = index.tensor(name)
    except KeyError as exc:
        raise GGUFReadError(f"required tensor is missing: {name}") from exc
    if tensor.dimensions != dimensions:
        raise GGUFReadError(
            f"{name} dimensions {tensor.dimensions}, expected {dimensions}"
        )
    if tensor.ggml_type != int(ggml_type):
        raise GGUFReadError(
            f"{name} type {tensor.type_name}, expected {ggml_type.name}"
        )
    return tensor


def validate_qwen35moe_geometry(
    index: GGUFIndex,
    expectations: QwenGeometryExpectations = QwenGeometryExpectations(),
) -> QwenGeometryValidation:
    metadata = index.metadata
    if metadata.get("general.architecture") != expectations.architecture:
        raise GGUFReadError(
            f"general.architecture must be {expectations.architecture!r}"
        )
    required_metadata = {
        f"{expectations.architecture}.block_count": expectations.layers,
        f"{expectations.architecture}.expert_count": expectations.experts,
        f"{expectations.architecture}.expert_used_count": expectations.selected_experts,
        f"{expectations.architecture}.embedding_length": expectations.hidden_width,
        f"{expectations.architecture}.expert_feed_forward_length": expectations.expert_intermediate_width,
    }
    for key, expected in required_metadata.items():
        observed = metadata.get(key)
        if isinstance(observed, bool) or not isinstance(observed, int):
            raise GGUFReadError(f"required integer metadata {key!r} is absent")
        if observed != expected:
            raise GGUFReadError(f"{key}={observed}, expected {expected}")

    validated: list[str] = []
    routed_matches: dict[tuple[int, str], TensorDescriptor] = {}
    for tensor in index.tensors:
        match = _ROUTED_PATTERN.fullmatch(tensor.name)
        if match is None:
            continue
        key = (int(match.group("layer")), match.group("projection"))
        if key in routed_matches:
            raise GGUFReadError(f"duplicate routed tensor {key}")
        routed_matches[key] = tensor
    expected_routed = {
        (layer, projection)
        for layer in range(expectations.layers)
        for projection in ("gate", "up", "down")
    }
    if set(routed_matches) != expected_routed:
        missing = sorted(expected_routed - set(routed_matches))
        unexpected = sorted(set(routed_matches) - expected_routed)
        raise GGUFReadError(
            f"routed tensor inventory mismatch: missing={missing[:6]}, "
            f"unexpected={unexpected[:6]}"
        )
    for (layer, projection), tensor in sorted(routed_matches.items()):
        expected_dimensions = (
            (
                expectations.hidden_width,
                expectations.expert_intermediate_width,
                expectations.experts,
            )
            if projection in ("gate", "up")
            else (
                expectations.expert_intermediate_width,
                expectations.hidden_width,
                expectations.experts,
            )
        )
        if tensor.dimensions != expected_dimensions or tensor.ggml_type != int(GGMLType.Q8_0):
            raise GGUFReadError(
                f"{tensor.name} must be Q8_0 with dimensions {expected_dimensions}"
            )
        validated.append(tensor.name)

    h = expectations.hidden_width
    i = expectations.expert_intermediate_width
    v = expectations.vocabulary_rows
    common_specs = {
        "output.weight": ((h, v), GGMLType.Q8_0),
        "output_norm.weight": ((h,), GGMLType.F32),
    }
    suffix_specs = {
        # Layer 38 is the observed recurrent GATED_DELTA_NET block.
        "blk.38.attn_norm.weight": ((h,), GGMLType.F32),
        "blk.38.attn_gate.weight": ((h, 4096), GGMLType.Q8_0),
        "blk.38.attn_qkv.weight": ((h, 8192), GGMLType.Q8_0),
        "blk.38.ssm_alpha.weight": ((h, 32), GGMLType.Q8_0),
        "blk.38.ssm_beta.weight": ((h, 32), GGMLType.Q8_0),
        "blk.38.ssm_conv1d.weight": ((4, 8192), GGMLType.F32),
        "blk.38.ssm_dt.bias": ((32,), GGMLType.F32),
        "blk.38.ssm_a": ((32,), GGMLType.F32),
        "blk.38.ssm_norm.weight": ((128,), GGMLType.F32),
        "blk.38.ssm_out.weight": ((4096, h), GGMLType.Q8_0),
        # Layer 39 is the observed full-attention/KV-cache block.
        "blk.39.attn_norm.weight": ((h,), GGMLType.F32),
        "blk.39.attn_q.weight": ((h, 8192), GGMLType.Q8_0),
        "blk.39.attn_k.weight": ((h, 512), GGMLType.Q8_0),
        "blk.39.attn_v.weight": ((h, 512), GGMLType.Q8_0),
        "blk.39.attn_q_norm.weight": ((256,), GGMLType.F32),
        "blk.39.attn_k_norm.weight": ((256,), GGMLType.F32),
        "blk.39.attn_output.weight": ((4096, h), GGMLType.Q8_0),
    }
    for layer in (38, 39):
        suffix_specs.update(
            {
                f"blk.{layer}.post_attention_norm.weight": ((h,), GGMLType.F32),
                f"blk.{layer}.ffn_gate_inp.weight": ((h, expectations.experts), GGMLType.F32),
                f"blk.{layer}.ffn_gate_inp_shexp.weight": ((h,), GGMLType.F32),
                f"blk.{layer}.ffn_gate_shexp.weight": ((h, i), GGMLType.Q8_0),
                f"blk.{layer}.ffn_up_shexp.weight": ((h, i), GGMLType.Q8_0),
                f"blk.{layer}.ffn_down_shexp.weight": ((i, h), GGMLType.Q8_0),
            }
        )
    for name, (dimensions, ggml_type) in {**common_specs, **suffix_specs}.items():
        _require_tensor(index, name, dimensions, ggml_type)
        validated.append(name)
    return QwenGeometryValidation(
        architecture=expectations.architecture,
        layers=expectations.layers,
        experts=expectations.experts,
        selected_experts=expectations.selected_experts,
        hidden_width=h,
        expert_intermediate_width=i,
        vocabulary_rows=v,
        routed_tensor_count=len(routed_matches),
        layer38_attention_kind="GATED_DELTA_NET",
        layer39_attention_kind="FULL_ATTENTION_KV_CACHE",
        validated_tensor_names=tuple(sorted(set(validated))),
    )


class ReadOnlyGGUFTensorReader:
    """Bounded payload access over an already authenticated GGUF index."""

    def __init__(
        self,
        source: GGUFIndex | str | os.PathLike[str],
        *,
        limits: GGUFReadLimits = GGUFReadLimits(),
    ) -> None:
        self.limits = limits
        self.index = source if isinstance(source, GGUFIndex) else read_gguf_index(source, limits=limits)
        self.path = self.index.path

    def tensor(self, name: str) -> TensorDescriptor:
        return self.index.tensor(name)

    def _read_exact_range(self, offset: int, length: int) -> bytes:
        if offset < 0 or length <= 0 or offset + length > self.index.file_size:
            raise GGUFReadError("requested tensor byte range is outside the GGUF")
        if length > self.limits.max_encoded_request_bytes:
            raise MemoryError(
                f"encoded request {length} exceeds limit {self.limits.max_encoded_request_bytes}"
            )
        granularity = mmap.ALLOCATIONGRANULARITY
        mapping_offset = offset - (offset % granularity)
        delta = offset - mapping_offset
        mapping_length = delta + length
        with self.path.open("rb", buffering=0) as handle:
            with mmap.mmap(
                handle.fileno(),
                length=mapping_length,
                access=mmap.ACCESS_READ,
                offset=mapping_offset,
            ) as mapped:
                return bytes(mapped[delta : delta + length])

    def _check_output(self, rows: int, width: int, dtype: np.dtype[Any]) -> None:
        output_bytes = rows * width * dtype.itemsize
        if output_bytes > self.limits.max_dequantized_bytes:
            raise MemoryError(
                f"dequantized request {output_bytes} exceeds limit "
                f"{self.limits.max_dequantized_bytes}"
            )

    @staticmethod
    def _float_dtype(dtype: Any) -> np.dtype[Any]:
        target = np.dtype(dtype)
        if target not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError("dequantization dtype must be float32 or float64")
        return target

    def read_rows(
        self,
        tensor_name: str,
        start: int,
        stop: int,
        *,
        expert: int | None = None,
        dtype: Any = np.float64,
    ) -> np.ndarray:
        descriptor = self.tensor(tensor_name)
        if len(descriptor.dimensions) not in (2, 3):
            raise GGUFReadError("row access requires a two- or three-dimensional tensor")
        input_width, output_rows = descriptor.dimensions[:2]
        if not 0 <= start <= stop <= output_rows or start == stop:
            raise IndexError(f"invalid row range [{start}, {stop})")
        if len(descriptor.dimensions) == 3:
            expert_count = descriptor.dimensions[2]
            if expert is None:
                raise ValueError("three-dimensional tensor access requires an expert ID")
            if not 0 <= expert < expert_count:
                raise IndexError(f"expert {expert} outside [0, {expert_count})")
        elif expert is not None:
            raise ValueError("expert ID is invalid for a two-dimensional tensor")
        target = self._float_dtype(dtype)
        row_count = stop - start
        self._check_output(row_count, input_width, target)
        layout = GGML_BLOCK_LAYOUTS.get(descriptor.ggml_type)
        if layout is None:
            raise GGUFReadError("tensor type has no authenticated row layout")
        block_elements, block_bytes = layout
        if input_width % block_elements:
            raise GGUFReadError("contiguous row width is not block-aligned")
        row_bytes = input_width // block_elements * block_bytes
        expert_bytes = output_rows * row_bytes
        base = descriptor.absolute_offset
        if expert is not None:
            base += expert * expert_bytes
        encoded = self._read_exact_range(base + start * row_bytes, row_count * row_bytes)

        if descriptor.ggml_type == int(GGMLType.Q8_0):
            blocks = np.frombuffer(encoded, dtype=Q8_0_DTYPE).reshape(
                row_count, input_width // Q8_0_BLOCK_ELEMENTS
            )
            scales = blocks["scale_bits"].view("<f2").astype(target, copy=False)
            codes = blocks["codes"].astype(target, copy=False)
            result = (codes * scales[..., None]).reshape(row_count, input_width)
        elif descriptor.ggml_type == int(GGMLType.F32):
            result = np.frombuffer(encoded, dtype="<f4").reshape(row_count, input_width).astype(target, copy=True)
        elif descriptor.ggml_type == int(GGMLType.F16):
            result = np.frombuffer(encoded, dtype="<f2").reshape(row_count, input_width).astype(target, copy=True)
        elif descriptor.ggml_type == int(GGMLType.BF16):
            words = np.frombuffer(encoded, dtype="<u2").astype(np.uint32)
            result = (words << 16).view(np.float32).reshape(row_count, input_width).astype(target, copy=True)
        else:
            raise GGUFReadError(
                f"payload conversion for {descriptor.type_name} is unsupported"
            )
        require_shape = (row_count, input_width)
        if result.shape != require_shape or not np.all(np.isfinite(result)):
            raise GGUFReadError("dequantized row result is malformed or nonfinite")
        result.setflags(write=False)
        return result

    def read_vector(self, tensor_name: str, *, dtype: Any = np.float64) -> np.ndarray:
        descriptor = self.tensor(tensor_name)
        if len(descriptor.dimensions) != 1:
            raise GGUFReadError("vector access requires a one-dimensional tensor")
        width = descriptor.dimensions[0]
        target = self._float_dtype(dtype)
        self._check_output(1, width, target)
        encoded = self._read_exact_range(descriptor.absolute_offset, descriptor.encoded_bytes)
        if descriptor.ggml_type == int(GGMLType.F32):
            result = np.frombuffer(encoded, dtype="<f4").astype(target, copy=True)
        elif descriptor.ggml_type == int(GGMLType.F16):
            result = np.frombuffer(encoded, dtype="<f2").astype(target, copy=True)
        elif descriptor.ggml_type == int(GGMLType.BF16):
            words = np.frombuffer(encoded, dtype="<u2").astype(np.uint32)
            result = (words << 16).view(np.float32).astype(target, copy=True)
        else:
            raise GGUFReadError("vector payload type is unsupported")
        if result.shape != (width,) or not np.all(np.isfinite(result)):
            raise GGUFReadError("decoded vector is malformed or nonfinite")
        result.setflags(write=False)
        return result

    def load_expert_projection(
        self,
        layer: int,
        expert: int,
        projection: str,
        *,
        dtype: Any = np.float64,
    ) -> np.ndarray:
        if layer < 0 or projection not in ("gate", "up", "down"):
            raise ValueError("invalid routed expert projection identity")
        name = f"blk.{layer}.ffn_{projection}_exps.weight"
        descriptor = self.tensor(name)
        return self.read_rows(
            name, 0, descriptor.dimensions[1], expert=expert, dtype=dtype
        )

    def iter_row_chunks(
        self,
        tensor_name: str,
        *,
        rows_per_chunk: int,
        expert: int | None = None,
        dtype: Any = np.float64,
    ) -> Iterator[tuple[int, int, np.ndarray]]:
        if isinstance(rows_per_chunk, bool) or not isinstance(rows_per_chunk, int) or rows_per_chunk <= 0:
            raise ValueError("rows_per_chunk must be a positive integer")
        descriptor = self.tensor(tensor_name)
        if len(descriptor.dimensions) not in (2, 3):
            raise GGUFReadError("chunked row access requires a matrix/expert tensor")
        output_rows = descriptor.dimensions[1]
        for start in range(0, output_rows, rows_per_chunk):
            stop = min(output_rows, start + rows_per_chunk)
            yield start, stop, self.read_rows(
                tensor_name, start, stop, expert=expert, dtype=dtype
            )

    def matvec_chunked(
        self,
        tensor_name: str,
        input_value: object,
        *,
        rows_per_chunk: int = 128,
        expert: int | None = None,
        dtype: Any = np.float64,
    ) -> np.ndarray:
        """Multiply a matrix/expert projection without materializing it whole."""

        descriptor = self.tensor(tensor_name)
        if len(descriptor.dimensions) not in (2, 3):
            raise GGUFReadError("chunked matvec requires a matrix/expert tensor")
        vector = np.asarray(input_value, dtype=self._float_dtype(dtype))
        if vector.ndim != 1 or vector.size != descriptor.dimensions[0]:
            raise ValueError("matvec input differs from the tensor's contiguous width")
        if not np.all(np.isfinite(vector)):
            raise ValueError("matvec input is nonfinite")
        output = np.empty(descriptor.dimensions[1], dtype=vector.dtype)
        for start, stop, rows in self.iter_row_chunks(
            tensor_name,
            rows_per_chunk=rows_per_chunk,
            expert=expert,
            dtype=vector.dtype,
        ):
            output[start:stop] = rows @ vector
        if not np.all(np.isfinite(output)):
            raise GGUFReadError("chunked matvec produced nonfinite output")
        output.setflags(write=False)
        return output

    def expert_matvec_chunked(
        self,
        layer: int,
        expert: int,
        projection: str,
        input_value: object,
        *,
        rows_per_chunk: int = 128,
        dtype: Any = np.float64,
    ) -> np.ndarray:
        if layer < 0 or projection not in ("gate", "up", "down"):
            raise ValueError("invalid routed expert projection identity")
        return self.matvec_chunked(
            f"blk.{layer}.ffn_{projection}_exps.weight",
            input_value,
            rows_per_chunk=rows_per_chunk,
            expert=expert,
            dtype=dtype,
        )


__all__ = [
    "EXPECTED_MODEL_BYTES",
    "EXPECTED_MODEL_SHA256",
    "GGMLType",
    "GGUFArraySummary",
    "GGUFIndex",
    "GGUFReadError",
    "GGUFReadLimits",
    "GGUFValueType",
    "Q8_0_BLOCK_BYTES",
    "Q8_0_BLOCK_ELEMENTS",
    "Q8_0_DTYPE",
    "QwenGeometryExpectations",
    "QwenGeometryValidation",
    "ReadOnlyGGUFTensorReader",
    "TensorDescriptor",
    "read_gguf_index",
    "validate_qwen35moe_geometry",
]
