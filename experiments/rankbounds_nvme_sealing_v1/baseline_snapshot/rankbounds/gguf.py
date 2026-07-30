"""Small, read-only GGUF metadata and tensor-table reader.

The implementation intentionally stops at tensor descriptors.  Quantized
payload access lives in :mod:`rankbounds.q8_store`, where source Q8_0 scale
bits and integer codes are exposed without a dequantize/requantize round trip.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from math import prod
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Iterator, Mapping, Sequence
import os
import re
import struct


GGUF_MAGIC = b"GGUF"
GGUF_SUPPORTED_VERSIONS = frozenset((2, 3))
GGUF_DEFAULT_ALIGNMENT = 32
Q8_0_BLOCK_WEIGHTS = 32
Q8_0_BLOCK_BYTES = 34


class GGUFFormatError(ValueError):
    """Raised when a GGUF header or tensor table is malformed or unsupported."""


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
    Q4_0 = 2
    Q4_1 = 3
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    Q8_1 = 9
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    Q8_K = 15
    IQ2_XXS = 16
    IQ2_XS = 17
    IQ3_XXS = 18
    IQ1_S = 19
    IQ4_NL = 20
    IQ3_S = 21
    IQ2_S = 22
    IQ4_XS = 23
    I8 = 24
    I16 = 25
    I32 = 26
    I64 = 27
    F64 = 28
    IQ1_M = 29
    BF16 = 30
    TQ1_0 = 34
    TQ2_0 = 35
    MXFP4 = 39


# (weights represented by one encoded block, encoded bytes in that block).
# Only layouts used for byte-range validation are listed. Unknown future
# types remain discoverable, but callers may request strict rejection.
GGML_BLOCK_LAYOUTS: Mapping[int, tuple[int, int]] = MappingProxyType(
    {
        int(GGMLType.F32): (1, 4),
        int(GGMLType.F16): (1, 2),
        int(GGMLType.Q4_0): (32, 18),
        int(GGMLType.Q4_1): (32, 20),
        int(GGMLType.Q5_0): (32, 22),
        int(GGMLType.Q5_1): (32, 24),
        int(GGMLType.Q8_0): (Q8_0_BLOCK_WEIGHTS, Q8_0_BLOCK_BYTES),
        int(GGMLType.Q8_1): (32, 36),
        int(GGMLType.Q2_K): (256, 84),
        int(GGMLType.Q3_K): (256, 110),
        int(GGMLType.Q4_K): (256, 144),
        int(GGMLType.Q5_K): (256, 176),
        int(GGMLType.Q6_K): (256, 210),
        int(GGMLType.Q8_K): (256, 292),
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

_ROUTED_NAME = re.compile(
    r"^blk\.(?P<layer>[0-9]+)\.ffn_(?P<projection>gate|up|down)_exps\.weight$"
)
_PROJECTION_ORDER = {"gate": 0, "up": 1, "down": 2}


@dataclass(frozen=True)
class GGUFArray:
    """A metadata array.

    ``values`` is ``None`` when the array exceeded the configured
    materialization threshold. Its elements were still parsed/skipped safely,
    and ``length`` remains authoritative.
    """

    element_type: GGUFValueType
    length: int
    values: tuple[Any, ...] | None

    @property
    def materialized(self) -> bool:
        return self.values is not None


@dataclass(frozen=True)
class GGUFTensor:
    """One tensor descriptor from the GGUF tensor table."""

    index: int
    name: str
    dimensions: tuple[int, ...]
    ggml_type: int
    relative_offset: int
    data_offset: int

    @property
    def n_dimensions(self) -> int:
        return len(self.dimensions)

    @property
    def n_elements(self) -> int:
        return prod(self.dimensions)

    @property
    def absolute_offset(self) -> int:
        return self.data_offset + self.relative_offset

    @property
    def type_name(self) -> str:
        return ggml_type_name(self.ggml_type)

    @property
    def block_layout(self) -> tuple[int, int] | None:
        return GGML_BLOCK_LAYOUTS.get(self.ggml_type)

    @property
    def encoded_nbytes(self) -> int | None:
        layout = self.block_layout
        if layout is None:
            return None
        block_weights, block_bytes = layout
        if self.n_elements % block_weights:
            raise GGUFFormatError(
                f"tensor {self.name!r} has {self.n_elements} elements, not a "
                f"multiple of block size {block_weights} for {self.type_name}"
            )
        return self.n_elements // block_weights * block_bytes

    @property
    def end_offset(self) -> int | None:
        nbytes = self.encoded_nbytes
        return None if nbytes is None else self.absolute_offset + nbytes

    @property
    def bits_per_weight(self) -> float | None:
        layout = self.block_layout
        if layout is None:
            return None
        block_weights, block_bytes = layout
        return block_bytes * 8.0 / block_weights


@dataclass(frozen=True)
class RoutedExpertTensor:
    """Validated routed-expert projection tensor."""

    layer: int
    projection: str
    tensor: GGUFTensor
    input_size: int
    output_size: int
    expert_count: int
    blocks_per_row: int
    row_nbytes: int
    expert_nbytes: int

    def expert_absolute_offset(self, expert_id: int) -> int:
        if not 0 <= expert_id < self.expert_count:
            raise IndexError(
                f"expert {expert_id} outside [0, {self.expert_count}) "
                f"for {self.tensor.name}"
            )
        return self.tensor.absolute_offset + expert_id * self.expert_nbytes


@dataclass(frozen=True)
class GGUFFile:
    """Parsed, immutable GGUF header and tensor inventory."""

    path: Path
    version: int
    metadata: Mapping[str, Any]
    metadata_types: Mapping[str, GGUFValueType]
    tensors: tuple[GGUFTensor, ...]
    data_offset: int
    alignment: int
    file_size: int

    @property
    def tensor_count(self) -> int:
        return len(self.tensors)

    @property
    def metadata_count(self) -> int:
        return len(self.metadata)

    def tensor(self, name: str) -> GGUFTensor:
        for tensor in self.tensors:
            if tensor.name == name:
                return tensor
        raise KeyError(name)

    def tensors_by_type(self, ggml_type: int | GGMLType) -> tuple[GGUFTensor, ...]:
        type_id = int(ggml_type)
        return tuple(tensor for tensor in self.tensors if tensor.ggml_type == type_id)

    def discover_routed_expert_tensors(
        self,
        **kwargs: Any,
    ) -> tuple[RoutedExpertTensor, ...]:
        return discover_routed_expert_tensors(self, **kwargs)

    def validate_layout(self, *, strict_tensor_types: bool = False) -> None:
        validate_tensor_layout(self, strict_tensor_types=strict_tensor_types)


@dataclass(frozen=True)
class GGUFReadLimits:
    """Bounds used to reject unreasonable lengths before allocation."""

    max_tensors: int = 10_000_000
    max_metadata_entries: int = 10_000_000
    max_string_bytes: int = 64 * 1024 * 1024
    max_array_elements: int = 100_000_000
    max_materialized_array_elements: int = 4096
    buffer_bytes: int = 1024 * 1024


class _BinaryReader:
    def __init__(self, file_obj: Any, file_size: int, limits: GGUFReadLimits):
        self._file = file_obj
        self.file_size = file_size
        self.limits = limits
        self.position = 0
        self._buffer = b""
        self._buffer_start = -1

    def _check_available(self, size: int) -> None:
        if size < 0 or self.position + size > self.file_size:
            raise GGUFFormatError(
                f"unexpected EOF at byte {self.position}: need {size} bytes, "
                f"file size is {self.file_size}"
            )

    def read(self, size: int) -> bytes:
        self._check_available(size)
        if size == 0:
            return b""

        buffer_end = self._buffer_start + len(self._buffer)
        if (
            self._buffer_start <= self.position
            and self.position + size <= buffer_end
        ):
            offset = self.position - self._buffer_start
            result = self._buffer[offset : offset + size]
            self.position += size
            return result

        if size > self.limits.buffer_bytes:
            self._file.seek(self.position)
            result = self._file.read(size)
            if len(result) != size:
                raise GGUFFormatError(f"short read at byte {self.position}")
            self.position += size
            return result

        self._file.seek(self.position)
        self._buffer_start = self.position
        self._buffer = self._file.read(
            min(self.limits.buffer_bytes, self.file_size - self.position)
        )
        if len(self._buffer) < size:
            raise GGUFFormatError(f"short buffered read at byte {self.position}")
        result = self._buffer[:size]
        self.position += size
        return result

    def skip(self, size: int) -> None:
        self._check_available(size)
        self.position += size

    def unpack(self, fmt: str) -> Any:
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self.read(size))[0]

    def uint32(self) -> int:
        return int(self.unpack("<I"))

    def uint64(self) -> int:
        return int(self.unpack("<Q"))

    def string(self, *, materialize: bool = True) -> str | None:
        length = self.uint64()
        if length > self.limits.max_string_bytes:
            raise GGUFFormatError(
                f"string length {length} exceeds configured limit "
                f"{self.limits.max_string_bytes}"
            )
        if not materialize:
            self.skip(length)
            return None
        raw = self.read(length)
        try:
            return raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise GGUFFormatError(
                f"invalid UTF-8 string ending near byte {self.position}"
            ) from exc


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _value_type(raw_type: int, *, context: str) -> GGUFValueType:
    try:
        return GGUFValueType(raw_type)
    except ValueError as exc:
        raise GGUFFormatError(
            f"unknown GGUF metadata type {raw_type} in {context}"
        ) from exc


def _read_scalar(
    reader: _BinaryReader,
    value_type: GGUFValueType,
    *,
    materialize_string: bool = True,
) -> Any:
    if value_type == GGUFValueType.STRING:
        return reader.string(materialize=materialize_string)
    fmt = _SCALAR_FORMATS.get(value_type)
    if fmt is None:
        raise GGUFFormatError(f"{value_type.name} is not a scalar type")
    value = reader.unpack(fmt)
    if value_type == GGUFValueType.BOOL:
        return bool(value)
    return value


def _skip_array_values(
    reader: _BinaryReader, element_type: GGUFValueType, length: int
) -> None:
    if element_type == GGUFValueType.STRING:
        for _ in range(length):
            reader.string(materialize=False)
        return
    fmt = _SCALAR_FORMATS.get(element_type)
    if fmt is None:
        raise GGUFFormatError(
            f"nested or unsupported array element type {element_type.name}"
        )
    reader.skip(struct.calcsize(fmt) * length)


def _read_metadata_value(
    reader: _BinaryReader, value_type: GGUFValueType
) -> Any:
    if value_type != GGUFValueType.ARRAY:
        return _read_scalar(reader, value_type)

    element_type = _value_type(reader.uint32(), context="array element")
    if element_type == GGUFValueType.ARRAY:
        raise GGUFFormatError("nested GGUF metadata arrays are not supported")
    length = reader.uint64()
    if length > reader.limits.max_array_elements:
        raise GGUFFormatError(
            f"array length {length} exceeds configured limit "
            f"{reader.limits.max_array_elements}"
        )

    if length <= reader.limits.max_materialized_array_elements:
        values = tuple(_read_scalar(reader, element_type) for _ in range(length))
    else:
        _skip_array_values(reader, element_type, length)
        values = None
    return GGUFArray(element_type=element_type, length=length, values=values)


def _positive_metadata_int(
    gguf: GGUFFile, key: str, fallback: int | None = None
) -> int | None:
    value = gguf.metadata.get(key, fallback)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise GGUFFormatError(f"metadata {key!r} must be a positive integer")
    return value


def ggml_type_name(ggml_type: int) -> str:
    try:
        return GGMLType(ggml_type).name
    except ValueError:
        return f"TYPE_{ggml_type}"


def read_gguf(
    path: str | os.PathLike[str],
    *,
    validate: bool = True,
    strict_tensor_types: bool = False,
    limits: GGUFReadLimits | None = None,
    max_materialized_array_elements: int | None = None,
) -> GGUFFile:
    """Parse a GGUF v2/v3 header without reading tensor payloads.

    Large metadata arrays are scanned but not retained by default. Set
    ``max_materialized_array_elements`` to override the corresponding read
    limit without constructing a full :class:`GGUFReadLimits` instance.
    """

    source = Path(path).expanduser().resolve()
    configured = limits or GGUFReadLimits()
    if max_materialized_array_elements is not None:
        configured = GGUFReadLimits(
            max_tensors=configured.max_tensors,
            max_metadata_entries=configured.max_metadata_entries,
            max_string_bytes=configured.max_string_bytes,
            max_array_elements=configured.max_array_elements,
            max_materialized_array_elements=max_materialized_array_elements,
            buffer_bytes=configured.buffer_bytes,
        )
    if configured.max_materialized_array_elements < 0:
        raise ValueError("max_materialized_array_elements must be non-negative")

    file_size = source.stat().st_size
    with source.open("rb") as file_obj:
        reader = _BinaryReader(file_obj, file_size, configured)
        if reader.read(4) != GGUF_MAGIC:
            raise GGUFFormatError(f"{source} is not a GGUF file")
        version = reader.uint32()
        if version not in GGUF_SUPPORTED_VERSIONS:
            raise GGUFFormatError(
                f"unsupported GGUF version {version}; supported versions are "
                f"{sorted(GGUF_SUPPORTED_VERSIONS)}"
            )

        tensor_count = reader.uint64()
        metadata_count = reader.uint64()
        if tensor_count > configured.max_tensors:
            raise GGUFFormatError(
                f"tensor count {tensor_count} exceeds limit "
                f"{configured.max_tensors}"
            )
        if metadata_count > configured.max_metadata_entries:
            raise GGUFFormatError(
                f"metadata count {metadata_count} exceeds limit "
                f"{configured.max_metadata_entries}"
            )

        metadata: dict[str, Any] = {}
        metadata_types: dict[str, GGUFValueType] = {}
        for _ in range(metadata_count):
            key = reader.string()
            assert key is not None
            if key in metadata:
                raise GGUFFormatError(f"duplicate metadata key {key!r}")
            value_type = _value_type(reader.uint32(), context=f"metadata {key!r}")
            metadata[key] = _read_metadata_value(reader, value_type)
            metadata_types[key] = value_type

        temporary_tensors: list[
            tuple[int, str, tuple[int, ...], int, int]
        ] = []
        tensor_names: set[str] = set()
        for index in range(tensor_count):
            name = reader.string()
            assert name is not None
            if name in tensor_names:
                raise GGUFFormatError(f"duplicate tensor name {name!r}")
            tensor_names.add(name)

            n_dimensions = reader.uint32()
            if not 1 <= n_dimensions <= 4:
                raise GGUFFormatError(
                    f"tensor {name!r} has invalid dimension count {n_dimensions}"
                )
            dimensions = tuple(reader.uint64() for _ in range(n_dimensions))
            if any(dimension <= 0 for dimension in dimensions):
                raise GGUFFormatError(
                    f"tensor {name!r} has non-positive dimensions {dimensions}"
                )
            ggml_type = reader.uint32()
            relative_offset = reader.uint64()
            temporary_tensors.append(
                (index, name, dimensions, ggml_type, relative_offset)
            )

        alignment_raw = metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT)
        if (
            isinstance(alignment_raw, bool)
            or not isinstance(alignment_raw, int)
            or alignment_raw <= 0
            or alignment_raw & (alignment_raw - 1)
            or alignment_raw > 1024 * 1024
        ):
            raise GGUFFormatError(
                f"invalid general.alignment value {alignment_raw!r}"
            )
        alignment = alignment_raw
        data_offset = _align_up(reader.position, alignment)
        if data_offset > file_size:
            raise GGUFFormatError(
                f"aligned tensor-data offset {data_offset} exceeds file size "
                f"{file_size}"
            )

    tensors = tuple(
        GGUFTensor(
            index=index,
            name=name,
            dimensions=dimensions,
            ggml_type=ggml_type,
            relative_offset=relative_offset,
            data_offset=data_offset,
        )
        for index, name, dimensions, ggml_type, relative_offset
        in temporary_tensors
    )
    result = GGUFFile(
        path=source,
        version=version,
        metadata=MappingProxyType(metadata),
        metadata_types=MappingProxyType(metadata_types),
        tensors=tensors,
        data_offset=data_offset,
        alignment=alignment,
        file_size=file_size,
    )
    if validate:
        validate_tensor_layout(result, strict_tensor_types=strict_tensor_types)
    return result


def validate_tensor_layout(
    gguf: GGUFFile, *, strict_tensor_types: bool = False
) -> None:
    """Validate alignment, known encoded sizes, bounds, and overlaps."""

    known_ranges: list[tuple[int, int, str]] = []
    for tensor in gguf.tensors:
        if tensor.relative_offset % gguf.alignment:
            raise GGUFFormatError(
                f"tensor {tensor.name!r} relative offset "
                f"{tensor.relative_offset} is not {gguf.alignment}-byte aligned"
            )
        if tensor.absolute_offset < gguf.data_offset:
            raise GGUFFormatError(
                f"tensor {tensor.name!r} begins before the data section"
            )
        if tensor.absolute_offset > gguf.file_size:
            raise GGUFFormatError(
                f"tensor {tensor.name!r} begins beyond end of file"
            )

        nbytes = tensor.encoded_nbytes
        if nbytes is None:
            if strict_tensor_types:
                raise GGUFFormatError(
                    f"no encoded-size layout for tensor {tensor.name!r} type "
                    f"{tensor.type_name}"
                )
            continue
        end = tensor.absolute_offset + nbytes
        if end > gguf.file_size:
            raise GGUFFormatError(
                f"tensor {tensor.name!r} ends at {end}, beyond file size "
                f"{gguf.file_size}"
            )
        known_ranges.append((tensor.absolute_offset, end, tensor.name))

    known_ranges.sort()
    for previous, current in zip(known_ranges, known_ranges[1:]):
        if current[0] < previous[1]:
            raise GGUFFormatError(
                f"tensor payload overlap: {previous[2]!r} ends at "
                f"{previous[1]}, but {current[2]!r} begins at {current[0]}"
            )


def discover_routed_expert_tensors(
    gguf: GGUFFile,
    *,
    expected_layers: int | None = None,
    expected_experts: int | None = None,
    expected_hidden_size: int | None = None,
    expected_expert_size: int | None = None,
    require_complete: bool = True,
    require_q8_0: bool = True,
) -> tuple[RoutedExpertTensor, ...]:
    """Discover and validate ``blk.N.ffn_{gate,up,down}_exps.weight`` tensors."""

    matches: dict[tuple[int, str], GGUFTensor] = {}
    for tensor in gguf.tensors:
        match = _ROUTED_NAME.fullmatch(tensor.name)
        if match is None:
            continue
        key = (int(match.group("layer")), match.group("projection"))
        if key in matches:
            raise GGUFFormatError(f"duplicate routed tensor for {key}")
        matches[key] = tensor
    if not matches:
        raise GGUFFormatError("no routed-expert projection tensors found")

    architecture = gguf.metadata.get("general.architecture")
    architecture_prefix = architecture if isinstance(architecture, str) else None

    def architecture_int(suffix: str) -> int | None:
        if architecture_prefix is None:
            return None
        return _positive_metadata_int(
            gguf, f"{architecture_prefix}.{suffix}", fallback=None
        )

    layers = (
        architecture_int("block_count")
        if expected_layers is None
        else expected_layers
    )
    experts = (
        architecture_int("expert_count")
        if expected_experts is None
        else expected_experts
    )
    hidden = (
        architecture_int("embedding_length")
        if expected_hidden_size is None
        else expected_hidden_size
    )
    expert_size = (
        architecture_int("expert_feed_forward_length")
        if expected_expert_size is None
        else expected_expert_size
    )

    first_tensor = next(iter(matches.values()))
    if len(first_tensor.dimensions) != 3:
        raise GGUFFormatError(
            f"routed tensor {first_tensor.name!r} is not three-dimensional"
        )
    first_match = _ROUTED_NAME.fullmatch(first_tensor.name)
    assert first_match is not None
    if first_match.group("projection") in ("gate", "up"):
        inferred_hidden, inferred_expert_size, inferred_experts = (
            first_tensor.dimensions
        )
    else:
        inferred_expert_size, inferred_hidden, inferred_experts = (
            first_tensor.dimensions
        )
    layers = (max(layer for layer, _ in matches) + 1) if layers is None else layers
    experts = inferred_experts if experts is None else experts
    hidden = inferred_hidden if hidden is None else hidden
    expert_size = inferred_expert_size if expert_size is None else expert_size

    for label, value in (
        ("layer count", layers),
        ("expert count", experts),
        ("hidden size", hidden),
        ("expert size", expert_size),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise GGUFFormatError(f"invalid {label}: {value!r}")

    if require_complete:
        expected_keys = {
            (layer, projection)
            for layer in range(layers)
            for projection in _PROJECTION_ORDER
        }
        missing = sorted(
            expected_keys - matches.keys(),
            key=lambda item: (item[0], _PROJECTION_ORDER[item[1]]),
        )
        unexpected = sorted(
            matches.keys() - expected_keys,
            key=lambda item: (item[0], _PROJECTION_ORDER[item[1]]),
        )
        if missing or unexpected:
            raise GGUFFormatError(
                f"incomplete routed tensor inventory; missing={missing[:12]}, "
                f"unexpected={unexpected[:12]}"
            )

    result: list[RoutedExpertTensor] = []
    for (layer, projection), tensor in sorted(
        matches.items(), key=lambda item: (item[0][0], _PROJECTION_ORDER[item[0][1]])
    ):
        if require_q8_0 and tensor.ggml_type != int(GGMLType.Q8_0):
            raise GGUFFormatError(
                f"routed tensor {tensor.name!r} is {tensor.type_name}, not Q8_0"
            )
        expected_dimensions = (
            (hidden, expert_size, experts)
            if projection in ("gate", "up")
            else (expert_size, hidden, experts)
        )
        if tensor.dimensions != expected_dimensions:
            raise GGUFFormatError(
                f"routed tensor {tensor.name!r} dimensions "
                f"{tensor.dimensions} != expected {expected_dimensions}"
            )
        input_size, output_size, tensor_experts = tensor.dimensions
        if input_size % Q8_0_BLOCK_WEIGHTS:
            raise GGUFFormatError(
                f"routed tensor {tensor.name!r} input dimension {input_size} "
                f"is not divisible by {Q8_0_BLOCK_WEIGHTS}"
            )
        blocks_per_row = input_size // Q8_0_BLOCK_WEIGHTS
        row_nbytes = blocks_per_row * Q8_0_BLOCK_BYTES
        expert_nbytes = output_size * row_nbytes
        tensor_nbytes = tensor.encoded_nbytes
        if tensor_nbytes is not None and tensor_nbytes != expert_nbytes * experts:
            raise GGUFFormatError(
                f"routed tensor {tensor.name!r} encoded-size mismatch"
            )
        if (
            tensor.absolute_offset + expert_nbytes * tensor_experts
            > gguf.file_size
        ):
            raise GGUFFormatError(
                f"routed tensor {tensor.name!r} expert slices exceed EOF"
            )
        result.append(
            RoutedExpertTensor(
                layer=layer,
                projection=projection,
                tensor=tensor,
                input_size=input_size,
                output_size=output_size,
                expert_count=tensor_experts,
                blocks_per_row=blocks_per_row,
                row_nbytes=row_nbytes,
                expert_nbytes=expert_nbytes,
            )
        )
    return tuple(result)


ROUTED_INVENTORY_FIELDS: tuple[str, ...] = (
    "layer",
    "projection",
    "tensor_name",
    "ggml_dimensions",
    "logical_expert_shape",
    "ggml_type",
    "ggml_type_id",
    "block_weights",
    "block_bytes",
    "bits_per_weight",
    "element_count",
    "expert_count",
    "tensor_encoded_bytes",
    "expert_encoded_bytes",
    "row_encoded_bytes",
    "relative_offset",
    "absolute_offset",
    "end_offset_exclusive",
)

T01_INVENTORY_FIELDS: tuple[str, ...] = (
    "layer",
    "expert",
    "projection",
    "tensor_name",
    "output_dim",
    "input_dim",
    "quant_type",
    "block_size",
    "scale_dtype",
    "encoded_bytes",
    "bits_per_weight",
    "file_offset",
    "layout",
    "transposed",
    "load_status",
)


def routed_inventory_rows(
    gguf: GGUFFile,
    routed: Sequence[RoutedExpertTensor] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield stable dictionaries suitable for ``csv.DictWriter``."""

    selected = (
        discover_routed_expert_tensors(gguf) if routed is None else tuple(routed)
    )
    for item in selected:
        tensor = item.tensor
        yield {
            "layer": item.layer,
            "projection": item.projection,
            "tensor_name": tensor.name,
            "ggml_dimensions": "x".join(map(str, tensor.dimensions)),
            "logical_expert_shape": f"{item.output_size}x{item.input_size}",
            "ggml_type": tensor.type_name,
            "ggml_type_id": tensor.ggml_type,
            "block_weights": Q8_0_BLOCK_WEIGHTS,
            "block_bytes": Q8_0_BLOCK_BYTES,
            "bits_per_weight": tensor.bits_per_weight,
            "element_count": tensor.n_elements,
            "expert_count": item.expert_count,
            "tensor_encoded_bytes": tensor.encoded_nbytes,
            "expert_encoded_bytes": item.expert_nbytes,
            "row_encoded_bytes": item.row_nbytes,
            "relative_offset": tensor.relative_offset,
            "absolute_offset": tensor.absolute_offset,
            "end_offset_exclusive": tensor.end_offset,
        }


def t01_tensor_inventory_rows(
    gguf: GGUFFile,
    routed: Sequence[RoutedExpertTensor] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield one source-backed row per routed expert in the T01 schema.

    ``file_offset`` is the absolute byte offset of that expert's first Q8_0
    block. ``transposed`` is false for the declared logical view: each row is
    one output coordinate and GGML ``ne0`` is its contiguous input dimension.
    """

    selected = (
        discover_routed_expert_tensors(gguf) if routed is None else tuple(routed)
    )
    for item in selected:
        for expert_id in range(item.expert_count):
            yield {
                "layer": item.layer,
                "expert": expert_id,
                "projection": item.projection,
                "tensor_name": item.tensor.name,
                "output_dim": item.output_size,
                "input_dim": item.input_size,
                "quant_type": item.tensor.type_name,
                "block_size": Q8_0_BLOCK_WEIGHTS,
                "scale_dtype": "float16",
                "encoded_bytes": item.expert_nbytes,
                "bits_per_weight": item.tensor.bits_per_weight,
                "file_offset": item.expert_absolute_offset(expert_id),
                "layout": "expert,output,input; GGML ne0/input contiguous",
                "transposed": False,
                "load_status": "source_mapped",
            }
