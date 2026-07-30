"""Low-memory, read-only verification of the authoritative Qwen GGUF.

This module deliberately implements only an index/metadata reader.  Tensor
payloads are never dequantised or copied.  The index is parsed through a
read-only file-backed mmap, while the model digest is computed with a bounded
streaming buffer.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import mmap
import os
import platform
import re
import struct
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import IntEnum
from math import prod
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


EXPECTED_MODEL_SHA256 = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)
MIB = 1024 * 1024
Q8_0_BLOCK_ELEMENTS = 32
Q8_0_BLOCK_BYTES = 34
ROUTED_TENSOR_PATTERN = re.compile(
    r"^blk\.(?P<layer>[0-9]+)\.ffn_"
    r"(?P<projection>gate|up|down)_exps\.weight$"
)
PROJECTION_ORDER = {"gate": 0, "up": 1, "down": 2}


class GGUFError(ValueError):
    """A malformed or unexpected GGUF structure."""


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


SCALAR_FORMATS: Mapping[GGUFValueType, str] = {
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

# GGML type IDs and layouts used for strict encoded-range validation.  The
# authoritative file currently contains only F32 and Q8_0, but common layouts
# are included so unexpected inventory can be diagnosed precisely.
GGML_TYPE_NAMES: Mapping[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    30: "BF16",
}
GGML_BLOCK_LAYOUTS: Mapping[int, tuple[int, int]] = {
    0: (1, 4),
    1: (1, 2),
    2: (32, 18),
    3: (32, 20),
    6: (32, 22),
    7: (32, 24),
    8: (Q8_0_BLOCK_ELEMENTS, Q8_0_BLOCK_BYTES),
    9: (32, 36),
    10: (256, 84),
    11: (256, 110),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
    15: (256, 292),
    24: (1, 1),
    25: (1, 2),
    26: (1, 4),
    27: (1, 8),
    28: (1, 8),
    30: (1, 2),
}


@dataclass(frozen=True)
class MetadataArraySummary:
    element_type: str
    length: int
    values: tuple[Any, ...] | None


@dataclass(frozen=True)
class TensorDescriptor:
    index: int
    name: str
    dimensions: tuple[int, ...]
    ggml_type_id: int
    relative_offset: int
    absolute_offset: int
    encoded_bytes: int
    end_offset_exclusive: int

    @property
    def ggml_type(self) -> str:
        return GGML_TYPE_NAMES.get(self.ggml_type_id, f"TYPE_{self.ggml_type_id}")

    @property
    def element_count(self) -> int:
        return prod(self.dimensions)


@dataclass(frozen=True)
class GGUFIndex:
    path: Path
    file_size: int
    version: int
    tensor_count: int
    metadata_count: int
    alignment: int
    data_offset: int
    metadata: Mapping[str, Any]
    metadata_types: Mapping[str, str]
    tensors: tuple[TensorDescriptor, ...]
    access_mode: str
    mmap_length: int


@dataclass(frozen=True)
class GeometryExpectations:
    layers: int = 40
    experts: int = 256
    selected_experts: int = 8
    residual_width: int = 2048
    expert_intermediate_width: int = 512


@dataclass(frozen=True)
class RoutedTensor:
    layer: int
    projection: str
    tensor_name: str
    ggml_dimensions: tuple[int, ...]
    logical_expert_shape: tuple[int, int]
    input_dim: int
    output_dim: int
    expert_count: int
    ggml_type: str
    ggml_type_id: int
    relative_offset: int
    absolute_offset: int
    end_offset_exclusive: int
    tensor_encoded_bytes: int
    row_encoded_bytes: int
    expert_encoded_bytes: int
    expert_offset_stride: int
    first_expert_absolute_offset: int
    last_expert_absolute_offset: int


class _MMapReader:
    """Bounds-checked forward reader over a read-only mmap."""

    def __init__(self, mapped: mmap.mmap):
        self._mapped = mapped
        self.size = len(mapped)
        self.position = 0

    def _need(self, size: int) -> None:
        if size < 0 or self.position + size > self.size:
            raise GGUFError(
                f"unexpected EOF at byte {self.position}: need {size}, "
                f"file size {self.size}"
            )

    def unpack(self, fmt: str) -> Any:
        size = struct.calcsize(fmt)
        self._need(size)
        value = struct.unpack_from(fmt, self._mapped, self.position)[0]
        self.position += size
        return value

    def bytes(self, size: int) -> bytes:
        self._need(size)
        start = self.position
        self.position += size
        return self._mapped[start : start + size]

    def skip(self, size: int) -> None:
        self._need(size)
        self.position += size

    def uint32(self) -> int:
        return int(self.unpack("<I"))

    def uint64(self) -> int:
        return int(self.unpack("<Q"))

    def string(self, *, materialize: bool = True) -> str | None:
        length = self.uint64()
        if length > 64 * MIB:
            raise GGUFError(f"unreasonable GGUF string length {length}")
        if not materialize:
            self.skip(length)
            return None
        raw = self.bytes(length)
        try:
            return raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise GGUFError(
                f"invalid UTF-8 string ending near byte {self.position}"
            ) from exc


def _value_type(type_id: int, context: str) -> GGUFValueType:
    try:
        return GGUFValueType(type_id)
    except ValueError as exc:
        raise GGUFError(f"unknown GGUF value type {type_id} in {context}") from exc


def _read_scalar(
    reader: _MMapReader,
    value_type: GGUFValueType,
    *,
    materialize_string: bool = True,
) -> Any:
    if value_type == GGUFValueType.STRING:
        return reader.string(materialize=materialize_string)
    fmt = SCALAR_FORMATS.get(value_type)
    if fmt is None:
        raise GGUFError(f"{value_type.name} is not a scalar type")
    value = reader.unpack(fmt)
    return bool(value) if value_type == GGUFValueType.BOOL else value


def _read_metadata_value(
    reader: _MMapReader,
    value_type: GGUFValueType,
    *,
    materialize_array_limit: int,
) -> Any:
    if value_type != GGUFValueType.ARRAY:
        return _read_scalar(reader, value_type)

    element_type = _value_type(reader.uint32(), "array element")
    if element_type == GGUFValueType.ARRAY:
        raise GGUFError("nested metadata arrays are invalid")
    length = reader.uint64()
    if length > 100_000_000:
        raise GGUFError(f"unreasonable GGUF array length {length}")

    if length <= materialize_array_limit:
        values = tuple(_read_scalar(reader, element_type) for _ in range(length))
    elif element_type == GGUFValueType.STRING:
        for _ in range(length):
            reader.string(materialize=False)
        values = None
    else:
        fmt = SCALAR_FORMATS.get(element_type)
        if fmt is None:
            raise GGUFError(f"unsupported array element type {element_type.name}")
        reader.skip(struct.calcsize(fmt) * length)
        values = None
    return MetadataArraySummary(element_type.name, length, values)


def _encoded_bytes(type_id: int, dimensions: Sequence[int], name: str) -> int:
    layout = GGML_BLOCK_LAYOUTS.get(type_id)
    if layout is None:
        raise GGUFError(
            f"cannot validate payload size for tensor {name!r}: "
            f"unknown GGML type {type_id}"
        )
    block_elements, block_bytes = layout
    elements = prod(dimensions)
    if elements % block_elements:
        raise GGUFError(
            f"tensor {name!r} has {elements} elements, not divisible by "
            f"the {block_elements}-element block for "
            f"{GGML_TYPE_NAMES.get(type_id, type_id)}"
        )
    return elements // block_elements * block_bytes


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def parse_gguf_index(
    path: str | os.PathLike[str],
    *,
    materialize_array_limit: int = 64,
) -> GGUFIndex:
    """Parse and strictly validate the GGUF index via read-only mmap."""

    source = Path(path).resolve(strict=True)
    file_size = source.stat().st_size
    if materialize_array_limit < 0:
        raise ValueError("materialize_array_limit must be non-negative")

    # ACCESS_READ is essential: no copy-on-write and no writable model view.
    with source.open("rb", buffering=0) as handle:
        with mmap.mmap(handle.fileno(), length=0, access=mmap.ACCESS_READ) as mapped:
            reader = _MMapReader(mapped)
            if reader.bytes(4) != b"GGUF":
                raise GGUFError(f"{source} does not start with GGUF magic")
            version = reader.uint32()
            if version not in (2, 3):
                raise GGUFError(f"unsupported GGUF version {version}")
            tensor_count = reader.uint64()
            metadata_count = reader.uint64()
            if tensor_count > 10_000_000 or metadata_count > 10_000_000:
                raise GGUFError(
                    f"unreasonable index counts tensors={tensor_count}, "
                    f"metadata={metadata_count}"
                )

            metadata: dict[str, Any] = {}
            metadata_types: dict[str, str] = {}
            for _ in range(metadata_count):
                key = reader.string()
                assert key is not None
                if key in metadata:
                    raise GGUFError(f"duplicate metadata key {key!r}")
                value_type = _value_type(reader.uint32(), f"metadata {key!r}")
                metadata[key] = _read_metadata_value(
                    reader,
                    value_type,
                    materialize_array_limit=materialize_array_limit,
                )
                metadata_types[key] = value_type.name

            raw_tensors: list[tuple[int, str, tuple[int, ...], int, int]] = []
            seen_names: set[str] = set()
            for index in range(tensor_count):
                name = reader.string()
                assert name is not None
                if name in seen_names:
                    raise GGUFError(f"duplicate tensor name {name!r}")
                seen_names.add(name)
                dimension_count = reader.uint32()
                if not 1 <= dimension_count <= 4:
                    raise GGUFError(
                        f"tensor {name!r} has dimension count {dimension_count}"
                    )
                dimensions = tuple(
                    reader.uint64() for _ in range(dimension_count)
                )
                if any(value <= 0 for value in dimensions):
                    raise GGUFError(
                        f"tensor {name!r} has invalid dimensions {dimensions}"
                    )
                type_id = reader.uint32()
                relative_offset = reader.uint64()
                raw_tensors.append(
                    (index, name, dimensions, type_id, relative_offset)
                )

            alignment = metadata.get("general.alignment", 32)
            if (
                isinstance(alignment, bool)
                or not isinstance(alignment, int)
                or alignment <= 0
                or alignment & (alignment - 1)
                or alignment > MIB
            ):
                raise GGUFError(f"invalid general.alignment {alignment!r}")
            data_offset = _align_up(reader.position, alignment)
            if data_offset > file_size:
                raise GGUFError("aligned tensor-data offset exceeds file size")
            mmap_length = len(mapped)

    tensors: list[TensorDescriptor] = []
    ranges: list[tuple[int, int, str]] = []
    for index, name, dimensions, type_id, relative_offset in raw_tensors:
        if relative_offset % alignment:
            raise GGUFError(
                f"tensor {name!r} relative offset {relative_offset} is not "
                f"{alignment}-byte aligned"
            )
        encoded_bytes = _encoded_bytes(type_id, dimensions, name)
        absolute_offset = data_offset + relative_offset
        end_offset = absolute_offset + encoded_bytes
        if absolute_offset < data_offset or end_offset > file_size:
            raise GGUFError(
                f"tensor {name!r} byte range [{absolute_offset}, {end_offset}) "
                f"is outside data section/file size {file_size}"
            )
        tensors.append(
            TensorDescriptor(
                index=index,
                name=name,
                dimensions=dimensions,
                ggml_type_id=type_id,
                relative_offset=relative_offset,
                absolute_offset=absolute_offset,
                encoded_bytes=encoded_bytes,
                end_offset_exclusive=end_offset,
            )
        )
        ranges.append((absolute_offset, end_offset, name))

    ranges.sort()
    for previous, current in zip(ranges, ranges[1:]):
        if current[0] < previous[1]:
            raise GGUFError(
                f"tensor overlap: {previous[2]!r} ends at {previous[1]}, "
                f"{current[2]!r} starts at {current[0]}"
            )

    return GGUFIndex(
        path=source,
        file_size=file_size,
        version=version,
        tensor_count=tensor_count,
        metadata_count=metadata_count,
        alignment=alignment,
        data_offset=data_offset,
        metadata=metadata,
        metadata_types=metadata_types,
        tensors=tuple(tensors),
        access_mode="read_only_file_backed_mmap",
        mmap_length=mmap_length,
    )


def verify_model_geometry(
    index: GGUFIndex,
    expectations: GeometryExpectations = GeometryExpectations(),
) -> tuple[dict[str, Any], tuple[RoutedTensor, ...]]:
    """Verify authoritative metadata and every routed projection descriptor."""

    architecture = index.metadata.get("general.architecture")
    if not isinstance(architecture, str) or not architecture:
        raise GGUFError("general.architecture is absent or invalid")

    metadata_keys = {
        "layers": f"{architecture}.block_count",
        "experts": f"{architecture}.expert_count",
        "selected_experts": f"{architecture}.expert_used_count",
        "residual_width": f"{architecture}.embedding_length",
        "expert_intermediate_width": (
            f"{architecture}.expert_feed_forward_length"
        ),
    }
    expected_values = asdict(expectations)
    observed: dict[str, int] = {}
    for field, key in metadata_keys.items():
        value = index.metadata.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise GGUFError(f"required integer metadata {key!r} is {value!r}")
        observed[field] = value
        if value != expected_values[field]:
            raise GGUFError(
                f"{key}={value}, expected {expected_values[field]}"
            )

    matches: dict[tuple[int, str], TensorDescriptor] = {}
    for tensor in index.tensors:
        match = ROUTED_TENSOR_PATTERN.fullmatch(tensor.name)
        if match is None:
            continue
        key = (int(match.group("layer")), match.group("projection"))
        if key in matches:
            raise GGUFError(f"duplicate routed projection {key}")
        matches[key] = tensor

    expected_keys = {
        (layer, projection)
        for layer in range(expectations.layers)
        for projection in PROJECTION_ORDER
    }
    missing = sorted(
        expected_keys - matches.keys(),
        key=lambda item: (item[0], PROJECTION_ORDER[item[1]]),
    )
    unexpected = sorted(
        matches.keys() - expected_keys,
        key=lambda item: (item[0], PROJECTION_ORDER[item[1]]),
    )
    if missing or unexpected:
        raise GGUFError(
            "routed projection inventory is incomplete: "
            f"missing={missing[:12]}, unexpected={unexpected[:12]}"
        )

    routed: list[RoutedTensor] = []
    for layer, projection in sorted(
        matches, key=lambda item: (item[0], PROJECTION_ORDER[item[1]])
    ):
        tensor = matches[(layer, projection)]
        if tensor.ggml_type_id != 8:
            raise GGUFError(
                f"{tensor.name} is {tensor.ggml_type}, expected Q8_0"
            )
        if projection in ("gate", "up"):
            expected_dimensions = (
                expectations.residual_width,
                expectations.expert_intermediate_width,
                expectations.experts,
            )
        else:
            expected_dimensions = (
                expectations.expert_intermediate_width,
                expectations.residual_width,
                expectations.experts,
            )
        if tensor.dimensions != expected_dimensions:
            raise GGUFError(
                f"{tensor.name} dimensions {tensor.dimensions}, expected "
                f"{expected_dimensions}"
            )

        input_dim, output_dim, expert_count = tensor.dimensions
        if input_dim % Q8_0_BLOCK_ELEMENTS:
            raise GGUFError(
                f"{tensor.name} contiguous input dimension is not Q8_0 aligned"
            )
        row_bytes = input_dim // Q8_0_BLOCK_ELEMENTS * Q8_0_BLOCK_BYTES
        expert_bytes = output_dim * row_bytes
        if expert_bytes * expert_count != tensor.encoded_bytes:
            raise GGUFError(f"{tensor.name} packed expert size mismatch")
        routed.append(
            RoutedTensor(
                layer=layer,
                projection=projection,
                tensor_name=tensor.name,
                ggml_dimensions=tensor.dimensions,
                logical_expert_shape=(output_dim, input_dim),
                input_dim=input_dim,
                output_dim=output_dim,
                expert_count=expert_count,
                ggml_type=tensor.ggml_type,
                ggml_type_id=tensor.ggml_type_id,
                relative_offset=tensor.relative_offset,
                absolute_offset=tensor.absolute_offset,
                end_offset_exclusive=tensor.end_offset_exclusive,
                tensor_encoded_bytes=tensor.encoded_bytes,
                row_encoded_bytes=row_bytes,
                expert_encoded_bytes=expert_bytes,
                expert_offset_stride=expert_bytes,
                first_expert_absolute_offset=tensor.absolute_offset,
                last_expert_absolute_offset=(
                    tensor.absolute_offset
                    + (expert_count - 1) * expert_bytes
                ),
            )
        )

    physical_orders: dict[int, list[str]] = {}
    for item in sorted(routed, key=lambda row: row.absolute_offset):
        physical_orders.setdefault(item.layer, []).append(item.projection)
    unique_physical_orders = sorted(
        {" -> ".join(value) for value in physical_orders.values()}
    )

    type_counts = Counter(tensor.ggml_type for tensor in index.tensors)
    geometry = {
        "architecture_prefix": architecture,
        "metadata_keys": metadata_keys,
        "observed": observed,
        "expected": expected_values,
        "routed_tensor_count": len(routed),
        "routed_tensor_type_counts": dict(
            sorted(Counter(row.ggml_type for row in routed).items())
        ),
        "all_tensor_type_counts": dict(sorted(type_counts.items())),
        "physical_projection_orders_seen": unique_physical_orders,
        "logical_projection_shapes": {
            "gate": [
                expectations.expert_intermediate_width,
                expectations.residual_width,
            ],
            "up": [
                expectations.expert_intermediate_width,
                expectations.residual_width,
            ],
            "down": [
                expectations.residual_width,
                expectations.expert_intermediate_width,
            ],
        },
        "naming_and_layout_nuances": [
            (
                "The GGUF architecture prefix is "
                f"{architecture!r}; geometry keys use that prefix."
            ),
            (
                "Each layer/projection is one packed rank-3 tensor named "
                "blk.N.ffn_{gate,up,down}_exps.weight, not one tensor per "
                "expert."
            ),
            (
                "GGML dimension ne0 is the contiguous projection input. "
                "Thus GGUF (input, output, experts) maps to logical per-expert "
                "[output, input]."
            ),
            (
                "Tensor descriptor offsets are relative to the aligned data "
                "section; absolute_offset = data_offset + relative_offset."
            ),
            (
                "Descriptor-table order is not used to infer projection "
                "semantics; tensor names and dimensions are validated."
            ),
        ],
    }
    return geometry, tuple(routed)


def stream_sha256(
    path: str | os.PathLike[str], *, chunk_bytes: int = 32 * MIB
) -> tuple[str, int]:
    """Compute SHA-256 with one bounded reusable buffer."""

    if chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be positive")
    source = Path(path).resolve(strict=True)
    digest = hashlib.sha256()
    total = 0
    buffer = bytearray(chunk_bytes)
    view = memoryview(buffer)
    with source.open("rb", buffering=0) as handle:
        while True:
            count = handle.readinto(buffer)
            if not count:
                break
            digest.update(view[:count])
            total += count
    return digest.hexdigest(), total


def _windows_process_counters() -> dict[str, int] | None:
    """Best-effort Windows process memory, fault and I/O counters."""

    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        size_t = ctypes.c_size_t

        class ProcessMemoryCountersEx(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", size_t),
                ("WorkingSetSize", size_t),
                ("QuotaPeakPagedPoolUsage", size_t),
                ("QuotaPagedPoolUsage", size_t),
                ("QuotaPeakNonPagedPoolUsage", size_t),
                ("QuotaNonPagedPoolUsage", size_t),
                ("PagefileUsage", size_t),
                ("PeakPagefileUsage", size_t),
                ("PrivateUsage", size_t),
            ]

        class IOCounters(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.GetProcessIoCounters.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(IOCounters),
        ]
        kernel32.GetProcessIoCounters.restype = wintypes.BOOL
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCountersEx),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

        process = kernel32.GetCurrentProcess()
        memory = ProcessMemoryCountersEx()
        memory.cb = ctypes.sizeof(memory)
        if not psapi.GetProcessMemoryInfo(
            process, ctypes.byref(memory), memory.cb
        ):
            return None
        io = IOCounters()
        if not kernel32.GetProcessIoCounters(process, ctypes.byref(io)):
            return None
        return {
            "page_fault_count": int(memory.PageFaultCount),
            "peak_working_set_bytes": int(memory.PeakWorkingSetSize),
            "working_set_bytes": int(memory.WorkingSetSize),
            "private_usage_bytes": int(memory.PrivateUsage),
            "read_operation_count": int(io.ReadOperationCount),
            "write_operation_count": int(io.WriteOperationCount),
            "read_transfer_bytes": int(io.ReadTransferCount),
            "write_transfer_bytes": int(io.WriteTransferCount),
        }
    except (AttributeError, OSError, TypeError):
        return None


def _counter_delta(
    before: Mapping[str, int] | None, after: Mapping[str, int] | None
) -> dict[str, int] | None:
    if before is None or after is None:
        return None
    monotonic_fields = {
        "page_fault_count",
        "read_operation_count",
        "write_operation_count",
        "read_transfer_bytes",
        "write_transfer_bytes",
    }
    result: dict[str, int] = {}
    for key, value in after.items():
        result[key] = (
            value - before.get(key, 0) if key in monotonic_fields else value
        )
    return result


def _json_value(value: Any) -> Any:
    if isinstance(value, MetadataArraySummary):
        return {
            "element_type": value.element_type,
            "length": value.length,
            "materialized": value.values is not None,
            "values": (
                None if value.values is None else [_json_value(x) for x in value.values]
            ),
        }
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    return value


def build_verification_report(
    model_path: str | os.PathLike[str],
    *,
    expected_sha256: str = EXPECTED_MODEL_SHA256,
    hash_chunk_bytes: int = 32 * MIB,
    skip_hash: bool = False,
    expectations: GeometryExpectations = GeometryExpectations(),
) -> tuple[dict[str, Any], GGUFIndex, tuple[RoutedTensor, ...]]:
    """Run digest, mmap index, layout, and geometry verification."""

    source = Path(model_path).resolve(strict=True)
    started_utc = datetime.now(timezone.utc)
    started = time.perf_counter()
    counters_before = _windows_process_counters()

    hash_started = time.perf_counter()
    if skip_hash:
        observed_sha256 = None
        bytes_hashed = 0
    else:
        observed_sha256, bytes_hashed = stream_sha256(
            source, chunk_bytes=hash_chunk_bytes
        )
    hash_seconds = time.perf_counter() - hash_started

    index_started = time.perf_counter()
    index = parse_gguf_index(source)
    geometry, routed = verify_model_geometry(index, expectations)
    index_seconds = time.perf_counter() - index_started

    counters_after = _windows_process_counters()
    total_seconds = time.perf_counter() - started
    hash_verified = (
        None
        if skip_hash
        else observed_sha256.lower() == expected_sha256.lower()
    )
    if hash_verified is False:
        raise GGUFError(
            f"model SHA-256 {observed_sha256} != expected {expected_sha256}"
        )
    if not skip_hash and bytes_hashed != index.file_size:
        raise GGUFError(
            f"hashed {bytes_hashed} bytes, file size is {index.file_size}"
        )

    sorted_ranges = sorted(
        index.tensors, key=lambda tensor: tensor.absolute_offset
    )
    final_end = max(
        (tensor.end_offset_exclusive for tensor in index.tensors),
        default=index.data_offset,
    )
    report = {
        "schema": "rankbounds_token_certification.model_verification.v1",
        "status": "verified" if not skip_hash else "geometry_verified_hash_skipped",
        "started_utc": started_utc.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "model": {
            "absolute_path": str(index.path),
            "file_size_bytes": index.file_size,
            "last_write_time_utc": datetime.fromtimestamp(
                index.path.stat().st_mtime, timezone.utc
            ).isoformat(),
            "expected_sha256": expected_sha256.lower(),
            "observed_sha256": observed_sha256,
            "sha256_verified": hash_verified,
            "bytes_hashed": bytes_hashed,
            "opened_modes": [
                "rb_unbuffered_for_streaming_sha256"
                if not skip_hash
                else "hash_skipped",
                index.access_mode,
            ],
            "model_modified": False,
            "dequantisation_performed": False,
            "payload_copy_performed": False,
        },
        "gguf": {
            "version": index.version,
            "tensor_count": index.tensor_count,
            "metadata_count": index.metadata_count,
            "alignment_bytes": index.alignment,
            "data_offset": index.data_offset,
            "mmap_length": index.mmap_length,
            "access_mode": index.access_mode,
            "last_tensor_end_offset_exclusive": final_end,
            "trailing_bytes_after_last_known_tensor": index.file_size - final_end,
            "first_physical_tensor": (
                sorted_ranges[0].name if sorted_ranges else None
            ),
            "last_physical_tensor": (
                sorted_ranges[-1].name if sorted_ranges else None
            ),
            "geometry": geometry,
            "required_metadata": {
                key: _json_value(index.metadata.get(key))
                for key in (
                    "general.architecture",
                    "general.alignment",
                    f"{geometry['architecture_prefix']}.block_count",
                    f"{geometry['architecture_prefix']}.embedding_length",
                    f"{geometry['architecture_prefix']}.expert_count",
                    f"{geometry['architecture_prefix']}.expert_used_count",
                    (
                        f"{geometry['architecture_prefix']}."
                        "expert_feed_forward_length"
                    ),
                )
            },
        },
        "routed_projection_summary": {
            projection: {
                "tensor_count": sum(
                    item.projection == projection for item in routed
                ),
                "ggml_dimensions": list(
                    next(
                        item.ggml_dimensions
                        for item in routed
                        if item.projection == projection
                    )
                ),
                "logical_expert_shape": list(
                    next(
                        item.logical_expert_shape
                        for item in routed
                        if item.projection == projection
                    )
                ),
                "ggml_type": next(
                    item.ggml_type
                    for item in routed
                    if item.projection == projection
                ),
                "tensor_encoded_bytes": next(
                    item.tensor_encoded_bytes
                    for item in routed
                    if item.projection == projection
                ),
                "expert_encoded_bytes": next(
                    item.expert_encoded_bytes
                    for item in routed
                    if item.projection == projection
                ),
            }
            for projection in ("gate", "up", "down")
        },
        "timing": {
            "label": "low_memory_nvme_experiment_timing",
            "hash_seconds": hash_seconds,
            "index_and_geometry_seconds": index_seconds,
            "total_seconds": total_seconds,
            "hash_throughput_mib_per_second": (
                None
                if skip_hash or hash_seconds == 0
                else bytes_hashed / MIB / hash_seconds
            ),
            "hash_chunk_bytes": hash_chunk_bytes,
            "process_counter_delta_or_final_gauge": _counter_delta(
                counters_before, counters_after
            ),
            "observed_physical_nvme_bytes": None,
            "io_caveat": (
                "Windows per-process ReadTransferCount is logical process I/O "
                "and is not a physical NVMe device-byte counter."
            ),
        },
        "runtime": {
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "python_argv_command": subprocess.list2cmdline(
                [sys.executable, *sys.argv]
            ),
        },
    }
    return report, index, routed


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_json_value(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(path)


def _write_full_inventory(path: Path, index: GGUFIndex) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "index",
        "tensor_name",
        "ggml_dimensions",
        "ggml_type",
        "ggml_type_id",
        "element_count",
        "relative_offset",
        "absolute_offset",
        "encoded_bytes",
        "end_offset_exclusive",
    ]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for tensor in index.tensors:
            writer.writerow(
                {
                    "index": tensor.index,
                    "tensor_name": tensor.name,
                    "ggml_dimensions": "x".join(map(str, tensor.dimensions)),
                    "ggml_type": tensor.ggml_type,
                    "ggml_type_id": tensor.ggml_type_id,
                    "element_count": tensor.element_count,
                    "relative_offset": tensor.relative_offset,
                    "absolute_offset": tensor.absolute_offset,
                    "encoded_bytes": tensor.encoded_bytes,
                    "end_offset_exclusive": tensor.end_offset_exclusive,
                }
            )
    temporary.replace(path)


def _write_routed_inventory(path: Path, routed: Iterable[RoutedTensor]) -> None:
    rows = list(routed)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "layer",
        "projection",
        "tensor_name",
        "ggml_dimensions",
        "logical_expert_shape",
        "input_dim",
        "output_dim",
        "expert_count",
        "ggml_type",
        "ggml_type_id",
        "relative_offset",
        "absolute_offset",
        "end_offset_exclusive",
        "tensor_encoded_bytes",
        "row_encoded_bytes",
        "expert_encoded_bytes",
        "expert_offset_stride",
        "first_expert_absolute_offset",
        "last_expert_absolute_offset",
    ]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            value = asdict(row)
            value["ggml_dimensions"] = "x".join(map(str, row.ggml_dimensions))
            value["logical_expert_shape"] = "x".join(
                map(str, row.logical_expert_shape)
            )
            writer.writerow(value)
    temporary.replace(path)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument(
        "--expected-sha256",
        default=EXPECTED_MODEL_SHA256,
    )
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--tensor-inventory-csv", required=True, type=Path)
    parser.add_argument("--routed-inventory-csv", required=True, type=Path)
    parser.add_argument("--hash-chunk-mib", type=int, default=32)
    parser.add_argument(
        "--skip-hash",
        action="store_true",
        help="Development-only: validate index and geometry without digest.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        report, index, routed = build_verification_report(
            args.model,
            expected_sha256=args.expected_sha256,
            hash_chunk_bytes=args.hash_chunk_mib * MIB,
            skip_hash=args.skip_hash,
        )
        _write_full_inventory(args.tensor_inventory_csv, index)
        _write_routed_inventory(args.routed_inventory_csv, routed)
        _write_json(args.output_json, report)
    except (GGUFError, OSError, ValueError) as exc:
        print(f"MODEL VERIFICATION FAILED: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(
        {
            "status": report["status"],
            "model_sha256": report["model"]["observed_sha256"],
            "sha256_verified": report["model"]["sha256_verified"],
            "file_size_bytes": report["model"]["file_size_bytes"],
            "gguf_version": report["gguf"]["version"],
            "tensor_count": report["gguf"]["tensor_count"],
            "data_offset": report["gguf"]["data_offset"],
            "geometry": report["gguf"]["geometry"]["observed"],
            "routed_tensor_count": (
                report["gguf"]["geometry"]["routed_tensor_count"]
            ),
            "tensor_types": (
                report["gguf"]["geometry"]["all_tensor_type_counts"]
            ),
            "timing": report["timing"],
            "output_json": str(args.output_json.resolve()),
        },
        indent=2,
        sort_keys=True,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
