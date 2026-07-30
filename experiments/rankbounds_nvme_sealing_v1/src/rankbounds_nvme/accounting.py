"""Byte-accurate repair accounting and explicit oracle decisions.

This module deliberately keeps three different resources separate:

* encoded/transfer bytes;
* host multiply-accumulate operations; and
* measured time.

No conversion between those resources is implicit.  In particular, a CPU
repair with few output bytes is not assigned a fictitious byte cost for its
arithmetic.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import prod
from numbers import Integral
from typing import Iterable, Mapping


DEFAULT_PAGE_SIZE = 4096
Q8_BLOCK_WEIGHTS = 32
Q8_SCALE_BYTES = 2
RESIDUAL_SYMBOL_BITS = 6


def _nonnegative_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _positive_integer(name: str, value: int) -> int:
    _nonnegative_integer(name, value)
    if value == 0:
        raise ValueError(f"{name} must be positive")
    return value


def packed_bytes(elements: int, bits_per_element: int) -> int:
    """Return the actual whole-byte payload for a bit-packed array."""

    count = _nonnegative_integer("elements", elements)
    bits = _positive_integer("bits_per_element", bits_per_element)
    return (count * bits + 7) // 8


def align_up(value: int, alignment: int) -> int:
    """Round a nonnegative byte offset up to ``alignment``."""

    offset = _nonnegative_integer("value", value)
    boundary = _positive_integer("alignment", alignment)
    return ((offset + boundary - 1) // boundary) * boundary


@dataclass(frozen=True)
class ResidualRowAccounting:
    """Storage and transfer sizes for a set of exact six-bit residual rows.

    ``page_rounded_bytes`` is the union of pages touched by the requested row
    records, not the enclosing span.  ``contiguous_span_bytes`` is the
    enclosing span and therefore exposes the cost of a single contiguous read
    across sparse row IDs.  Scale bytes are a semantic dependency even when
    they are already resident with the two-bit base.
    """

    input_width: int
    row_indices: tuple[int, ...]
    row_count: int
    symbol_bits: int
    logical_symbol_bits: int
    logical_packed_bytes: int
    actual_packed_payload_bytes: int
    blocks_per_row: int
    scale_dependency_bytes: int
    incremental_scale_bytes: int
    record_payload_bytes: int
    row_stride_bytes: int
    alignment_padding_bytes: int
    requested_aligned_bytes: int
    contiguous_span_bytes: int
    page_rounded_bytes: int
    page_size: int
    artifact_offset: int
    scales_resident: bool
    scales_in_residual_stream: bool

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _page_union_bytes(
    intervals: Iterable[tuple[int, int]], page_size: int
) -> int:
    """Return bytes in the union of pages intersecting half-open intervals."""

    page = _positive_integer("page_size", page_size)
    page_intervals: list[tuple[int, int]] = []
    for start, stop in intervals:
        _nonnegative_integer("interval start", start)
        _nonnegative_integer("interval stop", stop)
        if stop < start:
            raise ValueError("interval stop precedes start")
        if stop == start:
            continue
        first = start // page
        last_exclusive = (stop + page - 1) // page
        page_intervals.append((first, last_exclusive))
    if not page_intervals:
        return 0

    total_pages = 0
    current_start, current_stop = sorted(page_intervals)[0]
    for start, stop in sorted(page_intervals)[1:]:
        if start <= current_stop:
            current_stop = max(current_stop, stop)
        else:
            total_pages += current_stop - current_start
            current_start, current_stop = start, stop
    total_pages += current_stop - current_start
    return total_pages * page


def account_exact_residual_rows(
    input_width: int,
    row_indices: Iterable[int],
    *,
    symbol_bits: int = RESIDUAL_SYMBOL_BITS,
    block_weights: int = Q8_BLOCK_WEIGHTS,
    scale_bytes_per_block: int = Q8_SCALE_BYTES,
    scales_resident: bool = True,
    scales_in_residual_stream: bool = False,
    alignment: int = 1,
    row_stride_bytes: int | None = None,
    artifact_offset: int = 0,
    page_size: int = DEFAULT_PAGE_SIZE,
) -> ResidualRowAccounting:
    """Account for selected packed residual rows without using nominal b/w.

    The default format stores only six-bit residual symbols in the residual
    stream because original binary16 Q8_0 scales accompany the resident base.
    Set ``scales_in_residual_stream`` when evaluating a cache layout that
    duplicates the scales in each residual row record.

    Duplicate row IDs are rejected: a fallback mask identifies a set, and
    counting a row twice would overstate both logical and physical traffic.
    """

    width = _positive_integer("input_width", input_width)
    bits = _positive_integer("symbol_bits", symbol_bits)
    block = _positive_integer("block_weights", block_weights)
    scale_bytes = _nonnegative_integer(
        "scale_bytes_per_block", scale_bytes_per_block
    )
    boundary = _positive_integer("alignment", alignment)
    offset = _nonnegative_integer("artifact_offset", artifact_offset)
    page = _positive_integer("page_size", page_size)
    if width % block:
        raise ValueError(
            f"input_width {width} must be divisible by block_weights {block}"
        )

    normalized_rows: list[int] = []
    for row in row_indices:
        if isinstance(row, bool) or not isinstance(row, Integral):
            raise ValueError("row index must be a nonnegative integer")
        normalized_rows.append(
            _nonnegative_integer("row index", int(row))
        )
    rows = tuple(sorted(normalized_rows))
    if len(set(rows)) != len(rows):
        raise ValueError("row_indices must not contain duplicates")

    count = len(rows)
    packed_per_row = packed_bytes(width, bits)
    blocks_per_row = width // block
    scales_per_row = blocks_per_row * scale_bytes
    record_payload = packed_per_row + (
        scales_per_row if scales_in_residual_stream else 0
    )
    minimum_stride = align_up(record_payload, boundary)
    stride = (
        minimum_stride
        if row_stride_bytes is None
        else _positive_integer("row_stride_bytes", row_stride_bytes)
    )
    if stride < record_payload:
        raise ValueError(
            "row_stride_bytes is smaller than the encoded row record"
        )
    if stride % boundary:
        raise ValueError("row_stride_bytes must satisfy alignment")

    intervals = [
        (
            offset + row * stride,
            offset + row * stride + record_payload,
        )
        for row in rows
    ]
    contiguous_span = (
        0
        if not intervals
        else max(stop for _, stop in intervals)
        - min(start for start, _ in intervals)
    )
    logical_packed = count * packed_per_row
    scale_dependency = count * scales_per_row
    incremental_scale = 0 if scales_resident else scale_dependency

    return ResidualRowAccounting(
        input_width=width,
        row_indices=rows,
        row_count=count,
        symbol_bits=bits,
        logical_symbol_bits=count * width * bits,
        logical_packed_bytes=logical_packed,
        actual_packed_payload_bytes=logical_packed,
        blocks_per_row=blocks_per_row,
        scale_dependency_bytes=scale_dependency,
        incremental_scale_bytes=incremental_scale,
        record_payload_bytes=count * record_payload,
        row_stride_bytes=stride,
        alignment_padding_bytes=count * (stride - record_payload),
        requested_aligned_bytes=count * stride,
        contiguous_span_bytes=contiguous_span,
        page_rounded_bytes=_page_union_bytes(intervals, page),
        page_size=page,
        artifact_offset=offset,
        scales_resident=bool(scales_resident),
        scales_in_residual_stream=bool(scales_in_residual_stream),
    )


_DTYPE_BITS = {
    "float64": 64,
    "float32": 32,
    "float16": 16,
    "bfloat16": 16,
    "uint64": 64,
    "uint32": 32,
    "uint16": 16,
    "uint8": 8,
    "int64": 64,
    "int32": 32,
    "int16": 16,
    "int8": 8,
}

_COEFFICIENT_MODES = {
    "exact_float64": (64, False),
    "exact float64": (64, False),
    "float64": (64, False),
    "float32": (32, False),
    "quantized16": (16, True),
    "16-bit_quantized": (16, True),
    "16-bit quantized": (16, True),
    "quantized8": (8, True),
    "8-bit_quantized": (8, True),
    "8-bit quantized": (8, True),
    "quantized4": (4, True),
    "4-bit_quantized": (4, True),
    "4-bit quantized": (4, True),
}


def _dtype_bits(dtype: str) -> int:
    try:
        return _DTYPE_BITS[dtype.lower()]
    except (AttributeError, KeyError) as exc:
        choices = ", ".join(sorted(_DTYPE_BITS))
        raise ValueError(
            f"unsupported dtype {dtype!r}; choose one of: {choices}"
        ) from exc


def _shape_elements(name: str, shape: tuple[int, ...]) -> int:
    if not isinstance(shape, tuple):
        raise TypeError(f"{name} must be a tuple")
    for dimension in shape:
        _nonnegative_integer(f"{name} dimension", dimension)
    return prod(shape)


@dataclass(frozen=True)
class MetadataSpec:
    """Physical encoding choices for rank repair metadata."""

    basis_shape: tuple[int, ...]
    coefficient_shape: tuple[int, ...]
    coefficient_mode: str
    radius_count: int
    basis_dtype: str = "float32"
    basis_scale_count: int = 0
    basis_scale_dtype: str = "float16"
    coefficient_row_scale_count: int | None = None
    coefficient_scale_dtype: str = "float16"
    radius_dtype: str = "float32"
    selector_bytes: int = 0
    row_mask_bits: int = 0
    row_index_count: int = 0
    row_index_dtype: str = "uint16"
    header_bytes: int = 64
    alignment: int = 64


@dataclass(frozen=True)
class MetadataComponent:
    name: str
    element_count: int
    bits_per_element: int
    payload_bytes: int
    offset: int
    padding_before: int
    end_offset: int

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class MetadataAccounting:
    coefficient_mode: str
    alignment: int
    components: tuple[MetadataComponent, ...]
    payload_bytes: int
    inter_component_padding_bytes: int
    final_padding_bytes: int
    total_padding_bytes: int
    total_encoded_bytes: int

    def component(self, name: str) -> MetadataComponent:
        for item in self.components:
            if item.name == name:
                return item
        raise KeyError(name)

    def as_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["components"] = [item.as_dict() for item in self.components]
        return result


def account_rank_metadata(spec: MetadataSpec) -> MetadataAccounting:
    """Count every encoded metadata component, alignment, and padding byte."""

    alignment = _positive_integer("alignment", spec.alignment)
    basis_elements = _shape_elements("basis_shape", spec.basis_shape)
    coefficient_elements = _shape_elements(
        "coefficient_shape", spec.coefficient_shape
    )
    try:
        coefficient_bits, uses_row_scales = _COEFFICIENT_MODES[
            spec.coefficient_mode.lower()
        ]
    except (AttributeError, KeyError) as exc:
        choices = ", ".join(sorted(_COEFFICIENT_MODES))
        raise ValueError(
            f"unsupported coefficient_mode {spec.coefficient_mode!r}; "
            f"choose one of: {choices}"
        ) from exc

    if spec.coefficient_row_scale_count is None:
        scale_count = (
            spec.coefficient_shape[0]
            if uses_row_scales and spec.coefficient_shape
            else 0
        )
    else:
        scale_count = _nonnegative_integer(
            "coefficient_row_scale_count",
            spec.coefficient_row_scale_count,
        )
    if not uses_row_scales and scale_count:
        raise ValueError(
            "unquantized coefficient modes must not declare row scales"
        )

    raw_components = (
        (
            "header",
            _nonnegative_integer("header_bytes", spec.header_bytes),
            8,
        ),
        ("basis", basis_elements, _dtype_bits(spec.basis_dtype)),
        (
            "basis_scales",
            _nonnegative_integer("basis_scale_count", spec.basis_scale_count),
            _dtype_bits(spec.basis_scale_dtype),
        ),
        ("coefficients", coefficient_elements, coefficient_bits),
        (
            "coefficient_row_scales",
            scale_count,
            _dtype_bits(spec.coefficient_scale_dtype),
        ),
        (
            "row_radii",
            _nonnegative_integer("radius_count", spec.radius_count),
            _dtype_bits(spec.radius_dtype),
        ),
        (
            "selector",
            _nonnegative_integer("selector_bytes", spec.selector_bytes),
            8,
        ),
        (
            "row_mask",
            _nonnegative_integer("row_mask_bits", spec.row_mask_bits),
            1,
        ),
        (
            "row_indices",
            _nonnegative_integer("row_index_count", spec.row_index_count),
            _dtype_bits(spec.row_index_dtype),
        ),
    )

    components: list[MetadataComponent] = []
    cursor = 0
    total_payload = 0
    total_inter_padding = 0
    for name, elements, bits in raw_components:
        payload = packed_bytes(elements, bits)
        component_offset = align_up(cursor, alignment) if payload else cursor
        padding = component_offset - cursor
        end = component_offset + payload
        components.append(
            MetadataComponent(
                name=name,
                element_count=elements,
                bits_per_element=bits,
                payload_bytes=payload,
                offset=component_offset,
                padding_before=padding,
                end_offset=end,
            )
        )
        cursor = end
        total_payload += payload
        total_inter_padding += padding
    total_encoded = align_up(cursor, alignment)
    final_padding = total_encoded - cursor
    return MetadataAccounting(
        coefficient_mode=spec.coefficient_mode,
        alignment=alignment,
        components=tuple(components),
        payload_bytes=total_payload,
        inter_component_padding_bytes=total_inter_padding,
        final_padding_bytes=final_padding,
        total_padding_bytes=total_inter_padding + final_padding,
        total_encoded_bytes=total_encoded,
    )


ORACLE_ACTIONS = (
    "stop_completely_sealed",
    "evaluate_next_rank_band",
    "fetch_exact_residual_rows",
    "fetch_complete_residual_projection",
    "fetch_complete_residual_expert",
    "compute_unresolved_outputs_cpu",
    "whole_projection_cpu_repair",
)


@dataclass(frozen=True)
class ActionCost:
    """Independent resource costs for one eligible repair action."""

    bytes_transferred: int
    host_macs: int
    measured_seconds: float | None = None
    synchronization_required: bool = False

    def __post_init__(self) -> None:
        _nonnegative_integer("bytes_transferred", self.bytes_transferred)
        _nonnegative_integer("host_macs", self.host_macs)
        if self.measured_seconds is not None and self.measured_seconds < 0:
            raise ValueError("measured_seconds must be nonnegative")

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OracleDecision:
    objective: str
    oracle_action: str
    chosen_action: str
    oracle_cost: ActionCost
    chosen_cost: ActionCost
    byte_regret: int
    mac_regret: int
    time_regret_seconds: float | None
    action_match: bool

    def as_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["oracle_cost"] = self.oracle_cost.as_dict()
        result["chosen_cost"] = self.chosen_cost.as_dict()
        return result


def choose_oracle_action(
    action_costs: Mapping[str, ActionCost],
    *,
    chosen_action: str,
    objective: str = "bytes",
) -> OracleDecision:
    """Choose the cheapest eligible action under one declared resource.

    ``objective`` must be ``"bytes"``, ``"macs"``, or ``"time"``.  The
    objective is never converted into another unit.  Stable action ordering
    resolves exact ties.  Actions absent from ``action_costs`` are ineligible.
    """

    if not action_costs:
        raise ValueError("at least one eligible action is required")
    unknown = set(action_costs) - set(ORACLE_ACTIONS)
    if unknown:
        raise ValueError(f"unknown oracle actions: {sorted(unknown)}")
    if chosen_action not in action_costs:
        raise ValueError("chosen_action must be present in action_costs")
    if objective not in ("bytes", "macs", "time"):
        raise ValueError("objective must be 'bytes', 'macs', or 'time'")

    order = {action: index for index, action in enumerate(ORACLE_ACTIONS)}

    def score(item: tuple[str, ActionCost]) -> tuple[float | int, int]:
        action, cost = item
        if objective == "bytes":
            value: float | int = cost.bytes_transferred
        elif objective == "macs":
            value = cost.host_macs
        else:
            if cost.measured_seconds is None:
                value = float("inf")
            else:
                value = cost.measured_seconds
        return value, order[action]

    candidates = list(action_costs.items())
    if objective == "time" and all(
        cost.measured_seconds is None for _, cost in candidates
    ):
        raise ValueError("time objective requires at least one measured time")
    oracle_action, oracle_cost = min(candidates, key=score)
    chosen_cost = action_costs[chosen_action]
    time_regret = (
        None
        if (
            chosen_cost.measured_seconds is None
            or oracle_cost.measured_seconds is None
        )
        else chosen_cost.measured_seconds - oracle_cost.measured_seconds
    )
    return OracleDecision(
        objective=objective,
        oracle_action=oracle_action,
        chosen_action=chosen_action,
        oracle_cost=oracle_cost,
        chosen_cost=chosen_cost,
        byte_regret=(
            chosen_cost.bytes_transferred - oracle_cost.bytes_transferred
        ),
        mac_regret=chosen_cost.host_macs - oracle_cost.host_macs,
        time_regret_seconds=time_regret,
        action_match=chosen_action == oracle_action,
    )
