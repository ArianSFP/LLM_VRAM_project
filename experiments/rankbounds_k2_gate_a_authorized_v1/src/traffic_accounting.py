from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

try:
    from .common import (
        FINAL_DOWN_SOURCE_DIR,
        MODEL_BYTES,
        ContractError,
        sha256_file,
    )
except ImportError:
    from common import (  # type: ignore
        FINAL_DOWN_SOURCE_DIR,
        MODEL_BYTES,
        ContractError,
        sha256_file,
    )


Q8_BLOCK_VALUES = 32
Q8_CODE_BYTES_PER_BLOCK = 32
Q8_SCALE_BYTES_PER_BLOCK = 2
Q8_BLOCK_BYTES = Q8_CODE_BYTES_PER_BLOCK + Q8_SCALE_BYTES_PER_BLOCK

DOWN_INPUT_WIDTH = 512
DOWN_OUTPUT_WIDTH = 2_048
MODEL_EXPERT_COUNT = 256
SELECTED_EXPERTS_PER_LAYER = 8
MATRIX_COEFFICIENTS_PER_EXPERT = DOWN_INPUT_WIDTH * DOWN_OUTPUT_WIDTH
DIRECTIONAL_COEFFICIENTS_PER_EXPERT = DOWN_INPUT_WIDTH

FLOAT64_BYTES = 8
EXACT_INTERVAL_BYTES_PER_COEFFICIENT = 2 * FLOAT64_BYTES
DEFAULT_PAGE_BYTES = 4_096
GGUF_DATA_OFFSET = 10_990_048

INVENTORY_PATH = (
    FINAL_DOWN_SOURCE_DIR / "artifacts" / "gguf_tensor_inventory.csv"
)
INVENTORY_SHA256 = (
    "56a1b520a4ea07bda3b36e8f9f5f016024e7ed1e16568a52abf7f35a5d380ec7"
)

STAGE_Q8 = "complete_q8_0"
STAGE_SIX_BIT = "complete_six_bit_residual"
STAGE_D4 = "D4"
STAGE_D6 = "D6"
STAGE_EXACT = "exact_directional"
STAGES = (STAGE_Q8, STAGE_SIX_BIT, STAGE_D4, STAGE_D6, STAGE_EXACT)

AUTHENTICATED_SELECTED_EXPERTS: Mapping[int, tuple[int, ...]] = {
    38: (209, 30, 9, 101, 234, 120, 0, 195),
    39: (250, 248, 9, 246, 1, 92, 75, 241),
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _require_integer(name: str, value: int, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ContractError(f"{name}: expected integer >= {minimum}, got {value!r}")
    return value


def _require_finite_number(
    name: str, value: int | float, *, minimum: float | None = None
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{name}: expected a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ContractError(f"{name}: nonfinite value {value!r}")
    if minimum is not None and result < minimum:
        raise ContractError(f"{name}: expected >= {minimum}, got {value!r}")
    return result


def _ceil_div(numerator: int, denominator: int) -> int:
    _require_integer("numerator", numerator)
    _require_integer("denominator", denominator, minimum=1)
    return (numerator + denominator - 1) // denominator


def _round_up(value: int, alignment: int) -> int:
    return _ceil_div(value, alignment) * alignment


@dataclass(frozen=True)
class GGUFDownTensorBinding:
    layer: int
    index: int
    tensor_name: str
    dimensions: tuple[int, int, int]
    ggml_type: str
    ggml_type_id: int
    element_count: int
    relative_offset: int
    absolute_offset: int
    encoded_bytes: int
    end_offset_exclusive: int

    @property
    def per_expert_element_count(self) -> int:
        return MATRIX_COEFFICIENTS_PER_EXPERT

    @property
    def per_expert_encoded_bytes(self) -> int:
        return self.encoded_bytes // MODEL_EXPERT_COUNT

    def validate(self) -> None:
        _require(self.layer in (38, 39), f"unsupported down-tensor layer {self.layer}")
        _require(
            self.tensor_name == f"blk.{self.layer}.ffn_down_exps.weight",
            f"layer {self.layer}: tensor identity mismatch",
        )
        _require(
            self.dimensions == (DOWN_INPUT_WIDTH, DOWN_OUTPUT_WIDTH, MODEL_EXPERT_COUNT),
            f"layer {self.layer}: dimensions changed: {self.dimensions!r}",
        )
        _require(self.ggml_type == "Q8_0", f"layer {self.layer}: GGML type changed")
        _require(self.ggml_type_id == 8, f"layer {self.layer}: GGML type ID changed")
        expected_elements = math.prod(self.dimensions)
        _require(
            self.element_count == expected_elements,
            f"layer {self.layer}: element count mismatch",
        )
        _require(
            MATRIX_COEFFICIENTS_PER_EXPERT % Q8_BLOCK_VALUES == 0,
            "down projection is not an integral number of Q8_0 blocks",
        )
        expected_per_expert = (
            MATRIX_COEFFICIENTS_PER_EXPERT // Q8_BLOCK_VALUES * Q8_BLOCK_BYTES
        )
        _require(
            self.encoded_bytes == expected_per_expert * MODEL_EXPERT_COUNT,
            f"layer {self.layer}: encoded byte count mismatch",
        )
        _require(
            self.per_expert_encoded_bytes == expected_per_expert,
            f"layer {self.layer}: expert slice byte count mismatch",
        )
        _require(
            self.absolute_offset - self.relative_offset == GGUF_DATA_OFFSET,
            f"layer {self.layer}: GGUF data offset changed",
        )
        _require(
            self.end_offset_exclusive == self.absolute_offset + self.encoded_bytes,
            f"layer {self.layer}: tensor end offset mismatch",
        )
        _require(
            0 <= self.absolute_offset < self.end_offset_exclusive <= MODEL_BYTES,
            f"layer {self.layer}: tensor interval lies outside the authoritative GGUF",
        )


DECLARED_DOWN_TENSOR_BINDINGS: Mapping[int, GGUFDownTensorBinding] = {
    38: GGUFDownTensorBinding(
        layer=38,
        index=701,
        tensor_name="blk.38.ffn_down_exps.weight",
        dimensions=(512, 2_048, 256),
        ggml_type="Q8_0",
        ggml_type_id=8,
        element_count=268_435_456,
        relative_offset=35_131_801_344,
        absolute_offset=35_142_791_392,
        encoded_bytes=285_212_672,
        end_offset_exclusive=35_428_004_064,
    ),
    39: GGUFDownTensorBinding(
        layer=39,
        index=724,
        tensor_name="blk.39.ffn_down_exps.weight",
        dimensions=(512, 2_048, 256),
        ggml_type="Q8_0",
        ggml_type_id=8,
        element_count=268_435_456,
        relative_offset=36_031_056_384,
        absolute_offset=36_042_046_432,
        encoded_bytes=285_212_672,
        end_offset_exclusive=36_327_259_104,
    ),
}


@dataclass(frozen=True)
class Q8ExpertSlice:
    layer: int
    expert: int
    tensor_name: str
    absolute_offset: int
    end_offset_exclusive: int
    encoded_bytes: int

    def validate(self, binding: GGUFDownTensorBinding) -> None:
        _require(self.layer == binding.layer, "expert slice layer mismatch")
        _require(self.tensor_name == binding.tensor_name, "expert slice tensor mismatch")
        _require_integer("expert", self.expert)
        _require(self.expert < MODEL_EXPERT_COUNT, "expert ID outside tensor")
        expected_start = (
            binding.absolute_offset + self.expert * binding.per_expert_encoded_bytes
        )
        _require(self.absolute_offset == expected_start, "expert slice start mismatch")
        _require(
            self.encoded_bytes == binding.per_expert_encoded_bytes,
            "expert slice length mismatch",
        )
        _require(
            self.end_offset_exclusive == self.absolute_offset + self.encoded_bytes,
            "expert slice end mismatch",
        )
        _require(
            binding.absolute_offset
            <= self.absolute_offset
            < self.end_offset_exclusive
            <= binding.end_offset_exclusive,
            "expert slice escapes source tensor",
        )


def _parse_dimensions(value: str) -> tuple[int, int, int]:
    try:
        parsed = tuple(int(item) for item in value.split("x"))
    except (TypeError, ValueError) as exc:
        raise ContractError(f"invalid GGUF dimensions {value!r}") from exc
    if len(parsed) != 3:
        raise ContractError(f"expected three GGUF dimensions, got {value!r}")
    return parsed


def _binding_from_inventory_row(row: Mapping[str, str], layer: int) -> GGUFDownTensorBinding:
    try:
        result = GGUFDownTensorBinding(
            layer=layer,
            index=int(row["index"]),
            tensor_name=row["tensor_name"],
            dimensions=_parse_dimensions(row["ggml_dimensions"]),
            ggml_type=row["ggml_type"],
            ggml_type_id=int(row["ggml_type_id"]),
            element_count=int(row["element_count"]),
            relative_offset=int(row["relative_offset"]),
            absolute_offset=int(row["absolute_offset"]),
            encoded_bytes=int(row["encoded_bytes"]),
            end_offset_exclusive=int(row["end_offset_exclusive"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError(f"malformed inventory row for layer {layer}") from exc
    result.validate()
    return result


def authenticate_tensor_inventory(
    path: Path = INVENTORY_PATH,
) -> dict[int, GGUFDownTensorBinding]:
    """Authenticate only the aggregate tensor-inventory metadata, then bind L38/L39."""

    if not path.is_file():
        raise ContractError(f"GGUF tensor inventory is missing: {path}")
    observed_sha = sha256_file(path)
    _require(
        observed_sha == INVENTORY_SHA256,
        f"GGUF tensor inventory SHA-256 mismatch: {observed_sha}",
    )
    required_names = {
        layer: binding.tensor_name for layer, binding in DECLARED_DOWN_TENSOR_BINDINGS.items()
    }
    found: dict[int, GGUFDownTensorBinding] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        _require(reader.fieldnames is not None, "GGUF tensor inventory has no header")
        for row in reader:
            for layer, tensor_name in required_names.items():
                if row.get("tensor_name") == tensor_name:
                    _require(layer not in found, f"duplicate inventory row for layer {layer}")
                    found[layer] = _binding_from_inventory_row(row, layer)
    _require(set(found) == set(required_names), "required L38/L39 down tensors are missing")
    for layer, declared in DECLARED_DOWN_TENSOR_BINDINGS.items():
        _require(found[layer] == declared, f"layer {layer}: declared GGUF binding changed")
    return found


def validate_bindings(
    bindings: Mapping[int, GGUFDownTensorBinding], layers: Sequence[int]
) -> None:
    expected_layers = tuple(layers)
    _require(len(expected_layers) > 0, "at least one layer binding is required")
    _require(len(set(expected_layers)) == len(expected_layers), "duplicate layer binding")
    for layer in expected_layers:
        _require(layer in DECLARED_DOWN_TENSOR_BINDINGS, f"unsupported layer {layer}")
        _require(layer in bindings, f"missing source binding for layer {layer}")
        bindings[layer].validate()
        _require(
            bindings[layer] == DECLARED_DOWN_TENSOR_BINDINGS[layer],
            f"layer {layer}: source binding mismatch",
        )


def selected_expert_q8_slices(
    binding: GGUFDownTensorBinding, expert_ids: Sequence[int]
) -> tuple[Q8ExpertSlice, ...]:
    binding.validate()
    experts = tuple(expert_ids)
    _require(
        len(experts) == SELECTED_EXPERTS_PER_LAYER,
        f"expected {SELECTED_EXPERTS_PER_LAYER} selected experts",
    )
    _require(len(set(experts)) == len(experts), "selected expert IDs are not unique")
    result: list[Q8ExpertSlice] = []
    for expert in experts:
        _require_integer("expert", expert)
        _require(expert < MODEL_EXPERT_COUNT, f"expert ID {expert} outside tensor")
        start = binding.absolute_offset + expert * binding.per_expert_encoded_bytes
        item = Q8ExpertSlice(
            layer=binding.layer,
            expert=expert,
            tensor_name=binding.tensor_name,
            absolute_offset=start,
            end_offset_exclusive=start + binding.per_expert_encoded_bytes,
            encoded_bytes=binding.per_expert_encoded_bytes,
        )
        item.validate(binding)
        result.append(item)
    return tuple(result)


def _source_page_union_bytes(slices: Sequence[Q8ExpertSlice], page_bytes: int) -> int:
    _require_integer("page_bytes", page_bytes, minimum=1)
    _require((page_bytes & (page_bytes - 1)) == 0, "page size must be a power of two")
    page_intervals: list[tuple[int, int]] = []
    for item in slices:
        first_page = item.absolute_offset // page_bytes
        last_page_exclusive = _ceil_div(item.end_offset_exclusive, page_bytes)
        page_intervals.append((first_page, last_page_exclusive))
    total_pages = 0
    current_start: int | None = None
    current_end: int | None = None
    for start, end in sorted(page_intervals):
        if current_start is None:
            current_start, current_end = start, end
        elif start <= current_end:
            current_end = max(current_end, end)
        else:
            total_pages += current_end - current_start
            current_start, current_end = start, end
    if current_start is not None and current_end is not None:
        total_pages += current_end - current_start
    return total_pages * page_bytes


@dataclass(frozen=True)
class TrafficBreakdown:
    precision_stage: str
    layers: tuple[int, ...]
    experts_per_layer: int
    coefficients_per_expert: int
    coefficient_payload_bytes: int
    scale_bytes: int
    interval_radius_bytes: int
    header_bytes: int
    alignment_padding_bytes: int
    logical_bytes: int
    macs: int
    page_size_bytes: int
    packed_page_rounded_bytes: int
    expert_major_page_rounded_bytes: int
    source_offset_page_rounded_bytes: int | None
    page_rounded_bytes: int
    source_slices: tuple[Q8ExpertSlice, ...]
    assumptions: tuple[str, ...]

    def validate(self) -> None:
        _require(self.precision_stage in STAGES, "unknown traffic precision stage")
        _require(len(self.layers) > 0, "traffic record has no layers")
        _require(tuple(sorted(set(self.layers))) == self.layers, "layers not canonical")
        _require_integer("experts_per_layer", self.experts_per_layer, minimum=1)
        _require_integer("coefficients_per_expert", self.coefficients_per_expert, minimum=1)
        for field in (
            "coefficient_payload_bytes",
            "scale_bytes",
            "interval_radius_bytes",
            "header_bytes",
            "alignment_padding_bytes",
            "logical_bytes",
            "macs",
            "page_size_bytes",
            "packed_page_rounded_bytes",
            "expert_major_page_rounded_bytes",
            "page_rounded_bytes",
        ):
            _require_integer(field, getattr(self, field), minimum=1 if field == "page_size_bytes" else 0)
        _require(
            (self.page_size_bytes & (self.page_size_bytes - 1)) == 0,
            "page size must be a power of two",
        )
        expected_logical = (
            self.coefficient_payload_bytes
            + self.scale_bytes
            + self.interval_radius_bytes
            + self.header_bytes
            + self.alignment_padding_bytes
        )
        _require(self.logical_bytes == expected_logical, "logical-byte identity failed")
        _require(
            self.packed_page_rounded_bytes >= self.logical_bytes,
            "packed page bytes below logical bytes",
        )
        _require(
            self.expert_major_page_rounded_bytes >= self.logical_bytes,
            "expert-major page bytes below logical bytes",
        )
        for field in (
            self.packed_page_rounded_bytes,
            self.expert_major_page_rounded_bytes,
            self.page_rounded_bytes,
        ):
            _require(field % self.page_size_bytes == 0, "page bytes are not page-aligned")
        if self.source_offset_page_rounded_bytes is None:
            _require(not self.source_slices, "source slices lack source-page accounting")
            _require(
                self.page_rounded_bytes == self.expert_major_page_rounded_bytes,
                "page-rounded policy changed for codec records",
            )
        else:
            _require_integer(
                "source_offset_page_rounded_bytes",
                self.source_offset_page_rounded_bytes,
            )
            _require(
                self.source_offset_page_rounded_bytes % self.page_size_bytes == 0,
                "source-offset page bytes are not page-aligned",
            )
            _require(
                self.source_offset_page_rounded_bytes >= self.logical_bytes,
                "source-offset page bytes below logical bytes",
            )
            _require(
                self.page_rounded_bytes == self.source_offset_page_rounded_bytes,
                "page-rounded policy changed for GGUF source slices",
            )
            _require(
                len(self.source_slices) == len(self.layers) * self.experts_per_layer,
                "source slice count mismatch",
            )

    def to_dict(self) -> dict[str, object]:
        self.validate()
        return asdict(self)


def _per_expert_components(stage: str) -> tuple[int, int, int, int, int, int, tuple[str, ...]]:
    """Return coefficients, payload, scales, radii, headers, MACs, assumptions."""

    if stage == STAGE_Q8:
        _require(
            MATRIX_COEFFICIENTS_PER_EXPERT % Q8_BLOCK_VALUES == 0,
            "Q8_0 block geometry is not integral",
        )
        blocks = MATRIX_COEFFICIENTS_PER_EXPERT // Q8_BLOCK_VALUES
        return (
            MATRIX_COEFFICIENTS_PER_EXPERT,
            blocks * Q8_CODE_BYTES_PER_BLOCK,
            blocks * Q8_SCALE_BYTES_PER_BLOCK,
            0,
            0,
            MATRIX_COEFFICIENTS_PER_EXPERT,
            (
                "Q8_0 uses 32 signed-byte codes and one binary16 scale per 32-value block",
                "selected experts are direct authenticated GGUF byte slices",
                "logical format has no additional header, radius, or alignment charge",
            ),
        )
    if stage == STAGE_SIX_BIT:
        return (
            MATRIX_COEFFICIENTS_PER_EXPERT,
            _ceil_div(MATRIX_COEFFICIENTS_PER_EXPERT * 6, 8),
            FLOAT64_BYTES,
            0,
            0,
            MATRIX_COEFFICIENTS_PER_EXPERT,
            (
                "residual stream packs six bits per matrix coefficient",
                "one binary64 scale is stored per expert",
                "logical format has no additional header, radius, or alignment charge",
            ),
        )
    if stage in (STAGE_D4, STAGE_D6):
        bits = 4 if stage == STAGE_D4 else 6
        return (
            DIRECTIONAL_COEFFICIENTS_PER_EXPERT,
            _ceil_div(DIRECTIONAL_COEFFICIENTS_PER_EXPERT * bits, 8),
            FLOAT64_BYTES,
            0,
            0,
            DIRECTIONAL_COEFFICIENTS_PER_EXPERT,
            (
                f"{stage} packs {bits} bits per directional coefficient",
                "one binary64 scale is stored per expert",
                "interval radius is derived from the codec scale and is not retransmitted",
                "logical format has no additional header or alignment charge",
            ),
        )
    if stage == STAGE_EXACT:
        return (
            DIRECTIONAL_COEFFICIENTS_PER_EXPERT,
            DIRECTIONAL_COEFFICIENTS_PER_EXPERT
            * EXACT_INTERVAL_BYTES_PER_COEFFICIENT,
            0,
            0,
            0,
            DIRECTIONAL_COEFFICIENTS_PER_EXPERT,
            (
                "exact directional format stores binary64 lower and upper endpoints",
                "logical format has no separate scale, radius, header, or alignment charge",
            ),
        )
    raise ContractError(f"unsupported precision stage {stage!r}")


def derive_layer_breakdown(
    stage: str,
    *,
    layer: int,
    binding: GGUFDownTensorBinding | None = None,
    expert_ids: Sequence[int] | None = None,
    page_size_bytes: int = DEFAULT_PAGE_BYTES,
) -> TrafficBreakdown:
    _require_integer("page_size_bytes", page_size_bytes, minimum=1)
    _require(
        (page_size_bytes & (page_size_bytes - 1)) == 0,
        "page size must be a power of two",
    )
    selected_binding = binding or DECLARED_DOWN_TENSOR_BINDINGS.get(layer)
    if selected_binding is None:
        raise ContractError(f"no declared down-tensor binding for layer {layer}")
    validate_bindings({layer: selected_binding}, (layer,))
    selected_experts = tuple(
        expert_ids
        if expert_ids is not None
        else AUTHENTICATED_SELECTED_EXPERTS.get(layer, ())
    )
    slices = selected_expert_q8_slices(selected_binding, selected_experts)
    (
        coefficients_per_expert,
        payload_per_expert,
        scale_per_expert,
        radius_per_expert,
        header_per_expert,
        macs_per_expert,
        assumptions,
    ) = _per_expert_components(stage)
    expert_count = len(selected_experts)
    alignment_per_expert = 0
    record_bytes = (
        payload_per_expert
        + scale_per_expert
        + radius_per_expert
        + header_per_expert
        + alignment_per_expert
    )
    logical_bytes = record_bytes * expert_count
    packed_page_bytes = _round_up(logical_bytes, page_size_bytes)
    expert_major_page_bytes = (
        _round_up(record_bytes, page_size_bytes) * expert_count
    )
    source_slices: tuple[Q8ExpertSlice, ...] = ()
    source_page_bytes: int | None = None
    page_bytes = expert_major_page_bytes
    if stage == STAGE_Q8:
        source_slices = slices
        _require(
            sum(item.encoded_bytes for item in source_slices) == logical_bytes,
            "selected GGUF slices do not equal the Q8 logical baseline",
        )
        source_page_bytes = _source_page_union_bytes(source_slices, page_size_bytes)
        page_bytes = source_page_bytes
    result = TrafficBreakdown(
        precision_stage=stage,
        layers=(layer,),
        experts_per_layer=expert_count,
        coefficients_per_expert=coefficients_per_expert,
        coefficient_payload_bytes=payload_per_expert * expert_count,
        scale_bytes=scale_per_expert * expert_count,
        interval_radius_bytes=radius_per_expert * expert_count,
        header_bytes=header_per_expert * expert_count,
        alignment_padding_bytes=alignment_per_expert * expert_count,
        logical_bytes=logical_bytes,
        macs=macs_per_expert * expert_count,
        page_size_bytes=page_size_bytes,
        packed_page_rounded_bytes=packed_page_bytes,
        expert_major_page_rounded_bytes=expert_major_page_bytes,
        source_offset_page_rounded_bytes=source_page_bytes,
        page_rounded_bytes=page_bytes,
        source_slices=source_slices,
        assumptions=assumptions,
    )
    result.validate()
    return result


def derive_layer_baselines(
    *,
    layer: int,
    binding: GGUFDownTensorBinding | None = None,
    expert_ids: Sequence[int] | None = None,
    page_size_bytes: int = DEFAULT_PAGE_BYTES,
) -> dict[str, TrafficBreakdown]:
    return {
        stage: derive_layer_breakdown(
            stage,
            layer=layer,
            binding=binding,
            expert_ids=expert_ids,
            page_size_bytes=page_size_bytes,
        )
        for stage in STAGES
    }


def combine_layer_breakdowns(
    records: Sequence[TrafficBreakdown],
) -> TrafficBreakdown:
    items = tuple(records)
    _require(len(items) > 0, "no layer traffic records to combine")
    for item in items:
        item.validate()
        _require(len(item.layers) == 1, "combine expects one-layer records")
    stage = items[0].precision_stage
    experts = items[0].experts_per_layer
    coefficients = items[0].coefficients_per_expert
    page_size = items[0].page_size_bytes
    assumptions = items[0].assumptions
    for item in items[1:]:
        _require(item.precision_stage == stage, "cannot combine different stages")
        _require(item.experts_per_layer == experts, "expert count differs by layer")
        _require(
            item.coefficients_per_expert == coefficients,
            "coefficient geometry differs by layer",
        )
        _require(item.page_size_bytes == page_size, "page size differs by layer")
        _require(item.assumptions == assumptions, "encoding assumptions differ by layer")
    layers = tuple(sorted(item.layers[0] for item in items))
    _require(len(set(layers)) == len(layers), "duplicate layer traffic record")
    source_slices = tuple(slice_ for item in items for slice_ in item.source_slices)
    if all(item.source_offset_page_rounded_bytes is not None for item in items):
        source_page_bytes: int | None = sum(
            int(item.source_offset_page_rounded_bytes) for item in items
        )
    else:
        _require(
            all(item.source_offset_page_rounded_bytes is None for item in items),
            "partial source-offset page accounting",
        )
        source_page_bytes = None
    page_rounded_bytes = (
        source_page_bytes
        if source_page_bytes is not None
        else sum(item.expert_major_page_rounded_bytes for item in items)
    )
    result = TrafficBreakdown(
        precision_stage=stage,
        layers=layers,
        experts_per_layer=experts,
        coefficients_per_expert=coefficients,
        coefficient_payload_bytes=sum(item.coefficient_payload_bytes for item in items),
        scale_bytes=sum(item.scale_bytes for item in items),
        interval_radius_bytes=sum(item.interval_radius_bytes for item in items),
        header_bytes=sum(item.header_bytes for item in items),
        alignment_padding_bytes=sum(item.alignment_padding_bytes for item in items),
        logical_bytes=sum(item.logical_bytes for item in items),
        macs=sum(item.macs for item in items),
        page_size_bytes=page_size,
        packed_page_rounded_bytes=sum(item.packed_page_rounded_bytes for item in items),
        expert_major_page_rounded_bytes=sum(
            item.expert_major_page_rounded_bytes for item in items
        ),
        source_offset_page_rounded_bytes=source_page_bytes,
        page_rounded_bytes=page_rounded_bytes,
        source_slices=source_slices,
        assumptions=assumptions,
    )
    result.validate()
    return result


def derive_k2_baselines(
    *,
    bindings: Mapping[int, GGUFDownTensorBinding] = DECLARED_DOWN_TENSOR_BINDINGS,
    selected_experts: Mapping[int, Sequence[int]] = AUTHENTICATED_SELECTED_EXPERTS,
    page_size_bytes: int = DEFAULT_PAGE_BYTES,
) -> dict[str, TrafficBreakdown]:
    layers = (38, 39)
    validate_bindings(bindings, layers)
    per_layer = {
        layer: derive_layer_baselines(
            layer=layer,
            binding=bindings[layer],
            expert_ids=selected_experts.get(layer),
            page_size_bytes=page_size_bytes,
        )
        for layer in layers
    }
    return {
        stage: combine_layer_breakdowns([per_layer[layer][stage] for layer in layers])
        for stage in STAGES
    }


def proof_bytes_for_records(
    breakdown: TrafficBreakdown,
    record_count: int,
    *,
    byte_field: str = "logical_bytes",
) -> int:
    breakdown.validate()
    _require_integer("record_count", record_count)
    _require(
        byte_field in {
            "logical_bytes",
            "packed_page_rounded_bytes",
            "expert_major_page_rounded_bytes",
            "page_rounded_bytes",
        },
        f"unsupported byte field {byte_field!r}",
    )
    return int(getattr(breakdown, byte_field)) * record_count


def proof_ratios(
    proof_bytes: int | float,
    six_bit_residual_bytes: int | float,
    q8_bytes: int | float,
) -> dict[str, float]:
    proof = _require_finite_number("proof_bytes", proof_bytes, minimum=0.0)
    six_bit = _require_finite_number(
        "six_bit_residual_bytes", six_bit_residual_bytes, minimum=0.0
    )
    q8 = _require_finite_number("q8_bytes", q8_bytes, minimum=0.0)
    _require(six_bit > 0.0, "six-bit residual denominator must be positive")
    _require(q8 > 0.0, "Q8 denominator must be positive")
    return {
        "proof_to_six_bit_ratio": proof / six_bit,
        "proof_to_q8_ratio": proof / q8,
    }


def per_layer_traffic_shares(
    layer_bytes: Mapping[int, int | float],
) -> dict[int, float]:
    _require(len(layer_bytes) > 0, "layer traffic mapping is empty")
    canonical: dict[int, float] = {}
    for layer, value in layer_bytes.items():
        _require_integer("layer", layer)
        _require(layer not in canonical, "duplicate layer traffic entry")
        canonical[layer] = _require_finite_number(
            f"layer_{layer}_bytes", value, minimum=0.0
        )
    total = math.fsum(canonical.values())
    _require(math.isfinite(total) and total > 0.0, "total layer traffic must be positive")
    return {layer: value / total for layer, value in sorted(canonical.items())}


def percentile(values: Iterable[int | float], percentile_value: int | float) -> float:
    q = _require_finite_number("percentile", percentile_value)
    _require(0.0 <= q <= 100.0, "percentile must lie in [0, 100]")
    data = [
        _require_finite_number(f"values[{index}]", value, minimum=0.0)
        for index, value in enumerate(values)
    ]
    _require(len(data) > 0, "percentile input is empty")
    data.sort()
    if len(data) == 1:
        return data[0]
    position = (len(data) - 1) * q / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return data[lower]
    fraction = position - lower
    return data[lower] + fraction * (data[upper] - data[lower])


def p50_p95(values: Iterable[int | float]) -> dict[str, float | int]:
    data = list(values)
    _require(len(data) > 0, "traffic summary input is empty")
    checked = [
        _require_finite_number(f"values[{index}]", value, minimum=0.0)
        for index, value in enumerate(data)
    ]
    return {
        "count": len(checked),
        "minimum": min(checked),
        "mean": math.fsum(checked) / len(checked),
        "p50": percentile(checked, 50.0),
        "p95": percentile(checked, 95.0),
        "maximum": max(checked),
    }


def per_layer_share_summary(
    positions: Iterable[Mapping[int, int | float]],
) -> dict[int, dict[str, float | int]]:
    rows = list(positions)
    _require(len(rows) > 0, "layer-share summary input is empty")
    first_layers = set(rows[0])
    _require(len(first_layers) > 0, "position has no layer traffic")
    shares: dict[int, list[float]] = {layer: [] for layer in first_layers}
    for index, row in enumerate(rows):
        _require(set(row) == first_layers, f"position {index}: layer set changed")
        row_shares = per_layer_traffic_shares(row)
        for layer in first_layers:
            shares[layer].append(row_shares[layer])
    return {layer: p50_p95(shares[layer]) for layer in sorted(shares)}


def ratio_summary(
    proof_bytes: Sequence[int | float],
    baseline_bytes: Sequence[int | float] | int | float,
) -> dict[str, float | int]:
    _require(len(proof_bytes) > 0, "ratio summary proof input is empty")
    if isinstance(baseline_bytes, (int, float)) and not isinstance(baseline_bytes, bool):
        baselines = [baseline_bytes] * len(proof_bytes)
    else:
        baselines = list(baseline_bytes)  # type: ignore[arg-type]
    _require(len(baselines) == len(proof_bytes), "ratio inputs have different lengths")
    ratios: list[float] = []
    for index, (proof, baseline) in enumerate(zip(proof_bytes, baselines)):
        numerator = _require_finite_number(f"proof_bytes[{index}]", proof, minimum=0.0)
        denominator = _require_finite_number(
            f"baseline_bytes[{index}]", baseline, minimum=0.0
        )
        _require(denominator > 0.0, f"baseline_bytes[{index}] must be positive")
        ratios.append(numerator / denominator)
    return p50_p95(ratios)


def traffic_table_rows(
    baselines: Mapping[str, TrafficBreakdown],
) -> list[dict[str, object]]:
    _require(set(baselines) == set(STAGES), "traffic baseline stage inventory changed")
    rows: list[dict[str, object]] = []
    for stage in STAGES:
        item = baselines[stage]
        item.validate()
        rows.append(item.to_dict())
    return rows
