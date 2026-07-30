"""Byte- and MAC-explicit economics for affine final-down representations.

The accounting deliberately keeps static storage, residency, transfer bytes,
MACs, and measured time in separate fields.  It never converts one resource
into another implicitly.  Values describe one final MoE layer unless stated
otherwise.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from numbers import Integral
from typing import Iterable, Literal


DEFAULT_ALIGNMENT = 64
DEFAULT_EXPERTS = 256
DEFAULT_SELECTED_EXPERTS = 8
DEFAULT_INPUT_WIDTH = 512
DEFAULT_OUTPUT_WIDTH = 2048
Q8_BLOCK_WIDTH = 32
Q8_BLOCK_BYTES = 34  # binary16 scale plus 32 signed bytes


def _nonnegative_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _positive_int(name: str, value: int) -> int:
    result = _nonnegative_int(name, value)
    if result == 0:
        raise ValueError(f"{name} must be positive")
    return result


def packed_bytes(elements: int, bits_per_element: int) -> int:
    count = _nonnegative_int("elements", elements)
    bits = _positive_int("bits_per_element", bits_per_element)
    return (count * bits + 7) // 8


def align_up(value: int, alignment: int) -> int:
    offset = _nonnegative_int("value", value)
    boundary = _positive_int("alignment", alignment)
    return ((offset + boundary - 1) // boundary) * boundary


PRECISION_BITS = {
    "float64": 64,
    "exact_float64": 64,
    "float32": 32,
    "float16": 16,
    "int16_row_scaled": 16,
    "int8_row_scaled": 8,
}


def precision_bits(precision: str) -> int:
    try:
        return PRECISION_BITS[precision]
    except KeyError as exc:
        raise ValueError(
            f"unsupported precision {precision!r}; expected one of "
            f"{sorted(PRECISION_BITS)}"
        ) from exc


def uses_row_scales(precision: str) -> bool:
    precision_bits(precision)
    return precision.endswith("_row_scaled")


@dataclass(frozen=True)
class StorageComponent:
    name: str
    payload_bytes: int
    padding_before_bytes: int
    offset: int
    end_offset: int
    element_count: int
    bits_per_element: int
    scale_count: int
    scale_bytes: int
    category: str

    @property
    def allocated_bytes(self) -> int:
        return self.payload_bytes + self.padding_before_bytes

    def as_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["allocated_bytes"] = self.allocated_bytes
        return result


@dataclass(frozen=True)
class StorageLayout:
    components: tuple[StorageComponent, ...]
    payload_bytes: int
    inter_component_padding_bytes: int
    final_padding_bytes: int
    total_bytes: int
    alignment: int

    def component(self, name: str) -> StorageComponent:
        for component in self.components:
            if component.name == name:
                return component
        raise KeyError(name)

    def category_bytes(self, category: str) -> int:
        return sum(
            component.payload_bytes + component.padding_before_bytes
            for component in self.components
            if component.category == category
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "components": [component.as_dict() for component in self.components],
            "payload_bytes": self.payload_bytes,
            "inter_component_padding_bytes": (
                self.inter_component_padding_bytes
            ),
            "final_padding_bytes": self.final_padding_bytes,
            "total_bytes": self.total_bytes,
            "alignment": self.alignment,
        }


@dataclass(frozen=True)
class ArrayEncoding:
    name: str
    shape: tuple[int, ...]
    precision: str
    scale_count: int = 0
    scale_precision: str = "float16"
    category: str = "shared"


def _elements(shape: tuple[int, ...]) -> int:
    result = 1
    for dimension in shape:
        result *= _nonnegative_int("shape dimension", dimension)
    return result


def build_storage_layout(
    arrays: Iterable[ArrayEncoding],
    *,
    fixed_components: Iterable[tuple[str, int, str]] = (),
    alignment: int = DEFAULT_ALIGNMENT,
) -> StorageLayout:
    """Pack every declared payload with explicit component alignment."""

    boundary = _positive_int("alignment", alignment)
    cursor = 0
    payload_total = 0
    padding_total = 0
    components: list[StorageComponent] = []

    declarations: list[tuple[str, int, int, int, int, str]] = []
    for array in arrays:
        elements = _elements(array.shape)
        bits = precision_bits(array.precision)
        scales = _nonnegative_int("scale_count", array.scale_count)
        if uses_row_scales(array.precision) and scales == 0 and elements:
            raise ValueError(
                f"{array.name} uses row-scaled precision but declares no scales"
            )
        if not uses_row_scales(array.precision) and scales:
            raise ValueError(
                f"{array.name} declares scales for an unscaled precision"
            )
        scale_bits = precision_bits(array.scale_precision)
        value_bytes = packed_bytes(elements, bits)
        scale_bytes = packed_bytes(scales, scale_bits)
        declarations.append(
            (
                array.name,
                elements,
                bits,
                scales,
                value_bytes + scale_bytes,
                array.category,
            )
        )
    for name, byte_count, category in fixed_components:
        bytes_value = _nonnegative_int(f"{name} bytes", byte_count)
        declarations.append(
            (str(name), bytes_value, 8, 0, bytes_value, str(category))
        )

    for name, elements, bits, scale_count, payload, category in declarations:
        offset = align_up(cursor, boundary) if payload else cursor
        padding = offset - cursor
        end = offset + payload
        scale_bytes = (
            payload - packed_bytes(elements, bits) if scale_count else 0
        )
        components.append(
            StorageComponent(
                name=name,
                payload_bytes=payload,
                padding_before_bytes=padding,
                offset=offset,
                end_offset=end,
                element_count=elements,
                bits_per_element=bits,
                scale_count=scale_count,
                scale_bytes=scale_bytes,
                category=category,
            )
        )
        cursor = end
        payload_total += payload
        padding_total += padding
    total = align_up(cursor, boundary)
    return StorageLayout(
        components=tuple(components),
        payload_bytes=payload_total,
        inter_component_padding_bytes=padding_total,
        final_padding_bytes=total - cursor,
        total_bytes=total,
        alignment=boundary,
    )


ResidencyScenario = Literal[
    "all_expert_data_resident",
    "hot_expert_data_resident",
    "all_expert_data_streamed",
]


@dataclass(frozen=True)
class SharedAffineCoreAccounting:
    input_width: int
    output_width: int
    right_rank: int
    output_rank: int
    experts: int
    selected_experts: int
    right_basis_precision: str
    output_basis_precision: str
    core_precision: str
    norm_precision: str
    residency_scenario: str
    hot_experts: int
    selected_hot_experts: int
    layout: StorageLayout
    shared_bytes: int
    expert_specific_bytes: int
    static_bytes_per_layer: int
    static_bytes_for_experts: int
    resident_bytes: int
    streamed_bytes_per_selected_expert: int
    streamed_bytes_per_token: int
    alpha_macs_per_token: int
    beta_macs_per_token: int
    core_bilinear_macs_per_token: int
    residual_bound_macs_per_token: int
    total_macs_per_token: int
    result_bytes_per_token: int
    measured_seconds: float | None = None

    def as_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["layout"] = self.layout.as_dict()
        return result


def account_shared_affine_core(
    *,
    right_rank: int,
    output_rank: int,
    input_width: int = DEFAULT_INPUT_WIDTH,
    output_width: int = DEFAULT_OUTPUT_WIDTH,
    experts: int = DEFAULT_EXPERTS,
    selected_experts: int = DEFAULT_SELECTED_EXPERTS,
    right_basis_precision: str = "float32",
    output_basis_precision: str = "float32",
    core_precision: str = "float32",
    norm_precision: str = "float32",
    cross_norms_per_expert: int = 3,
    right_basis_scale_count: int | None = None,
    output_basis_scale_count: int | None = None,
    core_scales_per_expert: int | None = None,
    layer_header_bytes: int = 128,
    expert_header_bytes: int = 32,
    expert_index_bytes: int = 2,
    selector_bytes_per_token: int = 8,
    alignment: int = DEFAULT_ALIGNMENT,
    residency_scenario: ResidencyScenario = "all_expert_data_resident",
    hot_experts: int = 0,
    selected_hot_experts: int = 0,
    share_beta_across_experts: bool = False,
    measured_seconds: float | None = None,
) -> SharedAffineCoreAccounting:
    """Count full static storage and per-token affine-core work/traffic."""

    dx = _positive_int("input_width", input_width)
    da = _positive_int("output_width", output_width)
    rx = _nonnegative_int("right_rank", right_rank)
    ra = _nonnegative_int("output_rank", output_rank)
    expert_count = _positive_int("experts", experts)
    selected = _positive_int("selected_experts", selected_experts)
    if selected > expert_count:
        raise ValueError("selected_experts exceeds experts")
    cross_count = _nonnegative_int(
        "cross_norms_per_expert", cross_norms_per_expert
    )
    hot = _nonnegative_int("hot_experts", hot_experts)
    selected_hot = _nonnegative_int(
        "selected_hot_experts", selected_hot_experts
    )
    if hot > expert_count or selected_hot > min(hot, selected):
        raise ValueError("hot-expert counts are inconsistent")
    if measured_seconds is not None and (
        not math.isfinite(measured_seconds) or measured_seconds < 0.0
    ):
        raise ValueError("measured_seconds must be finite and nonnegative")

    def inferred_scales(
        precision: str, rows: int, explicit: int | None
    ) -> int:
        if explicit is not None:
            return _nonnegative_int("explicit scale count", explicit)
        return rows if uses_row_scales(precision) else 0

    p_scales = inferred_scales(
        right_basis_precision, dx, right_basis_scale_count
    )
    g_scales = inferred_scales(
        output_basis_precision, da, output_basis_scale_count
    )
    c_scales_each = inferred_scales(
        core_precision, ra, core_scales_per_expert
    )
    arrays = (
        ArrayEncoding(
            "right_basis_P",
            (dx, rx),
            right_basis_precision,
            p_scales,
            category="shared",
        ),
        ArrayEncoding(
            "output_basis_G",
            (da, ra),
            output_basis_precision,
            g_scales,
            category="shared",
        ),
        ArrayEncoding(
            "expert_cores_C",
            (expert_count, ra, rx),
            core_precision,
            expert_count * c_scales_each,
            category="expert",
        ),
        ArrayEncoding(
            "cross_operator_norms",
            (expert_count, cross_count),
            norm_precision,
            category="expert",
        ),
    )
    fixed = (
        ("layer_header", layer_header_bytes, "shared"),
        (
            "expert_headers",
            expert_count * _nonnegative_int(
                "expert_header_bytes", expert_header_bytes
            ),
            "expert",
        ),
        (
            "expert_indices",
            expert_count * _nonnegative_int(
                "expert_index_bytes", expert_index_bytes
            ),
            "expert",
        ),
    )
    layout = build_storage_layout(
        arrays, fixed_components=fixed, alignment=alignment
    )
    shared_bytes = layout.category_bytes("shared")
    expert_bytes = layout.total_bytes - shared_bytes
    per_expert = align_up(
        math.ceil(expert_bytes / expert_count), alignment
    )

    if residency_scenario == "all_expert_data_resident":
        resident = layout.total_bytes
        selected_cold = 0
    elif residency_scenario == "hot_expert_data_resident":
        resident = min(
            layout.total_bytes,
            shared_bytes + hot * per_expert,
        )
        selected_cold = selected - selected_hot
    elif residency_scenario == "all_expert_data_streamed":
        resident = shared_bytes
        selected_cold = selected
    else:
        raise ValueError("unknown residency_scenario")
    streamed_per_token = (
        selected_cold * per_expert
        + _nonnegative_int("selector_bytes_per_token", selector_bytes_per_token)
    )

    # alpha=P.T x, beta=G.T a, beta.T C alpha.  Bound work includes
    # reconstructing P alpha and G beta plus small norm/scalar operations.
    alpha_macs = selected * dx * rx
    beta_evaluations = 1 if share_beta_across_experts and selected else selected
    beta_macs = beta_evaluations * da * ra
    core_macs = selected * (ra * rx + ra)
    residual_bound_macs = selected * (
        dx * rx + da * ra + rx + ra + 3
    )
    total_macs = alpha_macs + beta_macs + core_macs + residual_bound_macs
    return SharedAffineCoreAccounting(
        input_width=dx,
        output_width=da,
        right_rank=rx,
        output_rank=ra,
        experts=expert_count,
        selected_experts=selected,
        right_basis_precision=right_basis_precision,
        output_basis_precision=output_basis_precision,
        core_precision=core_precision,
        norm_precision=norm_precision,
        residency_scenario=residency_scenario,
        hot_experts=hot,
        selected_hot_experts=selected_hot,
        layout=layout,
        shared_bytes=shared_bytes,
        expert_specific_bytes=expert_bytes,
        static_bytes_per_layer=layout.total_bytes,
        static_bytes_for_experts=expert_bytes,
        resident_bytes=resident,
        streamed_bytes_per_selected_expert=per_expert,
        streamed_bytes_per_token=streamed_per_token,
        alpha_macs_per_token=alpha_macs,
        beta_macs_per_token=beta_macs,
        core_bilinear_macs_per_token=core_macs,
        residual_bound_macs_per_token=residual_bound_macs,
        total_macs_per_token=total_macs,
        result_bytes_per_token=selected * 8,
        measured_seconds=measured_seconds,
    )


@dataclass(frozen=True)
class ExactRepairAccounting:
    input_width: int
    output_width: int
    selected_experts: int
    competitor_count: int
    six_bit_residual_bytes_per_expert: int
    q8_bytes_per_expert: int
    six_bit_residual_bytes_per_token: int
    q8_bytes_per_token: int
    exact_scalar_macs_per_token: int
    exact_projection_macs_per_token: int
    exact_scalar_result_bytes: int
    exact_projection_result_bytes: int
    physical_nvme_bytes: int | None
    measured_scalar_seconds: float | None
    measured_projection_seconds: float | None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def account_exact_repairs(
    *,
    input_width: int = DEFAULT_INPUT_WIDTH,
    output_width: int = DEFAULT_OUTPUT_WIDTH,
    selected_experts: int = DEFAULT_SELECTED_EXPERTS,
    competitor_count: int = 2,
    residual_symbol_bits: int = 6,
    residual_scale_bytes_per_block: int = 0,
    q8_block_width: int = Q8_BLOCK_WIDTH,
    q8_block_bytes: int = Q8_BLOCK_BYTES,
    physical_nvme_bytes: int | None = None,
    measured_scalar_seconds: float | None = None,
    measured_projection_seconds: float | None = None,
) -> ExactRepairAccounting:
    """Account exact scalar and exact full-down repair without cache fiction."""

    dx = _positive_int("input_width", input_width)
    da = _positive_int("output_width", output_width)
    selected = _positive_int("selected_experts", selected_experts)
    competitors = _positive_int("competitor_count", competitor_count)
    bits = _positive_int("residual_symbol_bits", residual_symbol_bits)
    block = _positive_int("q8_block_width", q8_block_width)
    block_bytes = _positive_int("q8_block_bytes", q8_block_bytes)
    scale_bytes = _nonnegative_int(
        "residual_scale_bytes_per_block", residual_scale_bytes_per_block
    )
    if dx % block:
        raise ValueError("input_width must be divisible by q8_block_width")
    residual_payload = packed_bytes(dx * da, bits)
    residual_scale_bytes = da * (dx // block) * scale_bytes
    residual_each = residual_payload + residual_scale_bytes
    q8_each = da * (dx // block) * block_bytes
    # One R@x projection plus one a-dot for each competitor.  This exposes
    # that exact directional repair typically reads the whole matrix.
    scalar_macs_each = da * dx + competitors * da
    projection_macs_each = da * dx
    if physical_nvme_bytes is not None:
        _nonnegative_int("physical_nvme_bytes", physical_nvme_bytes)
    for name, seconds in (
        ("measured_scalar_seconds", measured_scalar_seconds),
        ("measured_projection_seconds", measured_projection_seconds),
    ):
        if seconds is not None and (not math.isfinite(seconds) or seconds < 0.0):
            raise ValueError(f"{name} must be finite and nonnegative")
    return ExactRepairAccounting(
        input_width=dx,
        output_width=da,
        selected_experts=selected,
        competitor_count=competitors,
        six_bit_residual_bytes_per_expert=residual_each,
        q8_bytes_per_expert=q8_each,
        six_bit_residual_bytes_per_token=selected * residual_each,
        q8_bytes_per_token=selected * q8_each,
        exact_scalar_macs_per_token=selected * scalar_macs_each,
        exact_projection_macs_per_token=selected * projection_macs_each,
        exact_scalar_result_bytes=selected * competitors * 8,
        exact_projection_result_bytes=selected * da * 4,
        physical_nvme_bytes=physical_nvme_bytes,
        measured_scalar_seconds=measured_scalar_seconds,
        measured_projection_seconds=measured_projection_seconds,
    )


@dataclass(frozen=True)
class RankBandAccounting:
    width: int
    output_width: int
    rank: int
    experts: int
    selected_experts: int
    basis_bytes: int
    coefficient_bytes_all_experts: int
    coefficient_scale_bytes: int
    radius_bytes: int
    header_bytes: int
    padding_bytes: int
    static_bytes: int
    streamed_bytes_per_token: int
    macs_per_token: int

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def account_rank_band(
    *,
    rank: int,
    width: int = DEFAULT_INPUT_WIDTH,
    output_width: int = DEFAULT_OUTPUT_WIDTH,
    experts: int = DEFAULT_EXPERTS,
    selected_experts: int = DEFAULT_SELECTED_EXPERTS,
    basis_precision: str = "float32",
    coefficient_precision: str = "int16_row_scaled",
    radius_precision: str = "float32",
    header_bytes: int = 128,
    alignment: int = DEFAULT_ALIGNMENT,
) -> RankBandAccounting:
    """Comparable packed cost for a layer-shared right rank band."""

    r = _nonnegative_int("rank", rank)
    dx = _positive_int("width", width)
    da = _positive_int("output_width", output_width)
    expert_count = _positive_int("experts", experts)
    selected = _positive_int("selected_experts", selected_experts)
    arrays = (
        ArrayEncoding(
            "basis",
            (dx, r),
            basis_precision,
            dx if uses_row_scales(basis_precision) else 0,
            category="shared",
        ),
        ArrayEncoding(
            "coefficients",
            (expert_count, da, r),
            coefficient_precision,
            expert_count * da
            if uses_row_scales(coefficient_precision)
            else 0,
            category="expert",
        ),
        ArrayEncoding(
            "radii",
            (expert_count, da),
            radius_precision,
            category="expert",
        ),
    )
    layout = build_storage_layout(
        arrays,
        fixed_components=(("header", header_bytes, "shared"),),
        alignment=alignment,
    )
    basis_component = layout.component("basis")
    coefficient_component = layout.component("coefficients")
    radii_component = layout.component("radii")
    per_expert = align_up(
        math.ceil(layout.category_bytes("expert") / expert_count),
        alignment,
    )
    return RankBandAccounting(
        width=dx,
        output_width=da,
        rank=r,
        experts=expert_count,
        selected_experts=selected,
        basis_bytes=basis_component.payload_bytes,
        coefficient_bytes_all_experts=(
            coefficient_component.payload_bytes
            - coefficient_component.scale_bytes
        ),
        coefficient_scale_bytes=coefficient_component.scale_bytes,
        radius_bytes=radii_component.payload_bytes,
        header_bytes=_nonnegative_int("header_bytes", header_bytes),
        padding_bytes=(
            layout.inter_component_padding_bytes + layout.final_padding_bytes
        ),
        static_bytes=layout.total_bytes,
        streamed_bytes_per_token=selected * per_expert,
        macs_per_token=selected * (dx * r + da * r),
    )


__all__ = [
    "ArrayEncoding",
    "ExactRepairAccounting",
    "RankBandAccounting",
    "ResidencyScenario",
    "SharedAffineCoreAccounting",
    "StorageComponent",
    "StorageLayout",
    "account_exact_repairs",
    "account_rank_band",
    "account_shared_affine_core",
    "align_up",
    "build_storage_layout",
    "packed_bytes",
    "precision_bits",
    "uses_row_scales",
]
