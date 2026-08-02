"""Exact integer accounting for dynamic-adjoint bases and ``R.T @ B`` data.

This module plans storage; it does not build a database.  Payload, per-record
metadata, alignment padding, and per-token traffic are separate so that no
component can disappear through implicit rounding.  The default model byte
count is the authenticated GGUF size recorded by this experiment, but callers
should pass the value from provenance when producing a scientific report.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .adjoint_bases import CONTROLLED_EVIDENCE, SUPPORTED_RANKS, validate_supported_rank
from .expert_basis_database import ModelGeometry, PROJECTIONS


AUTHENTICATED_Q8_MODEL_BYTES = 36_903_140_320
DEFAULT_BUDGET_MULTIPLIERS = (1, 3, 10, 30)


def _integer(name: str, value: int, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def align_up(value: int, alignment: int) -> int:
    checked_value = _integer("value", value)
    checked_alignment = _integer("alignment", alignment, minimum=1)
    return ((checked_value + checked_alignment - 1) // checked_alignment) * checked_alignment


@dataclass(frozen=True)
class RecordLayout:
    header_bytes: int = 64
    checksum_bytes: int = 32
    index_bytes: int = 16
    alignment: int = 4096

    def validate(self) -> None:
        _integer("header_bytes", self.header_bytes)
        _integer("checksum_bytes", self.checksum_bytes)
        _integer("index_bytes", self.index_bytes)
        _integer("alignment", self.alignment, minimum=1)

    @property
    def metadata_per_record(self) -> int:
        self.validate()
        return self.header_bytes + self.checksum_bytes + self.index_bytes


@dataclass(frozen=True)
class StorageComponent:
    name: str
    record_count: int
    payload_per_record: int
    header_bytes: int
    checksum_bytes: int
    index_bytes: int
    alignment: int
    payload_bytes: int
    metadata_bytes: int
    padding_bytes: int
    logical_bytes: int
    allocated_bytes: int

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("storage component name cannot be empty")
        for name in (
            "record_count",
            "payload_per_record",
            "header_bytes",
            "checksum_bytes",
            "index_bytes",
            "payload_bytes",
            "metadata_bytes",
            "padding_bytes",
            "logical_bytes",
            "allocated_bytes",
        ):
            _integer(name, getattr(self, name))
        _integer("alignment", self.alignment, minimum=1)
        metadata_per_record = self.header_bytes + self.checksum_bytes + self.index_bytes
        exact_payload = self.record_count * self.payload_per_record
        exact_metadata = self.record_count * metadata_per_record
        exact_logical = exact_payload + exact_metadata
        exact_allocated = self.record_count * align_up(
            self.payload_per_record + metadata_per_record, self.alignment
        )
        exact_padding = exact_allocated - exact_logical
        observed = (
            self.payload_bytes,
            self.metadata_bytes,
            self.padding_bytes,
            self.logical_bytes,
            self.allocated_bytes,
        )
        expected = (
            exact_payload,
            exact_metadata,
            exact_padding,
            exact_logical,
            exact_allocated,
        )
        if observed != expected:
            raise ValueError(
                f"storage component {self.name!r} is under- or mis-accounted: "
                f"observed={observed}, exact={expected}"
            )


def storage_component(
    name: str, record_count: int, payload_per_record: int, layout: RecordLayout
) -> StorageComponent:
    layout.validate()
    count = _integer("record_count", record_count)
    payload = _integer("payload_per_record", payload_per_record)
    payload_bytes = count * payload
    metadata_bytes = count * layout.metadata_per_record
    logical_bytes = payload_bytes + metadata_bytes
    allocated_bytes = count * align_up(payload + layout.metadata_per_record, layout.alignment)
    return StorageComponent(
        name=name,
        record_count=count,
        payload_per_record=payload,
        header_bytes=layout.header_bytes,
        checksum_bytes=layout.checksum_bytes,
        index_bytes=layout.index_bytes,
        alignment=layout.alignment,
        payload_bytes=payload_bytes,
        metadata_bytes=metadata_bytes,
        padding_bytes=allocated_bytes - logical_bytes,
        logical_bytes=logical_bytes,
        allocated_bytes=allocated_bytes,
    )


@dataclass(frozen=True)
class StaticStorageAccount:
    rank: int
    folded_scalar_bytes: int
    basis_scalar_bytes: int
    components: tuple[StorageComponent, ...]
    logical_bytes: int
    allocated_bytes: int
    evidence: str = CONTROLLED_EVIDENCE

    def __post_init__(self) -> None:
        validate_supported_rank(self.rank)
        _integer("folded_scalar_bytes", self.folded_scalar_bytes, minimum=1)
        _integer("basis_scalar_bytes", self.basis_scalar_bytes, minimum=1)
        if len(self.components) != 2 * len(PROJECTIONS):
            raise ValueError("static account must contain basis and R.T @ B for every projection")
        names = tuple(component.name for component in self.components)
        if len(set(names)) != len(names):
            raise ValueError("static component names must be unique")
        exact_logical = sum(component.logical_bytes for component in self.components)
        exact_allocated = sum(component.allocated_bytes for component in self.components)
        if self.logical_bytes != exact_logical or self.allocated_bytes != exact_allocated:
            raise ValueError("static total is under- or mis-accounted")


def static_storage_account(
    rank: int,
    *,
    geometry: ModelGeometry = ModelGeometry(),
    folded_scalar_bytes: int = 2,
    basis_scalar_bytes: int = 4,
    layout: RecordLayout = RecordLayout(),
) -> StaticStorageAccount:
    checked_rank = validate_supported_rank(rank)
    geometry.validate()
    folded_bytes = _integer("folded_scalar_bytes", folded_scalar_bytes, minimum=1)
    basis_bytes = _integer("basis_scalar_bytes", basis_scalar_bytes, minimum=1)
    components: list[StorageComponent] = []
    for projection in PROJECTIONS:
        folded_payload = geometry.input_width(projection) * checked_rank * folded_bytes
        components.append(
            storage_component(
                f"rtb_{projection}",
                geometry.layers * geometry.experts_per_layer,
                folded_payload,
                layout,
            )
        )
        basis_payload = geometry.output_width(projection) * checked_rank * basis_bytes
        components.append(
            storage_component(
                f"basis_{projection}", geometry.layers, basis_payload, layout
            )
        )
    return StaticStorageAccount(
        rank=checked_rank,
        folded_scalar_bytes=folded_bytes,
        basis_scalar_bytes=basis_bytes,
        components=tuple(components),
        logical_bytes=sum(component.logical_bytes for component in components),
        allocated_bytes=sum(component.allocated_bytes for component in components),
    )


@dataclass(frozen=True)
class StorageBudget:
    multiplier: int
    budget_bytes: int
    required_bytes: int
    headroom_bytes: int
    fits: bool

    def __post_init__(self) -> None:
        _integer("multiplier", self.multiplier, minimum=1)
        _integer("budget_bytes", self.budget_bytes, minimum=1)
        _integer("required_bytes", self.required_bytes)
        if self.headroom_bytes != self.budget_bytes - self.required_bytes:
            raise ValueError("budget headroom is mis-accounted")
        if self.fits is not (self.required_bytes <= self.budget_bytes):
            raise ValueError("budget fit flag is inconsistent")


def storage_budgets(
    account: StaticStorageAccount,
    *,
    model_bytes: int = AUTHENTICATED_Q8_MODEL_BYTES,
    multipliers: Iterable[int] = DEFAULT_BUDGET_MULTIPLIERS,
) -> tuple[StorageBudget, ...]:
    checked_model_bytes = _integer("model_bytes", model_bytes, minimum=1)
    result: list[StorageBudget] = []
    seen: set[int] = set()
    for multiplier in multipliers:
        checked = _integer("budget multiplier", multiplier, minimum=1)
        if checked in seen:
            raise ValueError("budget multipliers must be unique")
        seen.add(checked)
        budget = checked_model_bytes * checked
        required = account.allocated_bytes
        result.append(
            StorageBudget(
                multiplier=checked,
                budget_bytes=budget,
                required_bytes=required,
                headroom_bytes=budget - required,
                fits=required <= budget,
            )
        )
    if not result:
        raise ValueError("at least one storage budget is required")
    return tuple(result)


@dataclass(frozen=True)
class RuntimeTrafficAccount:
    rank: int
    suffix_layers: int
    selected_experts: int
    competitor_count: int
    folded_fetch_repetitions: int
    folded_components: tuple[StorageComponent, ...]
    coefficient_bytes: int
    residual_norm_bytes: int
    routing_bytes: int
    token_index_bytes: int
    margin_bytes: int
    logical_bytes: int
    transferred_bytes: int
    evidence: str = CONTROLLED_EVIDENCE

    def __post_init__(self) -> None:
        validate_supported_rank(self.rank)
        for name in (
            "suffix_layers",
            "selected_experts",
            "competitor_count",
            "folded_fetch_repetitions",
        ):
            _integer(name, getattr(self, name), minimum=1)
        for name in (
            "coefficient_bytes",
            "residual_norm_bytes",
            "routing_bytes",
            "token_index_bytes",
            "margin_bytes",
            "logical_bytes",
            "transferred_bytes",
        ):
            _integer(name, getattr(self, name))
        auxiliary = (
            self.coefficient_bytes
            + self.residual_norm_bytes
            + self.routing_bytes
            + self.token_index_bytes
            + self.margin_bytes
        )
        exact_logical = sum(item.logical_bytes for item in self.folded_components) + auxiliary
        exact_transferred = sum(item.allocated_bytes for item in self.folded_components) + auxiliary
        if self.logical_bytes != exact_logical or self.transferred_bytes != exact_transferred:
            raise ValueError("runtime traffic is under- or mis-accounted")
        if self.transferred_bytes < self.logical_bytes:
            raise ValueError("aligned transfer bytes cannot be less than logical bytes")


def runtime_traffic_account(
    rank: int,
    *,
    suffix_layers: int = 2,
    selected_experts: int = 8,
    competitor_count: int = 1,
    projections: Iterable[str] = PROJECTIONS,
    folded_fetch_repetitions: int = 1,
    geometry: ModelGeometry = ModelGeometry(),
    folded_scalar_bytes: int = 2,
    coefficient_scalar_bytes: int = 4,
    residual_norm_scalar_bytes: int = 4,
    expert_index_bytes: int = 2,
    routing_weight_bytes: int = 4,
    token_index_bytes: int = 4,
    margin_scalar_bytes: int = 4,
    layout: RecordLayout = RecordLayout(),
) -> RuntimeTrafficAccount:
    """Account one token's declared dynamic-adjoint traffic.

    ``folded_fetch_repetitions=1`` means each selected expert record is fetched
    once and reused across all declared competitors.  Callers must increase it
    when their cache/execution plan cannot provide that reuse.
    """

    checked_rank = validate_supported_rank(rank)
    geometry.validate()
    layers = _integer("suffix_layers", suffix_layers, minimum=1)
    experts = _integer("selected_experts", selected_experts, minimum=1)
    competitors = _integer("competitor_count", competitor_count, minimum=1)
    repetitions = _integer(
        "folded_fetch_repetitions", folded_fetch_repetitions, minimum=1
    )
    if layers > geometry.layers:
        raise ValueError("suffix_layers exceeds model layers")
    if experts > geometry.experts_per_layer:
        raise ValueError("selected_experts exceeds experts per layer")
    selected = tuple(projections)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("projections must be nonempty and unique")
    if any(projection not in PROJECTIONS for projection in selected):
        raise ValueError("runtime projection is unknown")
    scalar_sizes = {
        "folded_scalar_bytes": folded_scalar_bytes,
        "coefficient_scalar_bytes": coefficient_scalar_bytes,
        "residual_norm_scalar_bytes": residual_norm_scalar_bytes,
        "expert_index_bytes": expert_index_bytes,
        "routing_weight_bytes": routing_weight_bytes,
        "token_index_bytes": token_index_bytes,
        "margin_scalar_bytes": margin_scalar_bytes,
    }
    scalar_sizes = {
        name: _integer(name, value, minimum=1) for name, value in scalar_sizes.items()
    }
    fetch_count = layers * experts * repetitions
    folded_components = tuple(
        storage_component(
            f"runtime_rtb_{projection}",
            fetch_count,
            geometry.input_width(projection)
            * checked_rank
            * scalar_sizes["folded_scalar_bytes"],
            layout,
        )
        for projection in selected
    )
    coefficient_bytes = (
        layers
        * len(selected)
        * competitors
        * checked_rank
        * scalar_sizes["coefficient_scalar_bytes"]
    )
    residual_norm_bytes = (
        layers
        * len(selected)
        * competitors
        * scalar_sizes["residual_norm_scalar_bytes"]
    )
    routing_bytes = (
        layers
        * experts
        * (scalar_sizes["expert_index_bytes"] + scalar_sizes["routing_weight_bytes"])
    )
    token_bytes = (1 + competitors) * scalar_sizes["token_index_bytes"]
    margin_bytes = competitors * scalar_sizes["margin_scalar_bytes"]
    auxiliary = (
        coefficient_bytes
        + residual_norm_bytes
        + routing_bytes
        + token_bytes
        + margin_bytes
    )
    logical = sum(item.logical_bytes for item in folded_components) + auxiliary
    transferred = sum(item.allocated_bytes for item in folded_components) + auxiliary
    return RuntimeTrafficAccount(
        rank=checked_rank,
        suffix_layers=layers,
        selected_experts=experts,
        competitor_count=competitors,
        folded_fetch_repetitions=repetitions,
        folded_components=folded_components,
        coefficient_bytes=coefficient_bytes,
        residual_norm_bytes=residual_norm_bytes,
        routing_bytes=routing_bytes,
        token_index_bytes=token_bytes,
        margin_bytes=margin_bytes,
        logical_bytes=logical,
        transferred_bytes=transferred,
    )


def supported_rank_inventory(
    *,
    geometry: ModelGeometry = ModelGeometry(),
    folded_scalar_bytes: int = 2,
    basis_scalar_bytes: int = 4,
    layout: RecordLayout = RecordLayout(),
) -> tuple[StaticStorageAccount, ...]:
    return tuple(
        static_storage_account(
            rank,
            geometry=geometry,
            folded_scalar_bytes=folded_scalar_bytes,
            basis_scalar_bytes=basis_scalar_bytes,
            layout=layout,
        )
        for rank in SUPPORTED_RANKS
    )


__all__ = [
    "AUTHENTICATED_Q8_MODEL_BYTES",
    "DEFAULT_BUDGET_MULTIPLIERS",
    "RecordLayout",
    "RuntimeTrafficAccount",
    "StaticStorageAccount",
    "StorageBudget",
    "StorageComponent",
    "align_up",
    "runtime_traffic_account",
    "static_storage_account",
    "storage_budgets",
    "storage_component",
    "supported_rank_inventory",
]
