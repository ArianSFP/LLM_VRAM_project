"""Exact, assumption-explicit storage and proof-I/O accounting.

All byte and operation counts are integer formulas.  Throughput and runtime
locality are caller-supplied assumptions; this module never substitutes an
unmeasured device rate or empirical cache hit.  Binary units use powers of two.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Iterable, Mapping


DEFAULT_EXPERT_COUNT = 256
DEFAULT_VOCABULARY_ROWS = 248_320
DEFAULT_DUAL_WIDTH = 512
DEFAULT_RESIDUAL_WIDTH = 2_048
DEFAULT_DIRECT_D_K = (2, 8, 32, 64, 128)
DEFAULT_PAGE_SIZE = 4_096
DEFAULT_EXTENT_SIZE = 65_536


def ceil_div(numerator: int, denominator: int) -> int:
    numerator = int(numerator)
    denominator = int(denominator)
    if numerator < 0 or denominator <= 0:
        raise ValueError("ceil_div requires nonnegative numerator and positive divisor")
    return (numerator + denominator - 1) // denominator


def align_up(value: int, alignment: int) -> int:
    value = int(value)
    alignment = int(alignment)
    if value < 0 or alignment <= 0:
        raise ValueError("alignment requires nonnegative value and positive boundary")
    return ceil_div(value, alignment) * alignment


def _nonnegative_integer(value: int, *, name: str) -> int:
    result = int(value)
    if result < 0 or isinstance(value, bool):
        raise ValueError(f"{name} must be a nonnegative integer")
    return result


@dataclass(frozen=True)
class MetadataLayout:
    """Per-record metadata bytes, split into reportable database categories."""

    scales: int = 0
    interval_radii: int = 0
    block_norms: int = 0
    indices: int = 0
    route_tables: int = 0
    candidate_tables: int = 0
    competitor_tables: int = 0
    atlas_indices: int = 0
    tree_indices: int = 0
    checksums: int = 0
    other: int = 0

    def __post_init__(self) -> None:
        for field in fields(self):
            object.__setattr__(
                self,
                field.name,
                _nonnegative_integer(getattr(self, field.name), name=field.name),
            )

    @property
    def total(self) -> int:
        return sum(int(getattr(self, field.name)) for field in fields(self))

    def plus(self, **increments: int) -> "MetadataLayout":
        unknown = set(increments) - {field.name for field in fields(self)}
        if unknown:
            raise ValueError(f"unknown metadata categories: {sorted(unknown)}")
        changes = {
            name: int(getattr(self, name)) + _nonnegative_integer(value, name=name)
            for name, value in increments.items()
        }
        return replace(self, **changes)

    def totals_for_records(self, record_count: int) -> dict[str, int]:
        count = _nonnegative_integer(record_count, name="record_count")
        return {
            field.name: int(getattr(self, field.name)) * count
            for field in fields(self)
        }


@dataclass(frozen=True)
class PageLayout:
    """Static layout assumptions used by one projection."""

    record_alignment: int = 1
    file_header_bytes: int = 0
    records_per_file: int | None = None
    page_size: int = DEFAULT_PAGE_SIZE
    extent_size: int = DEFAULT_EXTENT_SIZE

    def __post_init__(self) -> None:
        alignment = int(self.record_alignment)
        header = _nonnegative_integer(
            self.file_header_bytes, name="file_header_bytes"
        )
        page = int(self.page_size)
        extent = int(self.extent_size)
        if alignment <= 0 or page <= 0 or extent <= 0:
            raise ValueError("alignment, page size, and extent size must be positive")
        if page % alignment and alignment % page:
            # Non-dividing layouts are legal, but require an explicit choice to
            # avoid accidental use of a malformed alignment constant.
            raise ValueError("record alignment and page size must divide one another")
        if extent % page:
            raise ValueError("extent_size must be a multiple of page_size")
        records = self.records_per_file
        if records is not None and (
            isinstance(records, bool) or int(records) <= 0
        ):
            raise ValueError("records_per_file must be positive or None")
        object.__setattr__(self, "record_alignment", alignment)
        object.__setattr__(self, "file_header_bytes", header)
        object.__setattr__(
            self, "records_per_file", None if records is None else int(records)
        )
        object.__setattr__(self, "page_size", page)
        object.__setattr__(self, "extent_size", extent)


@dataclass(frozen=True)
class RecordProjectionSpec:
    """Exact record geometry and construction work for one database variant."""

    name: str
    record_count: int
    values_per_record: int
    bits_per_value: int
    metadata: MetadataLayout
    build_macs_per_record: int
    layout: PageLayout
    build_operation_note: str

    def __post_init__(self) -> None:
        if not str(self.name):
            raise ValueError("projection name must be nonempty")
        record_count = _nonnegative_integer(
            self.record_count, name="record_count"
        )
        values = _nonnegative_integer(
            self.values_per_record, name="values_per_record"
        )
        bits = int(self.bits_per_value)
        macs = _nonnegative_integer(
            self.build_macs_per_record, name="build_macs_per_record"
        )
        if record_count == 0 or values == 0 or bits <= 0:
            raise ValueError("record count, values per record, and bits must be positive")
        if not str(self.build_operation_note):
            raise ValueError("build_operation_note must state the counted work")
        object.__setattr__(self, "name", str(self.name))
        object.__setattr__(self, "record_count", record_count)
        object.__setattr__(self, "values_per_record", values)
        object.__setattr__(self, "bits_per_value", bits)
        object.__setattr__(self, "build_macs_per_record", macs)
        object.__setattr__(
            self, "build_operation_note", str(self.build_operation_note)
        )


def _decimal_fraction(value: Fraction, digits: int = 12) -> str:
    with localcontext() as context:
        context.prec = max(20, int(digits) + 8)
        decimal = Decimal(value.numerator) / Decimal(value.denominator)
        return format(decimal, f".{int(digits)}g")


@dataclass(frozen=True)
class StorageProjection:
    """Materialized exact counts derived from :class:`RecordProjectionSpec`."""

    spec: RecordProjectionSpec

    @property
    def values_stored(self) -> int:
        return self.spec.record_count * self.spec.values_per_record

    @property
    def value_payload_bits(self) -> int:
        return self.values_stored * self.spec.bits_per_value

    @property
    def ideal_value_bytes(self) -> int:
        return ceil_div(self.value_payload_bits, 8)

    @property
    def value_bytes_per_record(self) -> int:
        return ceil_div(
            self.spec.values_per_record * self.spec.bits_per_value, 8
        )

    @property
    def stored_value_bytes(self) -> int:
        return self.spec.record_count * self.value_bytes_per_record

    @property
    def row_bitpacking_padding_bytes(self) -> int:
        return self.stored_value_bytes - self.ideal_value_bytes

    @property
    def metadata_bytes(self) -> int:
        return self.spec.record_count * self.spec.metadata.total

    @property
    def record_payload_bytes(self) -> int:
        return self.value_bytes_per_record + self.spec.metadata.total

    @property
    def aligned_record_bytes(self) -> int:
        return align_up(
            self.record_payload_bytes, self.spec.layout.record_alignment
        )

    @property
    def file_count(self) -> int:
        records_per_file = self.spec.layout.records_per_file
        if records_per_file is None:
            return 1
        return ceil_div(self.spec.record_count, records_per_file)

    @property
    def aligned_file_header_bytes(self) -> int:
        return align_up(
            self.spec.layout.file_header_bytes,
            self.spec.layout.record_alignment,
        )

    @property
    def raw_bytes(self) -> int:
        """Bytes before record/header alignment, including declared metadata."""

        return (
            self.stored_value_bytes
            + self.metadata_bytes
            + self.file_count * self.spec.layout.file_header_bytes
        )

    @property
    def record_alignment_padding_bytes(self) -> int:
        return (
            self.aligned_record_bytes - self.record_payload_bytes
        ) * self.spec.record_count

    @property
    def header_alignment_padding_bytes(self) -> int:
        return (
            self.aligned_file_header_bytes
            - self.spec.layout.file_header_bytes
        ) * self.file_count

    @property
    def alignment_padding_bytes(self) -> int:
        return (
            self.record_alignment_padding_bytes
            + self.header_alignment_padding_bytes
        )

    @property
    def total_bytes(self) -> int:
        return (
            self.spec.record_count * self.aligned_record_bytes
            + self.file_count * self.aligned_file_header_bytes
        )

    @property
    def gib(self) -> Fraction:
        return Fraction(self.total_bytes, 1 << 30)

    @property
    def tib(self) -> Fraction:
        return Fraction(self.total_bytes, 1 << 40)

    @property
    def build_macs(self) -> int:
        return self.spec.record_count * self.spec.build_macs_per_record

    @property
    def build_flops_two_per_mac(self) -> int:
        return 2 * self.build_macs

    @property
    def pages_static(self) -> int:
        return ceil_div(self.total_bytes, self.spec.layout.page_size)

    @property
    def extents_static(self) -> int:
        return ceil_div(self.total_bytes, self.spec.layout.extent_size)

    @property
    def formula(self) -> str:
        return (
            "records*align_up(ceil(values_per_record*bits_per_value/8)"
            "+metadata_bytes_per_record,record_alignment)"
            "+files*align_up(file_header_bytes,record_alignment)"
        )

    def sequential_write_estimate(
        self, throughput_bytes_per_second: int | Fraction
    ) -> "SequentialWriteEstimate":
        return SequentialWriteEstimate.create(
            self.total_bytes, throughput_bytes_per_second
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.spec.name,
            "record_count": self.spec.record_count,
            "values_per_record": self.spec.values_per_record,
            "values_stored": self.values_stored,
            "bits_per_value": self.spec.bits_per_value,
            "value_payload_bits": self.value_payload_bits,
            "ideal_value_bytes": self.ideal_value_bytes,
            "stored_value_bytes": self.stored_value_bytes,
            "row_bitpacking_padding_bytes": self.row_bitpacking_padding_bytes,
            "metadata_bytes": self.metadata_bytes,
            "metadata_breakdown_bytes": self.spec.metadata.totals_for_records(
                self.spec.record_count
            ),
            "raw_bytes": self.raw_bytes,
            "record_alignment": self.spec.layout.record_alignment,
            "alignment_padding_bytes": self.alignment_padding_bytes,
            "total_bytes": self.total_bytes,
            "gib_exact": f"{self.gib.numerator}/{self.gib.denominator}",
            "gib_decimal": _decimal_fraction(self.gib),
            "tib_exact": f"{self.tib.numerator}/{self.tib.denominator}",
            "tib_decimal": _decimal_fraction(self.tib),
            "file_count": self.file_count,
            "records_per_file": self.spec.layout.records_per_file,
            "page_size": self.spec.layout.page_size,
            "extent_size": self.spec.layout.extent_size,
            "pages_static": self.pages_static,
            "extents_static": self.extents_static,
            "build_macs": self.build_macs,
            "build_flops_two_per_mac": self.build_flops_two_per_mac,
            "build_operation_note": self.spec.build_operation_note,
            "formula": self.formula,
        }


@dataclass(frozen=True)
class SequentialWriteEstimate:
    """Exact duration at one explicitly supplied sequential-write rate."""

    bytes_to_write: int
    throughput_bytes_per_second: Fraction
    seconds: Fraction

    @classmethod
    def create(
        cls,
        bytes_to_write: int,
        throughput_bytes_per_second: int | Fraction,
    ) -> "SequentialWriteEstimate":
        byte_count = _nonnegative_integer(bytes_to_write, name="bytes_to_write")
        throughput = Fraction(throughput_bytes_per_second)
        if throughput <= 0:
            raise ValueError("throughput must be strictly positive")
        return cls(byte_count, throughput, Fraction(byte_count, 1) / throughput)

    @property
    def formula(self) -> str:
        return "bytes_to_write/throughput_bytes_per_second"


@dataclass(frozen=True)
class RuntimeReadEstimate:
    """Page/extent traffic for caller-declared random-read locality."""

    records_read: int
    locality_group_records: int
    logical_bytes: int
    data_pages: int
    index_pages: int
    pages_read: int
    data_extents: int
    index_extents: int
    extents_read: int
    physical_page_bytes: int
    physical_extent_bytes: int


def estimate_random_reads(
    projection: StorageProjection,
    *,
    records_read: int,
    locality_group_records: int = 1,
    index_pages: int = 0,
    index_extents: int = 0,
) -> RuntimeReadEstimate:
    """Project pages/token without assuming cache hits or observed I/O."""

    records = _nonnegative_integer(records_read, name="records_read")
    locality = int(locality_group_records)
    if locality <= 0:
        raise ValueError("locality_group_records must be positive")
    index_page_count = _nonnegative_integer(index_pages, name="index_pages")
    index_extent_count = _nonnegative_integer(index_extents, name="index_extents")
    full_groups, remainder = divmod(records, locality)
    group_bytes = locality * projection.aligned_record_bytes
    data_pages = full_groups * ceil_div(
        group_bytes, projection.spec.layout.page_size
    )
    data_extents = full_groups * ceil_div(
        group_bytes, projection.spec.layout.extent_size
    )
    if remainder:
        remainder_bytes = remainder * projection.aligned_record_bytes
        data_pages += ceil_div(
            remainder_bytes, projection.spec.layout.page_size
        )
        data_extents += ceil_div(
            remainder_bytes, projection.spec.layout.extent_size
        )
    pages = data_pages + index_page_count
    extents = data_extents + index_extent_count
    return RuntimeReadEstimate(
        records,
        locality,
        records * projection.record_payload_bytes,
        data_pages,
        index_page_count,
        pages,
        data_extents,
        index_extent_count,
        extents,
        pages * projection.spec.layout.page_size,
        extents * projection.spec.layout.extent_size,
    )


def _projection(
    *,
    name: str,
    record_count: int,
    values_per_record: int,
    bits_per_value: int,
    metadata: MetadataLayout,
    build_macs_per_record: int,
    layout: PageLayout,
    build_operation_note: str,
) -> StorageProjection:
    return StorageProjection(
        RecordProjectionSpec(
            name,
            record_count,
            values_per_record,
            bits_per_value,
            metadata,
            build_macs_per_record,
            layout,
            build_operation_note,
        )
    )


def project_complete_t(
    *,
    bits_per_value: int,
    metadata: MetadataLayout = MetadataLayout(),
    layout: PageLayout = PageLayout(),
    expert_count: int = DEFAULT_EXPERT_COUNT,
    vocabulary_rows: int = DEFAULT_VOCABULARY_ROWS,
    dual_width: int = DEFAULT_DUAL_WIDTH,
    residual_width: int = DEFAULT_RESIDUAL_WIDTH,
) -> StorageProjection:
    """Project all ``T[e,j]`` rows for the complete final-layer geometry."""

    experts = _nonnegative_integer(expert_count, name="expert_count")
    vocabulary = _nonnegative_integer(vocabulary_rows, name="vocabulary_rows")
    width = _nonnegative_integer(dual_width, name="dual_width")
    source = _nonnegative_integer(residual_width, name="residual_width")
    return _projection(
        name="complete_T",
        record_count=experts * vocabulary,
        values_per_record=width,
        bits_per_value=bits_per_value,
        metadata=metadata,
        build_macs_per_record=width * source,
        layout=layout,
        build_operation_note="R.T@g: dual_width*residual_width MACs per T row",
    )


def project_complete_direct_d(
    *,
    competitors_per_candidate: int,
    bits_per_value: int,
    metadata: MetadataLayout = MetadataLayout(),
    layout: PageLayout = PageLayout(),
    expert_count: int = DEFAULT_EXPERT_COUNT,
    candidate_count: int = DEFAULT_VOCABULARY_ROWS,
    dual_width: int = DEFAULT_DUAL_WIDTH,
    residual_width: int = DEFAULT_RESIDUAL_WIDTH,
) -> StorageProjection:
    """Project direct-D rows for every candidate and a fixed competitor K."""

    k = _nonnegative_integer(
        competitors_per_candidate, name="competitors_per_candidate"
    )
    experts = _nonnegative_integer(expert_count, name="expert_count")
    candidates = _nonnegative_integer(candidate_count, name="candidate_count")
    width = _nonnegative_integer(dual_width, name="dual_width")
    source = _nonnegative_integer(residual_width, name="residual_width")
    if k == 0:
        raise ValueError("competitors_per_candidate must be positive")
    return _projection(
        name=f"complete_direct_D_K{k}",
        record_count=experts * candidates * k,
        values_per_record=width,
        bits_per_value=bits_per_value,
        metadata=metadata,
        build_macs_per_record=width * source,
        layout=layout,
        build_operation_note=(
            "R.T@(g_candidate-g_competitor): "
            "dual_width*residual_width MACs per direct-D row"
        ),
    )


def project_direct_d_family(
    *,
    bits_per_value: int,
    competitor_counts: Iterable[int] = DEFAULT_DIRECT_D_K,
    metadata: MetadataLayout = MetadataLayout(),
    layout: PageLayout = PageLayout(),
    expert_count: int = DEFAULT_EXPERT_COUNT,
    candidate_count: int = DEFAULT_VOCABULARY_ROWS,
    dual_width: int = DEFAULT_DUAL_WIDTH,
    residual_width: int = DEFAULT_RESIDUAL_WIDTH,
) -> dict[int, StorageProjection]:
    results: dict[int, StorageProjection] = {}
    for value in competitor_counts:
        k = int(value)
        if k in results:
            raise ValueError("competitor_counts contains a duplicate")
        results[k] = project_complete_direct_d(
            competitors_per_candidate=k,
            bits_per_value=bits_per_value,
            metadata=metadata,
            layout=layout,
            expert_count=expert_count,
            candidate_count=candidate_count,
            dual_width=dual_width,
            residual_width=residual_width,
        )
    return results


def project_scalar_tables(
    *,
    dual_row_count: int,
    block_size: int,
    codebook_size: int,
    residual_stages: int,
    bits_per_scalar: int,
    dual_width: int = DEFAULT_DUAL_WIDTH,
    metadata: MetadataLayout = MetadataLayout(),
    layout: PageLayout = PageLayout(),
) -> StorageProjection:
    """Project per-dual-row, per-codeword signed scalar lookup tables."""

    rows = _nonnegative_integer(dual_row_count, name="dual_row_count")
    width = _nonnegative_integer(dual_width, name="dual_width")
    block = _nonnegative_integer(block_size, name="block_size")
    codewords = _nonnegative_integer(codebook_size, name="codebook_size")
    stages = _nonnegative_integer(residual_stages, name="residual_stages")
    if not rows or not width or not block or width % block or not codewords or not stages:
        raise ValueError("scalar table geometry must be positive and divisible")
    block_count = width // block
    scalar_count = stages * block_count * codewords
    return _projection(
        name=(
            f"scalar_tables_b{block}_k{codewords}_stages{stages}"
        ),
        record_count=rows,
        values_per_record=scalar_count,
        bits_per_value=bits_per_scalar,
        metadata=metadata,
        build_macs_per_record=scalar_count * block,
        layout=layout,
        build_operation_note=(
            "one block_size MAC dot for every "
            "stage*block*codeword scalar"
        ),
    )


def project_proof_atlas(
    *,
    cell_count: int,
    query_dimension: int,
    query_block_size: int,
    competitors_per_cell: int,
    bits_per_stored_float: int,
    route_signature_bytes: int,
    atlas_index_bytes: int,
    checksum_bytes: int,
    token_id_bytes: int = 4,
    proof_scalars_per_competitor: int = 4,
    extra_metadata: MetadataLayout = MetadataLayout(),
    layout: PageLayout = PageLayout(),
) -> StorageProjection:
    """Project block-L2 atlas cells with explicit route/index/checksum bytes."""

    cells = _nonnegative_integer(cell_count, name="cell_count")
    dimension = _nonnegative_integer(query_dimension, name="query_dimension")
    block = _nonnegative_integer(query_block_size, name="query_block_size")
    competitors = _nonnegative_integer(
        competitors_per_cell, name="competitors_per_cell"
    )
    proof_scalars = _nonnegative_integer(
        proof_scalars_per_competitor,
        name="proof_scalars_per_competitor",
    )
    if (
        not cells
        or not dimension
        or not block
        or dimension % block
        or not competitors
        or not proof_scalars
    ):
        raise ValueError("atlas geometry must be positive and divisible")
    block_count = dimension // block
    values_per_cell = (
        dimension
        + block_count
        + competitors * proof_scalars
    )
    metadata = extra_metadata.plus(
        route_tables=route_signature_bytes,
        indices=token_id_bytes,
        competitor_tables=competitors * token_id_bytes,
        atlas_indices=atlas_index_bytes,
        checksums=checksum_bytes,
    )
    return _projection(
        name="proof_atlas",
        record_count=cells,
        values_per_record=values_per_cell,
        bits_per_value=bits_per_stored_float,
        metadata=metadata,
        build_macs_per_record=competitors * dimension,
        layout=layout,
        build_operation_note=(
            "candidate/competitor center margins only: "
            "competitors_per_cell*query_dimension MACs per cell"
        ),
    )


def project_vocabulary_tree(
    *,
    node_count: int,
    query_dimension: int,
    query_block_size: int,
    bits_per_stored_float: int,
    child_offsets_per_node: int,
    offset_bytes: int,
    checksum_bytes: int,
    construction_macs_per_node: int,
    extra_metadata: MetadataLayout = MetadataLayout(),
    layout: PageLayout = PageLayout(),
) -> StorageProjection:
    """Project node centres/radii; construction MACs are caller-specified."""

    nodes = _nonnegative_integer(node_count, name="node_count")
    dimension = _nonnegative_integer(query_dimension, name="query_dimension")
    block = _nonnegative_integer(query_block_size, name="query_block_size")
    children = _nonnegative_integer(
        child_offsets_per_node, name="child_offsets_per_node"
    )
    offset_width = _nonnegative_integer(offset_bytes, name="offset_bytes")
    if not nodes or not dimension or not block or dimension % block:
        raise ValueError("tree geometry must be positive and divisible")
    metadata = extra_metadata.plus(
        tree_indices=children * offset_width,
        checksums=checksum_bytes,
    )
    return _projection(
        name="vocabulary_tree",
        record_count=nodes,
        values_per_record=dimension + dimension // block,
        bits_per_value=bits_per_stored_float,
        metadata=metadata,
        build_macs_per_record=construction_macs_per_node,
        layout=layout,
        build_operation_note=(
            "caller-specified construction_macs_per_node; "
            "tree training algorithm is not inferred"
        ),
    )


def project_exact_fallback(
    *,
    row_count: int,
    bytes_per_coefficient: int,
    dual_width: int = DEFAULT_DUAL_WIDTH,
    residual_width: int = DEFAULT_RESIDUAL_WIDTH,
    metadata: MetadataLayout = MetadataLayout(),
    layout: PageLayout = PageLayout(),
) -> StorageProjection:
    """Project fixed-width exact/endpoint fallback rows."""

    rows = _nonnegative_integer(row_count, name="row_count")
    width = _nonnegative_integer(dual_width, name="dual_width")
    source = _nonnegative_integer(residual_width, name="residual_width")
    coefficient_bytes = _nonnegative_integer(
        bytes_per_coefficient, name="bytes_per_coefficient"
    )
    if not rows or not width or not source or not coefficient_bytes:
        raise ValueError("exact fallback geometry must be positive")
    return _projection(
        name=f"exact_fallback_{coefficient_bytes}_bytes_per_coefficient",
        record_count=rows,
        values_per_record=width,
        bits_per_value=coefficient_bytes * 8,
        metadata=metadata,
        build_macs_per_record=width * source,
        layout=layout,
        build_operation_note=(
            "dual_width*residual_width exact products accumulated per row"
        ),
    )


def projection_rows(
    projections: Iterable[StorageProjection],
) -> list[dict[str, object]]:
    return [projection.as_dict() for projection in projections]


__all__ = [
    "DEFAULT_DIRECT_D_K",
    "DEFAULT_DUAL_WIDTH",
    "DEFAULT_EXPERT_COUNT",
    "DEFAULT_EXTENT_SIZE",
    "DEFAULT_PAGE_SIZE",
    "DEFAULT_RESIDUAL_WIDTH",
    "DEFAULT_VOCABULARY_ROWS",
    "MetadataLayout",
    "PageLayout",
    "RecordProjectionSpec",
    "RuntimeReadEstimate",
    "SequentialWriteEstimate",
    "StorageProjection",
    "align_up",
    "ceil_div",
    "estimate_random_reads",
    "project_complete_direct_d",
    "project_complete_t",
    "project_direct_d_family",
    "project_exact_fallback",
    "project_proof_atlas",
    "project_scalar_tables",
    "project_vocabulary_tree",
    "projection_rows",
]
