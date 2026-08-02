from __future__ import annotations

from fractions import Fraction

from accounting import (
    DEFAULT_DIRECT_D_K,
    MetadataLayout,
    PageLayout,
    estimate_random_reads,
    project_complete_t,
    project_direct_d_family,
    project_exact_fallback,
    project_proof_atlas,
    project_scalar_tables,
    project_vocabulary_tree,
)


def test_complete_t_geometry_and_build_formula_are_exact() -> None:
    projection = project_complete_t(bits_per_value=8)
    records = 256 * 248_320
    values = records * 512
    assert projection.spec.record_count == records
    assert projection.values_stored == values
    assert projection.value_payload_bits == values * 8
    assert projection.raw_bytes == values
    assert projection.total_bytes == values
    assert projection.build_macs == values * 2_048
    assert projection.build_flops_two_per_mac == 2 * values * 2_048
    assert projection.gib == Fraction(values, 1 << 30)
    assert projection.tib == Fraction(values, 1 << 40)
    assert projection.file_count == 1


def test_direct_d_family_scales_linearly_for_every_required_k() -> None:
    family = project_direct_d_family(bits_per_value=6)
    assert tuple(family) == DEFAULT_DIRECT_D_K
    base_records = 256 * 248_320
    for k, projection in family.items():
        assert projection.spec.record_count == base_records * k
        assert projection.values_stored == base_records * k * 512
        assert projection.build_macs == base_records * k * 512 * 2_048


def test_alignment_headers_padding_and_file_count() -> None:
    projection = project_exact_fallback(
        row_count=3,
        bytes_per_coefficient=1,
        dual_width=5,
        residual_width=7,
        metadata=MetadataLayout(scales=1, checksums=1),
        layout=PageLayout(
            record_alignment=8,
            file_header_bytes=3,
            records_per_file=2,
        ),
    )
    assert projection.value_bytes_per_record == 5
    assert projection.record_payload_bytes == 7
    assert projection.aligned_record_bytes == 8
    assert projection.file_count == 2
    assert projection.aligned_file_header_bytes == 8
    assert projection.raw_bytes == 27
    assert projection.record_alignment_padding_bytes == 3
    assert projection.header_alignment_padding_bytes == 10
    assert projection.alignment_padding_bytes == 13
    assert projection.total_bytes == 40
    assert projection.build_macs == 3 * 5 * 7
    assert projection.as_dict()["metadata_breakdown_bytes"]["checksums"] == 3


def test_scalar_atlas_tree_and_exact_fallback_parameter_formulas() -> None:
    scalar = project_scalar_tables(
        dual_row_count=10,
        block_size=8,
        codebook_size=16,
        residual_stages=3,
        bits_per_scalar=12,
    )
    scalar_values_per_row = 3 * (512 // 8) * 16
    assert scalar.spec.values_per_record == scalar_values_per_row
    assert scalar.values_stored == 10 * scalar_values_per_row
    assert scalar.build_macs == 10 * scalar_values_per_row * 8

    atlas = project_proof_atlas(
        cell_count=5,
        query_dimension=16,
        query_block_size=4,
        competitors_per_cell=3,
        bits_per_stored_float=32,
        route_signature_bytes=8,
        atlas_index_bytes=16,
        checksum_bytes=32,
    )
    assert atlas.spec.values_per_record == 16 + 4 + 3 * 4
    assert atlas.spec.metadata.total == 8 + 4 + 3 * 4 + 16 + 32
    assert atlas.build_macs == 5 * 3 * 16

    tree = project_vocabulary_tree(
        node_count=7,
        query_dimension=16,
        query_block_size=4,
        bits_per_stored_float=16,
        child_offsets_per_node=2,
        offset_bytes=8,
        checksum_bytes=32,
        construction_macs_per_node=123,
    )
    assert tree.spec.values_per_record == 16 + 4
    assert tree.spec.metadata.tree_indices == 16
    assert tree.spec.metadata.checksums == 32
    assert tree.build_macs == 7 * 123

    fallback = project_exact_fallback(
        row_count=11,
        bytes_per_coefficient=16,
    )
    assert fallback.spec.bits_per_value == 128
    assert fallback.value_bytes_per_record == 512 * 16
    assert fallback.build_macs == 11 * 512 * 2_048


def test_sequential_write_and_random_page_estimates_are_assumption_explicit() -> None:
    projection = project_exact_fallback(
        row_count=10,
        bytes_per_coefficient=1,
        layout=PageLayout(record_alignment=1),
    )
    write = projection.sequential_write_estimate(Fraction(3_000_000_000, 1))
    assert write.seconds == Fraction(projection.total_bytes, 3_000_000_000)
    assert write.formula == "bytes_to_write/throughput_bytes_per_second"

    reads = estimate_random_reads(
        projection,
        records_read=5,
        locality_group_records=2,
        index_pages=1,
        index_extents=1,
    )
    assert projection.aligned_record_bytes == 512
    assert reads.logical_bytes == 5 * 512
    assert reads.data_pages == 3
    assert reads.pages_read == 4
    assert reads.data_extents == 3
    assert reads.extents_read == 4
    assert reads.physical_page_bytes == 4 * 4_096
    assert reads.physical_extent_bytes == 4 * 65_536
