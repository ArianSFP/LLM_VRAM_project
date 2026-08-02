"""Deterministic static-storage projection run for the signed-dual experiment.

This stage evaluates formulas only.  Sequential bandwidth, route reads, and
page locality are explicit planning assumptions; observed-I/O columns remain
empty and no trace tensor or GGUF payload is opened.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
import platform
import sys
from typing import Iterable

import numpy as np

from accounting import (
    DEFAULT_VOCABULARY_ROWS,
    MetadataLayout,
    PageLayout,
    StorageProjection,
    estimate_random_reads,
    project_complete_direct_d,
    project_complete_t,
    project_exact_fallback,
    project_proof_atlas,
    project_scalar_tables,
    project_vocabulary_tree,
)
from reporting import PlotMetadata, PlotSeries, render_svg_plot


EXPECTED_MODEL_SHA256 = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)
DEFAULT_TRACE_MANIFEST_SHA256 = (
    "f154c1ff0f640d6e57559cb1445bd75b7b386d1ccfc24b562b97dac9be2400d0"
)
RUN_SCHEMA = "rankbounds-signed-dual-storage-accounting-v1"
PRECISION_BITS = (4, 8, 12, 16, 32)
DIRECT_D_K = (2, 8, 32, 64, 128)
SEQUENTIAL_WRITE_BYTES_PER_SECOND = (
    1_000_000_000,
    3_000_000_000,
    7_000_000_000,
)
ROUTED_EXPERTS_PER_TOKEN = 8
T_RUNTIME_COMPETITORS = 8
SHARD_RECORDS = 262_144


COMMON_COLUMNS = (
    "run_id",
    "model_sha",
    "trace_sha",
    "split",
    "sequence",
    "token_position",
    "route_signature",
    "candidate",
    "competitor_or_vocabulary_node",
    "expert",
    "evidence_grade",
    "representation",
    "precision_stage",
    "block_size",
    "codebook",
    "atlas_cell",
    "tree_depth",
    "static_database_bytes",
    "runtime_bytes",
    "containment_status",
    "status",
)

STORAGE_COLUMNS = COMMON_COLUMNS + (
    "scenario_id",
    "database_family",
    "parameter_status",
    "trace_dependency_status",
    "record_count",
    "values_per_record",
    "values_stored",
    "bits_per_value",
    "value_payload_bits",
    "ideal_value_bytes",
    "stored_value_bytes",
    "metadata_bytes",
    "metadata_scales_bytes",
    "metadata_interval_radii_bytes",
    "metadata_block_norms_bytes",
    "metadata_indices_bytes",
    "metadata_route_tables_bytes",
    "metadata_candidate_tables_bytes",
    "metadata_competitor_tables_bytes",
    "metadata_atlas_indices_bytes",
    "metadata_tree_indices_bytes",
    "metadata_checksums_bytes",
    "raw_bytes",
    "raw_gib_exact",
    "raw_gib_decimal",
    "raw_tib_exact",
    "raw_tib_decimal",
    "row_bitpacking_padding_bytes",
    "record_alignment_bytes",
    "record_alignment_padding_bytes",
    "header_alignment_padding_bytes",
    "alignment_padding_bytes",
    "stored_bytes",
    "stored_gib_exact",
    "stored_gib_decimal",
    "stored_tib_exact",
    "stored_tib_decimal",
    "total_static_bytes",
    "total_gib_exact",
    "total_gib_decimal",
    "total_tib_exact",
    "total_tib_decimal",
    "file_count",
    "records_per_file",
    "build_macs",
    "build_flops_two_per_mac",
    "build_cost_status",
    "build_operation_note",
    "sequential_write_rate_status",
    "sequential_write_seconds_at_1GBps_exact",
    "sequential_write_seconds_at_1GBps_decimal",
    "sequential_write_seconds_at_3GBps_exact",
    "sequential_write_seconds_at_3GBps_decimal",
    "sequential_write_seconds_at_7GBps_exact",
    "sequential_write_seconds_at_7GBps_decimal",
    "runtime_access_assumption",
    "runtime_records_read_per_token",
    "runtime_locality_group_records",
    "runtime_index_pages",
    "projected_pages_per_token",
    "projected_extents_per_token",
    "projected_physical_page_bytes_per_token",
    "projected_physical_extent_bytes_per_token",
    "observed_logical_bytes",
    "observed_physical_bytes",
    "observed_pages",
    "observed_io_status",
    "page_size",
    "extent_size",
    "storage_formula",
)

BUILD_COST_COLUMNS = COMMON_COLUMNS + (
    "scenario_id",
    "database_family",
    "parameter_status",
    "record_count",
    "values_stored",
    "bits_per_value",
    "raw_bytes",
    "stored_bytes",
    "total_gib_exact",
    "total_gib_decimal",
    "total_tib_exact",
    "total_tib_decimal",
    "file_count",
    "build_macs",
    "build_flops_two_per_mac",
    "build_cost_status",
    "build_operation_note",
    "sequential_write_rate_status",
    "sequential_write_seconds_at_1GBps_exact",
    "sequential_write_seconds_at_1GBps_decimal",
    "sequential_write_seconds_at_3GBps_exact",
    "sequential_write_seconds_at_3GBps_decimal",
    "sequential_write_seconds_at_7GBps_exact",
    "sequential_write_seconds_at_7GBps_decimal",
)


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    database_family: str
    representation: str
    precision_stage: str
    block_size: int
    codebook: str
    atlas_cell: str
    tree_depth: int
    competitor_scope: str
    projection: StorageProjection
    runtime_records: int
    runtime_locality: int
    runtime_index_pages: int
    runtime_index_extents: int
    runtime_access_assumption: str
    parameter_status: str = "complete_geometry_planning_projection"
    build_cost_status: str = "formula_complete_for_declared_dot_construction"


def _fraction_decimal(value: Fraction, digits: int = 14) -> str:
    with localcontext() as context:
        context.prec = 32
        result = Decimal(value.numerator) / Decimal(value.denominator)
        return format(result, f".{digits}g")


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_sha256(value: str, *, name: str) -> str:
    result = str(value).lower()
    if len(result) != 64 or any(character not in "0123456789abcdef" for character in result):
        raise ValueError(f"{name} is not a lowercase SHA-256 digest")
    return result


def _layout() -> PageLayout:
    return PageLayout(
        record_alignment=4_096,
        file_header_bytes=4_096,
        records_per_file=SHARD_RECORDS,
        page_size=4_096,
        extent_size=65_536,
    )


def _dual_metadata() -> MetadataLayout:
    # Planning format: 16 coordinate blocks, with one 2-byte power-of-two
    # scale, one binary32 radius, and one binary32 norm per block.
    return MetadataLayout(
        scales=16 * 2,
        interval_radii=16 * 4,
        block_norms=16 * 4,
        indices=16,
        checksums=32,
    )


def _exact_endpoint_metadata() -> MetadataLayout:
    return MetadataLayout(indices=16, checksums=32)


def build_scenarios() -> tuple[Scenario, ...]:
    """Return every deterministic storage scenario in stable output order."""

    layout = _layout()
    scenarios: list[Scenario] = []
    for bits in PRECISION_BITS:
        t_projection = project_complete_t(
            bits_per_value=bits,
            metadata=_dual_metadata(),
            layout=layout,
        )
        scenarios.append(
            Scenario(
                scenario_id=f"complete_T_{bits}bit",
                database_family="complete_T",
                representation="progressive_signed_T_planning_format",
                precision_stage=f"{bits}_bit",
                block_size=32,
                codebook="not_applicable",
                atlas_cell="not_applicable",
                tree_depth=-1,
                competitor_scope=f"runtime_top_{T_RUNTIME_COMPETITORS}_assumption",
                projection=t_projection,
                runtime_records=(
                    ROUTED_EXPERTS_PER_TOKEN * (1 + T_RUNTIME_COMPETITORS)
                ),
                runtime_locality=1,
                runtime_index_pages=2,
                runtime_index_extents=1,
                runtime_access_assumption=(
                    "8 selected experts * (1 candidate + 8 competitors) "
                    "= 72 independently located T records; 2 index pages"
                ),
            )
        )
        for k in DIRECT_D_K:
            projection = project_complete_direct_d(
                competitors_per_candidate=k,
                bits_per_value=bits,
                metadata=_dual_metadata(),
                layout=layout,
            )
            scenarios.append(
                Scenario(
                    scenario_id=f"complete_direct_D_K{k}_{bits}bit",
                    database_family=f"complete_direct_D_K{k}",
                    representation="progressive_signed_direct_D_planning_format",
                    precision_stage=f"{bits}_bit",
                    block_size=32,
                    codebook="not_applicable",
                    atlas_cell="not_applicable",
                    tree_depth=-1,
                    competitor_scope=f"top_{k}_competitor_dictionary",
                    projection=projection,
                    runtime_records=ROUTED_EXPERTS_PER_TOKEN * k,
                    runtime_locality=1,
                    runtime_index_pages=2,
                    runtime_index_extents=1,
                    runtime_access_assumption=(
                        f"8 selected experts * {k} competitors = {8 * k} "
                        "independently located direct-D records; 2 index pages"
                    ),
                )
            )

    complete_t_records = 256 * DEFAULT_VOCABULARY_ROWS
    exact_t = project_exact_fallback(
        row_count=complete_t_records,
        bytes_per_coefficient=16,
        metadata=_exact_endpoint_metadata(),
        layout=layout,
    )
    scenarios.append(
        Scenario(
            scenario_id="complete_T_exact_binary64_endpoints",
            database_family="complete_T",
            representation="binary64_lower_upper_endpoints",
            precision_stage="exact_endpoint_128_bit_per_coefficient",
            block_size=512,
            codebook="not_applicable",
            atlas_cell="not_applicable",
            tree_depth=-1,
            competitor_scope=f"runtime_top_{T_RUNTIME_COMPETITORS}_assumption",
            projection=exact_t,
            runtime_records=ROUTED_EXPERTS_PER_TOKEN * (1 + T_RUNTIME_COMPETITORS),
            runtime_locality=1,
            runtime_index_pages=2,
            runtime_index_extents=1,
            runtime_access_assumption=(
                "8 selected experts * (1 candidate + 8 competitors) "
                "= 72 exact endpoint T records; 2 index pages"
            ),
        )
    )
    for k in DIRECT_D_K:
        exact_d = project_exact_fallback(
            row_count=256 * DEFAULT_VOCABULARY_ROWS * k,
            bytes_per_coefficient=16,
            metadata=_exact_endpoint_metadata(),
            layout=layout,
        )
        scenarios.append(
            Scenario(
                scenario_id=f"complete_direct_D_K{k}_exact_binary64_endpoints",
                database_family=f"complete_direct_D_K{k}",
                representation="binary64_lower_upper_endpoints",
                precision_stage="exact_endpoint_128_bit_per_coefficient",
                block_size=512,
                codebook="not_applicable",
                atlas_cell="not_applicable",
                tree_depth=-1,
                competitor_scope=f"top_{k}_competitor_dictionary",
                projection=exact_d,
                runtime_records=ROUTED_EXPERTS_PER_TOKEN * k,
                runtime_locality=1,
                runtime_index_pages=2,
                runtime_index_extents=1,
                runtime_access_assumption=(
                    f"8 selected experts * {k} competitors = {8 * k} "
                    "exact endpoint D records; 2 index pages"
                ),
            )
        )

    scalar_configs = (
        (8, 256, 1),
        (16, 64, 2),
        (32, 16, 4),
    )
    scalar_metadata = MetadataLayout(
        indices=16, route_tables=32, checksums=32
    )
    for family, row_count, runtime_records in (
        (
            "complete_T",
            complete_t_records,
            ROUTED_EXPERTS_PER_TOKEN * (1 + T_RUNTIME_COMPETITORS),
        ),
        (
            "complete_direct_D_K8",
            complete_t_records * 8,
            ROUTED_EXPERTS_PER_TOKEN * 8,
        ),
    ):
        for block_size, codebook_size, stages in scalar_configs:
            projection = project_scalar_tables(
                dual_row_count=row_count,
                block_size=block_size,
                codebook_size=codebook_size,
                residual_stages=stages,
                bits_per_scalar=64,
                metadata=scalar_metadata,
                layout=layout,
            )
            codebook = f"planning_pq_b{block_size}_k{codebook_size}_s{stages}"
            scenarios.append(
                Scenario(
                    scenario_id=f"scalar_{family}_{codebook}",
                    database_family=f"scalar_tables_{family}",
                    representation="binary32_center_plus_binary32_radius_scalar",
                    precision_stage="64_bit_interval_scalar",
                    block_size=block_size,
                    codebook=codebook,
                    atlas_cell="not_applicable",
                    tree_depth=-1,
                    competitor_scope=(
                        f"runtime_top_{T_RUNTIME_COMPETITORS}_assumption"
                        if family == "complete_T"
                        else "top_8_competitor_dictionary"
                    ),
                    projection=projection,
                    runtime_records=runtime_records,
                    runtime_locality=1,
                    runtime_index_pages=2,
                    runtime_index_extents=1,
                    runtime_access_assumption=(
                        f"{runtime_records} independently located scalar-table "
                        "records under the same top-8 proof-query assumption; "
                        "2 index pages"
                    ),
                    parameter_status=(
                        "planning_configuration_not_trained_or_validation_selected"
                    ),
                )
            )

    atlas = project_proof_atlas(
        cell_count=64,
        query_dimension=6_144,
        query_block_size=64,
        competitors_per_cell=128,
        bits_per_stored_float=64,
        route_signature_bytes=128,
        atlas_index_bytes=64,
        checksum_bytes=32,
        layout=layout,
    )
    scenarios.append(
        Scenario(
            scenario_id="pilot_atlas_placeholder_64_cells",
            database_family="proof_atlas_placeholder",
            representation="blockwise_l2_atlas_binary64_placeholder",
            precision_stage="binary64_placeholder",
            block_size=64,
            codebook="not_applicable",
            atlas_cell="64_planning_cells",
            tree_depth=-1,
            competitor_scope="128_competitors_per_cell_placeholder",
            projection=atlas,
            runtime_records=1,
            runtime_locality=1,
            runtime_index_pages=2,
            runtime_index_extents=1,
            runtime_access_assumption=(
                "one proposed atlas cell plus 2 index pages per token; "
                "containment hit rate is not assumed"
            ),
            parameter_status=(
                "pilot_placeholder_not_empirical_not_validation_selected"
            ),
        )
    )

    tree = project_vocabulary_tree(
        node_count=2 * DEFAULT_VOCABULARY_ROWS - 1,
        query_dimension=6_144,
        query_block_size=64,
        bits_per_stored_float=32,
        child_offsets_per_node=2,
        offset_bytes=8,
        checksum_bytes=32,
        construction_macs_per_node=0,
        layout=layout,
    )
    scenarios.append(
        Scenario(
            scenario_id="full_binary_vocabulary_tree_placeholder",
            database_family="vocabulary_tree_placeholder",
            representation="route_feature_node_center_radius_fp32_placeholder",
            precision_stage="binary32_placeholder",
            block_size=64,
            codebook="not_applicable",
            atlas_cell="not_applicable",
            tree_depth=-1,
            competitor_scope="all_248320_rows_tree_placeholder",
            projection=tree,
            runtime_records=64,
            runtime_locality=8,
            runtime_index_pages=2,
            runtime_index_extents=1,
            runtime_access_assumption=(
                "64 visited nodes grouped 8 per extent-local read plus "
                "2 upper-tree index pages; node count is a full binary-tree "
                "placeholder, not measured traversal"
            ),
            parameter_status=(
                "pilot_placeholder_not_empirical_not_validation_selected"
            ),
            build_cost_status=(
                "not_estimated_tree_training_algorithm_unspecified"
            ),
        )
    )
    return tuple(scenarios)


def scenario_row(
    scenario: Scenario,
    *,
    run_id: str,
    model_sha: str,
    trace_sha: str,
) -> dict[str, object]:
    projection = scenario.projection
    reads = estimate_random_reads(
        projection,
        records_read=scenario.runtime_records,
        locality_group_records=scenario.runtime_locality,
        index_pages=scenario.runtime_index_pages,
        index_extents=scenario.runtime_index_extents,
    )
    metadata = projection.spec.metadata.totals_for_records(
        projection.spec.record_count
    )
    writes = {
        rate: projection.sequential_write_estimate(rate)
        for rate in SEQUENTIAL_WRITE_BYTES_PER_SECOND
    }
    build_macs: int | str = projection.build_macs
    build_flops: int | str = projection.build_flops_two_per_mac
    if scenario.build_cost_status.startswith("not_estimated"):
        build_macs = ""
        build_flops = ""
    raw_gib = Fraction(projection.raw_bytes, 1 << 30)
    raw_tib = Fraction(projection.raw_bytes, 1 << 40)
    return {
        "run_id": run_id,
        "model_sha": model_sha,
        "trace_sha": trace_sha,
        "split": "aggregate_static_projection",
        "sequence": "not_applicable",
        "token_position": -1,
        "route_signature": "not_applicable_static_projection",
        "candidate": -1,
        "competitor_or_vocabulary_node": scenario.competitor_scope,
        "expert": "all_256_final_layer_experts",
        "evidence_grade": "not_empirical_static_projection",
        "representation": scenario.representation,
        "precision_stage": scenario.precision_stage,
        "block_size": scenario.block_size,
        "codebook": scenario.codebook,
        "atlas_cell": scenario.atlas_cell,
        "tree_depth": scenario.tree_depth,
        "static_database_bytes": projection.total_bytes,
        "runtime_bytes": reads.logical_bytes,
        "containment_status": "not_applicable_no_certificate_evaluated",
        "status": "projection_complete_assumptions_explicit",
        "scenario_id": scenario.scenario_id,
        "database_family": scenario.database_family,
        "parameter_status": scenario.parameter_status,
        "trace_dependency_status": (
            "trace_manifest_hash_is_provenance_anchor_only_no_trace_data_opened"
        ),
        "record_count": projection.spec.record_count,
        "values_per_record": projection.spec.values_per_record,
        "values_stored": projection.values_stored,
        "bits_per_value": projection.spec.bits_per_value,
        "value_payload_bits": projection.value_payload_bits,
        "ideal_value_bytes": projection.ideal_value_bytes,
        "stored_value_bytes": projection.stored_value_bytes,
        "metadata_bytes": projection.metadata_bytes,
        "metadata_scales_bytes": metadata["scales"],
        "metadata_interval_radii_bytes": metadata["interval_radii"],
        "metadata_block_norms_bytes": metadata["block_norms"],
        "metadata_indices_bytes": metadata["indices"],
        "metadata_route_tables_bytes": metadata["route_tables"],
        "metadata_candidate_tables_bytes": metadata["candidate_tables"],
        "metadata_competitor_tables_bytes": metadata["competitor_tables"],
        "metadata_atlas_indices_bytes": metadata["atlas_indices"],
        "metadata_tree_indices_bytes": metadata["tree_indices"],
        "metadata_checksums_bytes": metadata["checksums"],
        "raw_bytes": projection.raw_bytes,
        "raw_gib_exact": _fraction_text(raw_gib),
        "raw_gib_decimal": _fraction_decimal(raw_gib),
        "raw_tib_exact": _fraction_text(raw_tib),
        "raw_tib_decimal": _fraction_decimal(raw_tib),
        "row_bitpacking_padding_bytes": projection.row_bitpacking_padding_bytes,
        "record_alignment_bytes": projection.spec.layout.record_alignment,
        "record_alignment_padding_bytes": (
            projection.record_alignment_padding_bytes
        ),
        "header_alignment_padding_bytes": (
            projection.header_alignment_padding_bytes
        ),
        "alignment_padding_bytes": projection.alignment_padding_bytes,
        "stored_bytes": projection.total_bytes,
        "stored_gib_exact": _fraction_text(projection.gib),
        "stored_gib_decimal": _fraction_decimal(projection.gib),
        "stored_tib_exact": _fraction_text(projection.tib),
        "stored_tib_decimal": _fraction_decimal(projection.tib),
        "total_static_bytes": projection.total_bytes,
        "total_gib_exact": _fraction_text(projection.gib),
        "total_gib_decimal": _fraction_decimal(projection.gib),
        "total_tib_exact": _fraction_text(projection.tib),
        "total_tib_decimal": _fraction_decimal(projection.tib),
        "file_count": projection.file_count,
        "records_per_file": projection.spec.layout.records_per_file,
        "build_macs": build_macs,
        "build_flops_two_per_mac": build_flops,
        "build_cost_status": scenario.build_cost_status,
        "build_operation_note": projection.spec.build_operation_note,
        "sequential_write_rate_status": (
            "decimal_GB_per_second_planning_assumptions_not_measurements"
        ),
        "sequential_write_seconds_at_1GBps_exact": _fraction_text(
            writes[1_000_000_000].seconds
        ),
        "sequential_write_seconds_at_1GBps_decimal": _fraction_decimal(
            writes[1_000_000_000].seconds
        ),
        "sequential_write_seconds_at_3GBps_exact": _fraction_text(
            writes[3_000_000_000].seconds
        ),
        "sequential_write_seconds_at_3GBps_decimal": _fraction_decimal(
            writes[3_000_000_000].seconds
        ),
        "sequential_write_seconds_at_7GBps_exact": _fraction_text(
            writes[7_000_000_000].seconds
        ),
        "sequential_write_seconds_at_7GBps_decimal": _fraction_decimal(
            writes[7_000_000_000].seconds
        ),
        "runtime_access_assumption": scenario.runtime_access_assumption,
        "runtime_records_read_per_token": scenario.runtime_records,
        "runtime_locality_group_records": scenario.runtime_locality,
        "runtime_index_pages": scenario.runtime_index_pages,
        "projected_pages_per_token": reads.pages_read,
        "projected_extents_per_token": reads.extents_read,
        "projected_physical_page_bytes_per_token": reads.physical_page_bytes,
        "projected_physical_extent_bytes_per_token": reads.physical_extent_bytes,
        "observed_logical_bytes": "",
        "observed_physical_bytes": "",
        "observed_pages": "",
        "observed_io_status": "not_measured_projection_only",
        "page_size": projection.spec.layout.page_size,
        "extent_size": projection.spec.layout.extent_size,
        "storage_formula": projection.formula,
    }


def build_rows(
    *,
    run_id: str,
    model_sha: str,
    trace_sha: str,
) -> list[dict[str, object]]:
    model = _validate_sha256(model_sha, name="model_sha")
    trace = _validate_sha256(trace_sha, name="trace_sha")
    return [
        scenario_row(
            scenario,
            run_id=str(run_id),
            model_sha=model,
            trace_sha=trace,
        )
        for scenario in build_scenarios()
    ]


def _csv_bytes(
    rows: Iterable[dict[str, object]],
    *,
    columns: tuple[str, ...] = STORAGE_COLUMNS,
) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=list(columns),
        extrasaction="ignore",
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n"
    ).encode("utf-8")


def _write_identical_or_new(path: Path, content: bytes) -> None:
    if path.exists():
        existing = path.read_bytes()
        if existing != content:
            raise RuntimeError(
                f"refusing to overwrite nonidentical deterministic artifact: {path}"
            )
        return
    path.write_bytes(content)


def _artifact_hashes(run_dir: Path, relative_paths: Iterable[str]) -> dict[str, str]:
    return {
        relative: _sha256_file(run_dir / Path(relative))
        for relative in relative_paths
    }


def _plot(rows: list[dict[str, object]]) -> str:
    dual_rows = [
        row
        for row in rows
        if row["database_family"] in {
            "complete_T",
            *(f"complete_direct_D_K{k}" for k in DIRECT_D_K),
        }
    ]
    return render_svg_plot(
        title="Projected static storage versus proof pages/token",
        x_label="total static storage (TiB, 4-KiB record alignment)",
        y_label="projected 4-KiB pages/token",
        series=(
            PlotSeries(
                "complete T and direct D planning variants",
                np.asarray(
                    [float(Fraction(str(row["total_tib_exact"]))) for row in dual_rows],
                    dtype=np.float64,
                ),
                np.asarray(
                    [int(row["projected_pages_per_token"]) for row in dual_rows],
                    dtype=np.float64,
                ),
                mode="points",
            ),
        ),
        metadata=PlotMetadata(
            split="aggregate static geometry",
            evidence_grade="not empirical; static projection",
            sample_count=len(dual_rows),
            candidate_source="not applicable to static geometry",
            representation="complete T/direct-D planning formats",
            precision="4/8/12/16/32-bit and exact endpoints",
            full_vocabulary_status="complete database geometry projected",
            static_storage_assumption="4-KiB record-aligned, NVMe unconstrained",
            test_opened_status="closed",
        ),
    )


def run_storage_study(
    *,
    work_dir: Path,
    run_id: str = "storage_accounting",
    model_sha: str = EXPECTED_MODEL_SHA256,
    trace_sha: str = DEFAULT_TRACE_MANIFEST_SHA256,
) -> dict[str, object]:
    work = Path(work_dir).resolve()
    if not work.exists() or not work.is_dir():
        raise FileNotFoundError(work)
    if Path(run_id).name != run_id or not run_id:
        raise ValueError("run_id must be one path-safe name")
    model = _validate_sha256(model_sha, name="model_sha")
    trace = _validate_sha256(trace_sha, name="trace_sha")
    if model != EXPECTED_MODEL_SHA256:
        raise ValueError("storage study model SHA differs from authoritative model")

    run_dir = work / "runs" / run_id
    directories = (
        run_dir,
        run_dir / "tables",
        run_dir / "plots",
        run_dir / "checkpoints",
        run_dir / "logs",
        run_dir / "failures",
    )
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    rows = build_rows(run_id=run_id, model_sha=model, trace_sha=trace)
    dual_rows = [
        row
        for row in rows
        if row["database_family"] in {
            "complete_T",
            *(f"complete_direct_D_K{k}" for k in DIRECT_D_K),
        }
    ]
    resolved_config = {
        "schema": RUN_SCHEMA,
        "run_id": run_id,
        "model_sha256": model,
        "trace_manifest_sha256": trace,
        "trace_dependency": "provenance_anchor_only_no_trace_data_opened",
        "new_method_test_opened": False,
        "precision_bits": list(PRECISION_BITS),
        "direct_d_k": list(DIRECT_D_K),
        "exact_endpoint_bytes_per_coefficient": 16,
        "record_alignment_bytes": 4_096,
        "file_header_bytes": 4_096,
        "records_per_file": SHARD_RECORDS,
        "page_size": 4_096,
        "extent_size": 65_536,
        "sequential_write_bytes_per_second_assumptions": list(
            SEQUENTIAL_WRITE_BYTES_PER_SECOND
        ),
        "sequential_write_assumption_status": "not_measured",
        "runtime_page_assumption_status": "not_measured",
        "observed_io_status": "not_measured_projection_only",
        "scalar_configurations": [
            {"block_size": 8, "codebook_size": 256, "stages": 1},
            {"block_size": 16, "codebook_size": 64, "stages": 2},
            {"block_size": 32, "codebook_size": 16, "stages": 4},
        ],
        "atlas_tree_parameter_status": (
            "pilot_placeholders_not_empirical_not_validation_selected"
        ),
    }
    _write_identical_or_new(
        run_dir / "resolved_config.json", _json_bytes(resolved_config)
    )
    _write_identical_or_new(
        run_dir / "tables" / "storage_accounting.csv", _csv_bytes(rows)
    )
    _write_identical_or_new(
        run_dir / "tables" / "dual_storage_projection.csv",
        _csv_bytes(dual_rows),
    )
    _write_identical_or_new(
        run_dir / "tables" / "database_build_cost.csv",
        _csv_bytes(rows, columns=BUILD_COST_COLUMNS),
    )
    _write_identical_or_new(
        run_dir / "plots" / "storage_size_vs_runtime_pages.svg",
        _plot(rows).encode("utf-8"),
    )

    complete_t_4 = next(
        row for row in rows if row["scenario_id"] == "complete_T_4bit"
    )
    complete_t_exact = next(
        row
        for row in rows
        if row["scenario_id"] == "complete_T_exact_binary64_endpoints"
    )
    direct_d_128_exact = next(
        row
        for row in rows
        if row["scenario_id"]
        == "complete_direct_D_K128_exact_binary64_endpoints"
    )
    status_text = f"""# Storage accounting status

Status: PASS — deterministic static projection complete.

- Scenario rows: {len(rows)}
- Complete T/direct-D rows: {len(dual_rows)}
- Record alignment: 4 KiB
- Observed I/O: not measured
- New-method test opened: no
- Placeholder rows: atlas and vocabulary tree only; clearly labelled
"""
    report_text = f"""# Deterministic storage projection

This run projects static construction and caller-declared runtime page traffic.
It does not measure NVMe bandwidth, latency, cache behavior, or token
certification. The 1/3/7 GB/s sequential-write rates are decimal planning
assumptions.

## Selected exact results

- Complete T, 4-bit planning layout: {complete_t_4["total_static_bytes"]} bytes
  ({complete_t_4["total_tib_decimal"]} TiB), with
  {complete_t_4["projected_pages_per_token"]} projected pages/token under the
  stated top-8 access assumption.
- Complete T, binary64 lower/upper endpoints:
  {complete_t_exact["total_static_bytes"]} bytes
  ({complete_t_exact["total_tib_decimal"]} TiB).
- Complete direct D, K=128, binary64 lower/upper endpoints:
  {direct_d_128_exact["total_static_bytes"]} bytes
  ({direct_d_128_exact["total_tib_decimal"]} TiB).

## Scope safeguards

- Model SHA is pinned in every row.
- The trace-manifest SHA is a provenance anchor only; no trace data was opened.
- Observed-I/O columns are empty and labelled `not_measured_projection_only`.
- Atlas and tree sizes are parameter placeholders, not measured or
  validation-selected designs.
- Tree construction MACs remain blank because the tree-training algorithm is
  unspecified.
"""
    _write_identical_or_new(
        run_dir / "STATUS.md", status_text.encode("utf-8")
    )
    _write_identical_or_new(
        run_dir / "REPORT.md", report_text.encode("utf-8")
    )

    implementation_files = (
        Path(__file__).resolve(),
        Path(__file__).resolve().parent / "accounting.py",
        Path(__file__).resolve().parent / "reporting.py",
    )
    script_path = work / "scripts" / "generate_storage_accounting.ps1"
    if script_path.exists():
        implementation_files += (script_path,)
    provenance = {
        "schema": RUN_SCHEMA,
        "run_id": run_id,
        "model_sha256": model,
        "trace_manifest_sha256": trace,
        "new_method_test_opened": False,
        "source_or_trace_payloads_opened": [],
        "calculation_kind": "deterministic_static_projection",
        "observed_io_status": "not_measured",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "implementation_sha256": {
            path.name: _sha256_file(path) for path in implementation_files
        },
    }
    _write_identical_or_new(
        run_dir / "provenance.json", _json_bytes(provenance)
    )
    hashed_paths = (
        "resolved_config.json",
        "provenance.json",
        "STATUS.md",
        "REPORT.md",
        "tables/storage_accounting.csv",
        "tables/dual_storage_projection.csv",
        "tables/database_build_cost.csv",
        "plots/storage_size_vs_runtime_pages.svg",
    )
    output_hashes = _artifact_hashes(run_dir, hashed_paths)
    summary = {
        "schema": RUN_SCHEMA,
        "run_id": run_id,
        "status": "pass",
        "model_sha256": model,
        "trace_manifest_sha256": trace,
        "new_method_test_opened": False,
        "scenario_rows": len(rows),
        "dual_projection_rows": len(dual_rows),
        "placeholder_rows": sum(
            "placeholder" in str(row["parameter_status"]) for row in rows
        ),
        "observed_io_status": "not_measured_projection_only",
        "false_certificate_count": 0,
        "containment_failure_count": 0,
        "certificate_scope": "none_static_projection_only",
        "selected_results": {
            "complete_T_4bit_total_bytes": complete_t_4["total_static_bytes"],
            "complete_T_4bit_total_tib": complete_t_4["total_tib_decimal"],
            "complete_T_4bit_projected_pages_per_token": complete_t_4[
                "projected_pages_per_token"
            ],
            "complete_T_exact_endpoint_total_bytes": complete_t_exact[
                "total_static_bytes"
            ],
            "complete_T_exact_endpoint_total_tib": complete_t_exact[
                "total_tib_decimal"
            ],
            "direct_D_K128_exact_endpoint_total_bytes": direct_d_128_exact[
                "total_static_bytes"
            ],
            "direct_D_K128_exact_endpoint_total_tib": direct_d_128_exact[
                "total_tib_decimal"
            ],
        },
        "outputs": output_hashes,
    }
    _write_identical_or_new(run_dir / "summary.json", _json_bytes(summary))
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--run-id", default="storage_accounting")
    parser.add_argument("--model-sha", default=EXPECTED_MODEL_SHA256)
    parser.add_argument("--trace-sha", default=DEFAULT_TRACE_MANIFEST_SHA256)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    summary = run_storage_study(
        work_dir=arguments.work_dir,
        run_id=arguments.run_id,
        model_sha=arguments.model_sha,
        trace_sha=arguments.trace_sha,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
