"""Schemas and safe CSV I/O for the mandatory diagnostic tables.

The scientific workflow deliberately emits header-only CSV files for stages
that cannot run.  A header-only file means *unavailable*; it must not be
populated with placeholder or synthetic rows.  This module therefore deals
only in rows supplied by callers and never invents values.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
from types import MappingProxyType
from typing import Any, TypeAlias

import pandas as pd


PathLike: TypeAlias = str | os.PathLike[str]
Rows: TypeAlias = (
    pd.DataFrame
    | Mapping[str, Any]
    | Iterable[Mapping[str, Any]]
    | None
)


class TableSchemaError(ValueError):
    """Raised when a diagnostic table does not match its declared schema."""


@dataclass(frozen=True, slots=True)
class TableSchema:
    """Immutable definition of one mandatory diagnostic CSV."""

    table_id: str
    filename: str
    columns: tuple[str, ...]
    tier: int
    title: str

    def __post_init__(self) -> None:
        if not self.table_id.startswith("T") or len(self.table_id) != 3:
            raise ValueError(f"invalid diagnostic table id: {self.table_id!r}")
        if not self.filename.startswith(f"{self.table_id}_"):
            raise ValueError(
                f"{self.filename!r} must begin with {self.table_id!r}"
            )
        if Path(self.filename).suffix.lower() != ".csv":
            raise ValueError(f"diagnostic filename must end in .csv: {self.filename}")
        if not self.columns or len(self.columns) != len(set(self.columns)):
            raise ValueError(f"{self.table_id} columns must be non-empty and unique")

    def __iter__(self):
        """Iterate over columns for tuple-like convenience."""

        return iter(self.columns)

    def __len__(self) -> int:
        return len(self.columns)


def _schema(
    table_id: str,
    filename: str,
    columns: str,
    tier: int,
    title: str,
) -> TableSchema:
    parsed_columns = tuple(
        column.strip() for column in columns.split(",") if column.strip()
    )
    return TableSchema(table_id, filename, parsed_columns, tier, title)


_TABLE_SCHEMA_SEQUENCE = (
    _schema(
        "T00",
        "T00_environment.csv",
        """
        run_id, git_commit, llama_cpp_commit, model_path, model_sha256,
        model_bytes, gguf_version, gpu, gpu_vram_bytes, driver, cuda,
        cpu, ram_bytes, os, python, numpy, torch, pcie_link_width,
        pcie_link_generation, measured_h2d_gbps, arithmetic_contract,
        target_rounding_dtype, seed
        """,
        0,
        "Environment and input provenance",
    ),
    _schema(
        "T01",
        "T01_tensor_inventory.csv",
        """
        layer, expert, projection, tensor_name, output_dim, input_dim,
        quant_type, block_size, scale_dtype, encoded_bytes, bits_per_weight,
        file_offset, layout, transposed, load_status
        """,
        0,
        "Real Q8 tensor inventory",
    ),
    _schema(
        "T02",
        "T02_base_residual_validation.csv",
        """
        codec, layer, expert, projection, weights, source_quant_type,
        base_encoded_bytes, residual_encoded_bytes, exact_code_reconstruction,
        dequant_mismatch_count, max_abs_reconstruction_error,
        mean_abs_residual, rms_residual, max_abs_residual,
        row_norm_p50, row_norm_p90, row_norm_p99
        """,
        0,
        "Q8FP2 decomposition validation",
    ),
    _schema(
        "T03",
        "T03_trace_coverage.csv",
        """
        split, prompt_domain, sequences, committed_tokens, token_layer_records,
        expert_occurrences, distinct_experts, expert_coverage_fraction,
        context_min, context_median, context_max, finite_fraction,
        gate_refs_present, up_refs_present, swiglu_refs_present,
        down_refs_present, aggregate_refs_present
        """,
        0,
        "Trace coverage and representativeness",
    ),
    _schema(
        "T04",
        "T04_reference_validation.csv",
        """
        layer, projection, samples, exact_match_fraction, max_ulp,
        ulp_p50, ulp_p90, ulp_p99, max_abs_error, max_rel_error,
        chosen_arithmetic_envelope, envelope_violations
        """,
        0,
        "Offline-versus-backend reference validation",
    ),
    _schema(
        "T05",
        "T05_basis_quality.csv",
        """
        method, layer, projection, tree_node, cumulative_rank,
        coefficient_precision, orthogonality_error_max,
        activation_energy_captured_mean, activation_energy_captured_p10,
        residual_energy_captured_mean, residual_energy_captured_p10,
        x_perp_ratio_p50, x_perp_ratio_p90,
        rho_ratio_p50, rho_ratio_p90,
        bound_radius_ratio_p50, bound_radius_ratio_p90
        """,
        1,
        "Basis geometry and energy capture",
    ),
    _schema(
        "T06",
        "T06_unresolved_by_rank_precision.csv",
        """
        split, method, selector, codec, projection_metric, cumulative_rank,
        coefficient_precision, rows_total, rows_sealed, unresolved_fraction,
        ci95_low, ci95_high, complete_vector_seal_fraction,
        unresolved_rows_per_occurrence_p50,
        unresolved_rows_per_occurrence_p90,
        unresolved_rows_per_occurrence_p99
        """,
        1,
        "Core unresolved fractions",
    ),
    _schema(
        "T07",
        "T07_first_seal_stage.csv",
        """
        projection_metric, codec, method, selector, first_seal_stage,
        rows, fraction_of_rows, cumulative_fraction
        """,
        1,
        "First-seal waterfall",
    ),
    _schema(
        "T08",
        "T08_complete_seal_rates.csv",
        """
        layer, cumulative_rank, coefficient_precision, gate_vector_seal,
        up_vector_seal, gate_and_up_seal, down_expert_vector_seal,
        down_aggregate_vector_seal, complete_layer_linear_repair_seal,
        occurrences
        """,
        1,
        "Complete-vector and complete-layer sealing",
    ),
    _schema(
        "T09",
        "T09_layer_difficulty.csv",
        """
        layer, projection_metric, rank4_u, rank8_u, rank16_u,
        rank32_u, first_seal_rank_p50, first_seal_rank_p90,
        metadata_bytes_per_occurrence, fallback_bytes_per_occurrence,
        total_bytes_per_occurrence, complete_vector_seal_fraction,
        mean_radius_ulps, p90_radius_ulps
        """,
        1,
        "Per-layer difficulty",
    ),
    _schema(
        "T10",
        "T10_expert_difficulty.csv",
        """
        layer, expert, occurrences, routing_share, gate_u_rank16,
        up_u_rank16, down_u_rank16, first_seal_rank_p50,
        fallback_bytes_per_occurrence, hard_case_fraction
        """,
        1,
        "Per-expert difficulty and routing frequency",
    ),
    _schema(
        "T11",
        "T11_error_budget.csv",
        """
        projection_metric, layer, cumulative_rank, coefficient_precision,
        rows, coeff_error_radius_mean, tail_error_radius_mean,
        arithmetic_error_radius_mean, total_radius_mean,
        coeff_share, tail_share, arithmetic_share,
        rounding_clearance_p10, rounding_clearance_p50,
        rounding_clearance_p90, radius_ulps_p50, radius_ulps_p90
        """,
        1,
        "Error-budget decomposition",
    ),
    _schema(
        "T12",
        "T12_branch_occupancy.csv",
        """
        split, layer, projection, tree_path, cumulative_rank,
        occurrences, occupancy_fraction, unique_sequences,
        validation_cost_mean, test_cost_mean, samples_per_leaf,
        pruned
        """,
        1,
        "Codebook branch occupancy and support",
    ),
    _schema(
        "T13",
        "T13_selector_regret.csv",
        """
        selector, layer, projection, decisions, exact_path_match_fraction,
        top2_path_coverage, oracle_bytes, selected_bytes,
        byte_regret_fraction, p50_regret_bytes, p90_regret_bytes,
        extra_fallback_rows
        """,
        1,
        "Selector quality and regret",
    ),
    _schema(
        "T14",
        "T14_fallback_distribution.csv",
        """
        projection_metric, cumulative_rank, coefficient_precision,
        occurrences, fallback_rows_mean, fallback_rows_p50,
        fallback_rows_p90, fallback_rows_p99,
        fallback_bytes_mean, fallback_bytes_p90,
        zero_fallback_occurrence_fraction
        """,
        2,
        "Exact residual-row fallback distribution",
    ),
    _schema(
        "T15",
        "T15_traffic_pcie.csv",
        """
        method, selector, codec, cumulative_rank, coefficient_precision,
        basis_bytes, coefficient_bytes, radius_bytes, preview_bytes,
        exact_row_bytes, total_bytes, fraction_of_full_residual,
        overfetch_factor, serialized_ms_20gbps, serialized_ms_50gbps,
        serialized_ms_60gbps, assumed_overlap_ms, blocking_ms_20gbps,
        blocking_ms_50gbps, blocking_ms_60gbps
        """,
        2,
        "Traffic and PCIe model",
    ),
    _schema(
        "T16",
        "T16_compute_timing.csv",
        """
        stage, projection, cumulative_rank, coefficient_precision,
        macs, scalar_ops, bytes_read_vram, bytes_read_host,
        kernel_or_call_count, cpu_ms_measured, gpu_ms_measured,
        h2d_ms_measured, sync_ms_measured, samples, timing_status
        """,
        2,
        "Compute and measured timing",
    ),
    _schema(
        "T17",
        "T17_action_break_even.csv",
        """
        current_stage, projection, candidate_action, decisions_selected,
        selection_fraction, predicted_cost_bytes_equivalent,
        actual_cost_bytes_equivalent, bytes_saved_vs_exact_rows,
        bytes_saved_vs_next_rank, oracle_action_match_fraction
        """,
        2,
        "Break-even action decisions",
    ),
    _schema(
        "T18",
        "T18_memory_footprint.csv",
        """
        location, component, bytes, mib, gib, resident_or_streamed,
        scales_with_layers, scales_with_experts, scales_with_context,
        notes
        """,
        2,
        "Memory footprint",
    ),
    _schema(
        "T19",
        "T19_throughput_projection.csv",
        """
        scenario, compute_ms, rank_eval_ms, selector_ms, h2d_total_ms,
        h2d_blocking_ms, exact_row_compute_ms, other_ms, total_ms,
        projected_tokens_per_second, pcie_gbps, overlap_policy,
        relative_to_cpu_repair, relative_to_hypothetical_all_resident_q8,
        measured_or_modeled
        """,
        2,
        "Throughput projection",
    ),
    _schema(
        "T20",
        "T20_soundness_audit.csv",
        """
        check, projection, codec, method, rank, precision,
        cases, failures, worst_violation, status, notes
        """,
        2,
        "Soundness and failure audit",
    ),
    _schema(
        "T21",
        "T21_hard_cases.csv",
        """
        sample_id, sequence_id, token_position, layer, expert, projection,
        codec, tree_path, rank, precision, activation_norm, x_perp_norm,
        rho, centre, radius, radius_ulps, rounding_clearance,
        coeff_error, tail_error, arithmetic_error,
        selected_fallback_rows, fallback_bytes, reference_value_summary
        """,
        3,
        "Hard cases",
    ),
    _schema(
        "T22",
        "T22_generalization.csv",
        """
        split, prompt_domain, context_bucket, routing_frequency_bucket,
        projection_metric, rank, precision, unresolved_fraction,
        complete_vector_seal_fraction, total_bytes_per_occurrence,
        sequences, occurrences
        """,
        3,
        "Generalization slices",
    ),
)


TABLE_SCHEMAS: Mapping[str, TableSchema] = MappingProxyType(
    {schema.table_id: schema for schema in _TABLE_SCHEMA_SEQUENCE}
)
"""All mandatory schemas, in T00--T22 order."""

TABLE_FILENAMES: Mapping[str, str] = MappingProxyType(
    {table_id: schema.filename for table_id, schema in TABLE_SCHEMAS.items()}
)

SCHEMAS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {table_id: schema.columns for table_id, schema in TABLE_SCHEMAS.items()}
)
"""Column-only compatibility view of :data:`TABLE_SCHEMAS`."""

MANDATORY_TABLE_IDS: tuple[str, ...] = tuple(TABLE_SCHEMAS)


# These are schema semantics, not observations.  Only unambiguous units are
# listed; model-value quantities are deliberately not assigned a physical unit.
_EXPLICIT_COLUMN_UNITS = MappingProxyType(
    {
        "model_bytes": "bytes",
        "gpu_vram_bytes": "bytes",
        "ram_bytes": "bytes",
        "measured_h2d_gbps": "GB/s",
        "encoded_bytes": "bytes",
        "bits_per_weight": "bits/weight",
        "file_offset": "bytes",
        "base_encoded_bytes": "bytes",
        "residual_encoded_bytes": "bytes",
        "metadata_bytes_per_occurrence": "bytes/occurrence",
        "fallback_bytes_per_occurrence": "bytes/occurrence",
        "total_bytes_per_occurrence": "bytes/occurrence",
        "oracle_bytes": "bytes",
        "selected_bytes": "bytes",
        "p50_regret_bytes": "bytes",
        "p90_regret_bytes": "bytes",
        "fallback_bytes_mean": "bytes",
        "fallback_bytes_p90": "bytes",
        "basis_bytes": "bytes",
        "coefficient_bytes": "bytes",
        "radius_bytes": "bytes",
        "preview_bytes": "bytes",
        "exact_row_bytes": "bytes",
        "total_bytes": "bytes",
        "bytes_read_vram": "bytes",
        "bytes_read_host": "bytes",
        "predicted_cost_bytes_equivalent": "bytes-equivalent",
        "actual_cost_bytes_equivalent": "bytes-equivalent",
        "bytes_saved_vs_exact_rows": "bytes",
        "bytes_saved_vs_next_rank": "bytes",
        "bytes": "bytes",
        "mib": "MiB",
        "gib": "GiB",
        "fallback_bytes": "bytes",
        "projected_tokens_per_second": "tokens/s",
        "pcie_gbps": "GB/s",
        "macs": "MACs",
        "scalar_ops": "operations",
    }
)


def resolve_schema(table: str | TableSchema) -> TableSchema:
    """Resolve a table ID, filename, stem, or schema object.

    Resolution is case-insensitive for strings.  Paths are intentionally not
    accepted as table names; callers supply the output directory separately.
    """

    if isinstance(table, TableSchema):
        known = TABLE_SCHEMAS.get(table.table_id)
        if known != table:
            raise KeyError(f"unknown or modified diagnostic schema: {table.table_id}")
        return known
    if not isinstance(table, str):
        raise TypeError("table must be a table ID, filename, stem, or TableSchema")

    key = table.strip().casefold()
    if not key:
        raise KeyError("diagnostic table name cannot be empty")
    for schema in TABLE_SCHEMAS.values():
        if key in {
            schema.table_id.casefold(),
            schema.filename.casefold(),
            Path(schema.filename).stem.casefold(),
        }:
            return schema
    raise KeyError(f"unknown diagnostic table: {table!r}")


def validate_columns(
    table: str | TableSchema,
    columns: Iterable[Any],
    *,
    require_order: bool = True,
) -> tuple[str, ...]:
    """Validate column names and return them as a tuple.

    By default, both membership and order must exactly match the specification.
    ``require_order=False`` is useful for mapping rows, whose key order has no
    semantic meaning; missing, extra, and duplicate names are still rejected.
    """

    schema = resolve_schema(table)
    actual = tuple(columns)
    expected = schema.columns

    duplicates = tuple(
        dict.fromkeys(column for column in actual if actual.count(column) > 1)
    )
    missing = tuple(column for column in expected if column not in actual)
    extra = tuple(column for column in actual if column not in expected)
    order_mismatch = (
        require_order
        and not missing
        and not extra
        and not duplicates
        and actual != expected
    )
    if missing or extra or duplicates or order_mismatch:
        details: list[str] = []
        if missing:
            details.append(f"missing={missing!r}")
        if extra:
            details.append(f"extra={extra!r}")
        if duplicates:
            details.append(f"duplicates={duplicates!r}")
        if order_mismatch:
            details.append("columns are not in the specified order")
        raise TableSchemaError(
            f"{schema.table_id} column mismatch: {'; '.join(details)}"
        )
    return actual


def validate_table(
    table: str | TableSchema,
    frame: pd.DataFrame,
    *,
    require_order: bool = True,
) -> pd.DataFrame:
    """Validate a DataFrame without modifying it."""

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    validate_columns(table, frame.columns, require_order=require_order)
    return frame


def empty_table(table: str | TableSchema) -> pd.DataFrame:
    """Return a zero-row DataFrame with the exact mandatory columns."""

    schema = resolve_schema(table)
    return pd.DataFrame(columns=list(schema.columns))


def _rows_to_frame(table: str | TableSchema, rows: Rows) -> pd.DataFrame:
    schema = resolve_schema(table)
    if rows is None:
        return empty_table(schema)
    if isinstance(rows, pd.DataFrame):
        validate_table(schema, rows)
        return rows.copy()
    if isinstance(rows, Mapping):
        row_list = [rows]
    else:
        row_list = list(rows)
    if not row_list:
        return empty_table(schema)
    if any(not isinstance(row, Mapping) for row in row_list):
        raise TypeError("rows must contain mapping objects")
    for index, row in enumerate(row_list):
        try:
            validate_columns(schema, row.keys(), require_order=False)
        except TableSchemaError as error:
            raise TableSchemaError(f"row {index}: {error}") from error
    # Explicit ordering prevents mapping insertion order from affecting the CSV.
    return pd.DataFrame.from_records(row_list, columns=list(schema.columns))


def table_path(tables_dir: PathLike, table: str | TableSchema) -> Path:
    """Return the canonical path of one diagnostic table."""

    schema = resolve_schema(table)
    return Path(tables_dir) / schema.filename


def _atomic_write_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            frame.to_csv(temporary, index=False, lineterminator="\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass


def write_rows_atomic(
    tables_dir: PathLike,
    table: str | TableSchema,
    rows: Rows,
) -> Path:
    """Validate and atomically replace one table with the supplied rows.

    ``rows=None`` and an empty iterable write a header-only table.  They do not
    create a placeholder row.
    """

    schema = resolve_schema(table)
    frame = _rows_to_frame(schema, rows)
    destination = table_path(tables_dir, schema)
    _atomic_write_frame(destination, frame)
    return destination


def write_table(
    table: str | TableSchema,
    rows: Rows,
    tables_dir: PathLike,
) -> Path:
    """Table-first spelling of :func:`write_rows_atomic`."""

    return write_rows_atomic(tables_dir, table, rows)


write_table_atomic = write_rows_atomic


def read_table(
    tables_dir: PathLike,
    table: str | TableSchema,
    **read_csv_kwargs: Any,
) -> pd.DataFrame:
    """Read a diagnostic CSV and verify its exact ordered schema."""

    schema = resolve_schema(table)
    path = table_path(tables_dir, schema)
    frame = pd.read_csv(path, **read_csv_kwargs)
    validate_table(schema, frame)
    return frame


def append_rows_atomic(
    tables_dir: PathLike,
    table: str | TableSchema,
    rows: Rows,
) -> Path:
    """Append supplied rows by atomically replacing the complete CSV.

    This helper is intended for modest diagnostic tables.  It provides atomic
    replacement, not a cross-process transaction; concurrent writers should be
    serialized by the run orchestrator.
    """

    schema = resolve_schema(table)
    additions = _rows_to_frame(schema, rows)
    path = table_path(tables_dir, schema)
    if path.exists():
        current = read_table(tables_dir, schema)
    else:
        current = empty_table(schema)
    combined = pd.concat([current, additions], ignore_index=True)
    return write_rows_atomic(tables_dir, schema, combined)


def create_all_tables(
    tables_dir: PathLike,
    *,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Ensure every T00--T22 CSV exists with its exact header.

    Existing files are preserved and schema-validated unless ``overwrite`` is
    true.  New or overwritten files contain zero data rows, which honestly
    represents an unavailable/blocked stage.
    """

    directory = Path(tables_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for schema in TABLE_SCHEMAS.values():
        path = table_path(directory, schema)
        if path.exists() and not overwrite:
            header = pd.read_csv(path, nrows=0)
            validate_table(schema, header)
        else:
            write_rows_atomic(directory, schema, None)
        paths[schema.table_id] = path
    return paths


def units_for_schema(table: str | TableSchema) -> dict[str, str]:
    """Return unambiguous per-column units for a schema.

    Fractions, ratios, milliseconds, ranks, counts, and ULP fields follow
    consistent name-based conventions.  Columns with model-value-dependent
    units are omitted instead of being guessed.
    """

    schema = resolve_schema(table)
    units: dict[str, str] = {}
    for column in schema.columns:
        if column in _EXPLICIT_COLUMN_UNITS:
            units[column] = _EXPLICIT_COLUMN_UNITS[column]
        elif "_ms_" in column or column.endswith("_ms"):
            units[column] = "ms"
        elif column.endswith("_gbps"):
            units[column] = "GB/s"
        elif column.endswith("_ulps") or column.startswith("ulp_"):
            units[column] = "ULP"
        elif (
            column.endswith("_fraction")
            or column.endswith("_share")
            or column.endswith("_ratio")
            or "_fraction_" in column
        ):
            units[column] = "fraction [0,1]"
        elif column.endswith("_rank") or column in {
            "rank",
            "cumulative_rank",
            "first_seal_rank_p50",
            "first_seal_rank_p90",
        }:
            units[column] = "rank"
        elif column.endswith("_precision") or column == "precision":
            units[column] = "bits"
    return units


def _normalise_annotations(
    values: Mapping[str, str] | None,
) -> dict[str, str]:
    if values is None:
        return {}
    normalised: dict[str, str] = {}
    for table, value in values.items():
        schema = resolve_schema(table)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"annotation for {schema.table_id} must be a non-empty string"
            )
        normalised[schema.table_id] = value.strip()
    return normalised


def _csv_row_count(path: Path, schema: TableSchema) -> int:
    header = pd.read_csv(path, nrows=0)
    validate_table(schema, header)
    count = 0
    for chunk in pd.read_csv(path, chunksize=100_000):
        validate_table(schema, chunk)
        count += len(chunk)
    return count


def summarize_availability(
    tables_dir: PathLike,
    *,
    evidence_kinds: Mapping[str, str] | None = None,
    units: Mapping[str, str] | None = None,
    strict: bool = True,
) -> pd.DataFrame:
    """Summarize table presence, row counts, units, and evidence status.

    ``evidence_kinds`` must be supplied by the producer for populated tables
    (for example ``"measured"``, ``"derived"``, or ``"modeled"``).  If it is
    omitted, populated tables are marked ``"unspecified"`` rather than guessed.
    Missing and header-only tables are always marked ``"unavailable"``, even if
    an annotation was supplied.

    The returned columns are:

    ``table_id, filename, tier, title, row_count, availability,
    evidence_kind, units``.
    """

    directory = Path(tables_dir)
    evidence = _normalise_annotations(evidence_kinds)
    unit_overrides = _normalise_annotations(units)
    records: list[dict[str, Any]] = []

    for schema in TABLE_SCHEMAS.values():
        path = table_path(directory, schema)
        row_count: int | None
        if not path.exists():
            row_count = 0
            availability = "missing"
        else:
            try:
                row_count = _csv_row_count(path, schema)
                availability = "available" if row_count else "unavailable"
            except (
                OSError,
                UnicodeError,
                pd.errors.EmptyDataError,
                pd.errors.ParserError,
                TableSchemaError,
            ):
                if strict:
                    raise
                row_count = None
                availability = "invalid"

        if availability == "available":
            evidence_kind = evidence.get(schema.table_id, "unspecified")
        else:
            evidence_kind = "unavailable"

        default_units = json.dumps(
            units_for_schema(schema),
            sort_keys=True,
            separators=(",", ":"),
        )
        records.append(
            {
                "table_id": schema.table_id,
                "filename": schema.filename,
                "tier": schema.tier,
                "title": schema.title,
                "row_count": row_count,
                "availability": availability,
                "evidence_kind": evidence_kind,
                "units": unit_overrides.get(schema.table_id, default_units),
            }
        )

    return pd.DataFrame.from_records(
        records,
        columns=[
            "table_id",
            "filename",
            "tier",
            "title",
            "row_count",
            "availability",
            "evidence_kind",
            "units",
        ],
    )


__all__ = [
    "MANDATORY_TABLE_IDS",
    "SCHEMAS",
    "TABLE_FILENAMES",
    "TABLE_SCHEMAS",
    "TableSchema",
    "TableSchemaError",
    "append_rows_atomic",
    "create_all_tables",
    "empty_table",
    "read_table",
    "resolve_schema",
    "summarize_availability",
    "table_path",
    "units_for_schema",
    "validate_columns",
    "validate_table",
    "write_rows_atomic",
    "write_table",
    "write_table_atomic",
]
