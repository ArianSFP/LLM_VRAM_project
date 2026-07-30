"""Lossless supplemental tables from authenticated screening evidence.

This module complements :mod:`postprocess_screening` without changing its
outputs or any immutable checkpoint.  It is deliberately limited to results
that can be reconstructed exactly from completed, SHA-256-authenticated group
checkpoints and the authenticated compact trace.

In particular, half-open row ranges are decoded back to exact unresolved-row
sets.  That makes gate/up unions and per-row first-seal waterfalls derivable.
Physical NVMe traffic, routed down-projection aggregates, and unrecorded
action timings remain unavailable.  Memory rows are emitted only from an
explicit, versioned residency-assumptions file; no residency is inferred from
the resolved experiment configuration.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import sqlite3
import sys
import tempfile
from typing import Any

import numpy as np

from .accounting import ORACLE_ACTIONS
from .study_tables import COMMON_KEYS, write_study_rows
from .trace_v2 import TraceDataset


CONFIG_FIELDS = (
    "split",
    "codec",
    "basis_method",
    "rank",
    "coefficient_precision",
    "target_dtype",
)
OUTPUT_TABLES = (
    "first_seal_waterfall.csv",
    "gate_up_joint_sealing.csv",
    "down_expert_sealing.csv",
    "routing_weight_strata.csv",
    "activation_norm_strata.csv",
    "context_strata.csv",
    "oracle_actions.csv",
    "memory_footprint.csv",
)
CUSTOM_OUTPUT_TABLES = (
    "configuration_grades.csv",
    "ideal_vs_deployable.csv",
    "seal_deficit_detail.csv",
    "seal_deficit_by_rank.csv",
    "seal_deficit_overall_by_rank.csv",
    "traffic_distribution_detail.csv",
    "traffic_distribution_summary.csv",
    "fallback_bytes_per_token.csv",
    "memory_footprint_evidence.csv",
)
AVAILABILITY_COLUMNS = COMMON_KEYS + (
    "artifact",
    "status",
    "reason",
    "source",
)
CONFIGURATION_GRADE_COLUMNS = COMMON_KEYS + (
    "sequence_id",
    "token_position",
    "layer",
    "expert",
    "projection",
    "bound_grade",
    "metadata_grade",
    "source_result",
)
IDEAL_COMPARISON_COLUMNS = COMMON_KEYS + (
    "sequence_id",
    "token_position",
    "layer",
    "expert",
    "projection",
    "deployable_bound_grade",
    "deployable_metadata_grade",
    "ideal_bound_grade",
    "ideal_definition",
    "ideal_source_coefficient_precision",
    "deployable_rows_unresolved",
    "ideal_rows_unresolved",
    "unresolved_row_delta",
    "deployable_total_repair_bytes",
    "ideal_total_repair_bytes",
    "repair_byte_delta",
    "deployable_complete_vector_sealed",
    "ideal_complete_vector_sealed",
    "ideal_interval_misses",
    "ideal_sealed_value_mismatches",
)
SEAL_DEFICIT_DETAIL_COLUMNS = COMMON_KEYS + (
    "bound_grade",
    "metadata_grade",
    "sequence_id",
    "token_position",
    "context_length",
    "prompt_domain",
    "layer",
    "expert",
    "projection",
    "row_index",
    "w0_sha256",
    "residual_sha256",
    "activation_sha256",
    "exact_reference",
    "target_bits",
    "target_value",
    "target_cell_lower",
    "target_cell_upper",
    "target_cell_lower_closed",
    "target_cell_upper_closed",
    "local_ulp",
    "target_cell_width",
    "centre",
    "radius",
    "lower_endpoint",
    "upper_endpoint",
    "lower_endpoint_shortfall",
    "upper_endpoint_overrun",
    "lower_shortfall_ulps",
    "upper_overrun_ulps",
    "lower_shortfall_cell_widths",
    "upper_overrun_cell_widths",
    "max_same_centre_sealable_radius",
    "required_radius_reduction",
    "required_radius_reduction_ulps",
    "required_radius_reduction_cell_widths",
    "centre_wrong_target_cell",
    "radius_shrink_rescuable",
    "lower_boundary_only_violation",
    "upper_boundary_only_violation",
)
SEAL_DEFICIT_AGGREGATE_COLUMNS = COMMON_KEYS + (
    "bound_grade",
    "metadata_grade",
    "layer",
    "projection",
    "occurrences",
    "unresolved_rows",
    "rows_unresolved",
    "centre_correct_cell_count",
    "centre_wrong_cell_count",
    "centre_wrong_fraction",
    "not_rescuable_by_same_centre_radius_shrink_count",
    "endpoint_deficit_absolute_mean",
    "endpoint_deficit_absolute_max",
    "lower_shortfall_ulps_mean",
    "lower_shortfall_ulps_max",
    "upper_overrun_ulps_mean",
    "upper_overrun_ulps_max",
    "endpoint_deficit_local_ulps_mean",
    "endpoint_deficit_local_ulps_p50",
    "endpoint_deficit_local_ulps_p50_lower_bound",
    "endpoint_deficit_local_ulps_p50_upper_bound",
    "endpoint_deficit_local_ulps_p90",
    "endpoint_deficit_local_ulps_p90_lower_bound",
    "endpoint_deficit_local_ulps_p90_upper_bound",
    "endpoint_deficit_local_ulps_p95",
    "endpoint_deficit_local_ulps_p95_lower_bound",
    "endpoint_deficit_local_ulps_p95_upper_bound",
    "endpoint_deficit_local_ulps_p99",
    "endpoint_deficit_local_ulps_p99_lower_bound",
    "endpoint_deficit_local_ulps_p99_upper_bound",
    "endpoint_deficit_local_ulps_max",
    "endpoint_deficit_cell_widths_mean",
    "endpoint_deficit_cell_widths_max",
    "same_centre_required_radius_reduction_ulps_mean",
    "same_centre_required_radius_reduction_ulps_max",
    "centre_distance_to_target_cell_ulps_mean",
    "centre_distance_to_target_cell_ulps_max",
    "required_radius_reduction_fraction_mean",
    "required_radius_reduction_fraction_max",
    "quantile_kind",
    "quantile_method",
    "histogram_bin_start_log2",
    "histogram_bin_width_log2",
    "histogram_bin_count",
    "histogram_underflow_count",
    "histogram_overflow_count",
    "histogram_nonfinite_count",
    "within_0_25_ulp_count",
    "fraction_within_0_25_ulp",
    "within_0_5_ulp_count",
    "fraction_within_0_5_ulp",
    "within_1_ulp_count",
    "fraction_within_1_ulp",
    "within_2_ulp_count",
    "fraction_within_2_ulp",
    "within_4_ulp_count",
    "fraction_within_4_ulp",
    "within_8_ulp_count",
    "fraction_within_8_ulp",
    "previous_rank",
    "comparable_unresolved_rows",
    "deficit_reduction_from_previous_rank_ulps_mean",
    "deficit_reduction_from_previous_rank_ulps_min",
    "deficit_reduction_from_previous_rank_ulps_max",
    "improved_count",
    "unchanged_count",
    "worsened_count",
    "improved_fraction",
    "worsened_fraction",
)
SEAL_DEFICIT_OVERALL_COLUMNS = COMMON_KEYS + (
    "bound_grade",
    "metadata_grade",
    "projection",
    "projection_rollup",
    "source_projections",
    "layers",
    "occurrences",
) + SEAL_DEFICIT_AGGREGATE_COLUMNS[
    SEAL_DEFICIT_AGGREGATE_COLUMNS.index("unresolved_rows") :
]
TRAFFIC_DETAIL_COLUMNS = COMMON_KEYS + (
    "bound_grade",
    "metadata_grade",
    "aggregation_level",
    "sequence_id",
    "token_position",
    "prompt_domain",
    "context_length",
    "layer",
    "expert",
    "projection",
    "projection_occurrences",
    "selected_expert_occurrences",
    "layers",
    "metadata_bytes",
    "fallback_only_bytes",
    "metadata_plus_fallback_bytes",
)
TRAFFIC_SUMMARY_COLUMNS = COMMON_KEYS + (
    "bound_grade",
    "metadata_grade",
    "aggregation_level",
    "projection",
    "groups",
    "fallback_only_bytes_mean",
    "fallback_only_bytes_p50",
    "fallback_only_bytes_p90",
    "fallback_only_bytes_p95",
    "fallback_only_bytes_p99",
    "fallback_only_bytes_max",
    "metadata_plus_fallback_bytes_mean",
    "metadata_plus_fallback_bytes_p50",
    "metadata_plus_fallback_bytes_p90",
    "metadata_plus_fallback_bytes_p95",
    "metadata_plus_fallback_bytes_p99",
    "metadata_plus_fallback_bytes_max",
)
FALLBACK_PER_TOKEN_COLUMNS = COMMON_KEYS + (
    "bound_grade",
    "metadata_grade",
    "sequence_id",
    "token_position",
    "prompt_domain",
    "context_length",
    "layers",
    "selected_expert_occurrences",
    "projection_occurrences",
    "metadata_bytes",
    "fallback_only_bytes",
    "metadata_plus_fallback_bytes",
)
MEMORY_EVIDENCE_COLUMNS = COMMON_KEYS + (
    "residency_scenario",
    "component",
    "bytes",
    "evidence_kind",
    "source",
    "residency",
    "semantic_note",
    "assumptions_sha256",
)
SEAL_DEFICIT_RANKS = (0, 4, 8, 16, 32, 64)
SEAL_DEFICIT_GEOMETRY_SCHEMA = "rankbounds-unresolved-row-geometry-v1"
_SEAL_DEFICIT_STAT_FIELDS = (
    "count",
    "finite_count",
    "mean",
    "p10",
    "p50",
    "p90",
    "p95",
    "p99",
    "maximum",
    "minimum",
)
_SEAL_DEFICIT_STAT_NAMES = (
    "endpoint_deficit_absolute",
    "endpoint_deficit_local_ulps",
    "endpoint_deficit_cell_widths",
    "lower_endpoint_overrun_local_ulps",
    "upper_endpoint_overrun_local_ulps",
    "same_centre_required_radius_reduction_local_ulps",
    "centre_distance_to_target_cell_local_ulps",
    "required_radius_reduction_fraction",
)
_SEAL_DEFICIT_THRESHOLD_LABELS = (
    "0.25",
    "0.5",
    "1",
    "2",
    "4",
    "8",
    "16",
    "32",
    "64",
    "256",
    "1024",
    "1e+06",
)
_SEAL_DEFICIT_MEAN_EXTREMA_TOLERANCE_ULPS = 4
MEMORY_COMPONENT_FIELDS = (
    "q8fp2_base_bytes",
    "non_expert_backbone_bytes",
    "basis_bytes",
    "coefficient_bytes",
    "radius_bytes",
    "selector_bytes",
    "mask_index_bytes",
    "kv_cache_bytes",
    "scratch_bytes",
)
TWELVE_GIB = 12 * 1024**3
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MEMORY_ASSUMPTIONS_SCHEMA = "rankbounds-memory-residency-assumptions-v1"
MEMORY_SCENARIO_IDS = (
    "all_metadata_streamed_cold",
    "measured_hot_expert_cache",
    "currently_prefetched_experts_only",
    "layer_shared_basis_resident_expert_coefficients_streamed",
    "layer_shared_basis_and_hot_expert_coefficients_resident",
)
DOWN_AGGREGATE_CHECKPOINT_FORMAT = (
    "rankbounds-down-aggregate-checkpoint-v1"
)
DOWN_AGGREGATE_SUMMARY_FORMAT = "rankbounds-down-aggregate-summary-v1"
DOWN_AGGREGATE_BOUND_EVALUATOR = (
    "prepared_bounds_norm_identity_exact_zero_ideal_control_v4"
)
HARD_WORKING_SET_LIMIT_BYTES = 21 * 1024**3
WORKING_SET_TARGET_BYTES = 4 * 1024**3
_SQLITE_CACHE_KIB = 64 * 1024


class SupplementalPostprocessError(ValueError):
    """Raised when supposedly completed evidence is corrupt or inconsistent."""


@dataclass(frozen=True, slots=True)
class _Context:
    run_dir: Path
    resolved: dict[str, Any]
    provenance: dict[str, Any]
    summary: dict[str, Any]
    run_id: str
    model_sha256: str
    trace_sha256: str
    evidence_grade: str
    source_evidence_grade: str
    target_dtype: str
    sequence_splits: Mapping[str, str]
    trace_manifest: Path
    diagnostic_partial: bool


@dataclass(frozen=True, slots=True)
class _Completed:
    split: str
    codec: str
    manifest_path: Path
    checkpoint_key: str
    result_path: Path
    result_relative_path: str
    entry: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class _TraceOccurrence:
    sample_id: str
    prompt_domain: str
    context_length: int
    active_slot: int
    routing_weight: float
    gate_up_norm: float
    down_norm: float


@dataclass(frozen=True, slots=True)
class _MemoryAssumptions:
    path: Path
    sha256: str
    fixed: Mapping[str, Any]
    gguf: Mapping[str, Any]
    cache_policy: Mapping[str, Any]
    scenarios: tuple[Mapping[str, Any], ...]
    fit_limit_bytes: int
    fit_policy: str


def _working_set_bytes() -> int | None:
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = (
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                )

            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            process = ctypes.windll.kernel32.GetCurrentProcess()
            if not ctypes.windll.psapi.GetProcessMemoryInfo(
                process,
                ctypes.byref(counters),
                counters.cb,
            ):
                return None
            return int(counters.WorkingSetSize)
        except (AttributeError, OSError, ValueError):
            return None
    statm = Path("/proc/self/statm")
    if statm.is_file():
        try:
            resident_pages = int(
                statm.read_text(encoding="ascii").split()[1]
            )
            return resident_pages * int(os.sysconf("SC_PAGE_SIZE"))
        except (IndexError, OSError, ValueError):
            return None
    return None


def _guard_working_set(stage: str) -> None:
    working_set = _working_set_bytes()
    if (
        working_set is not None
        and working_set >= HARD_WORKING_SET_LIMIT_BYTES
    ):
        raise SupplementalPostprocessError(
            "supplemental post-processing working set reached "
            f"{working_set} bytes during {stage}; hard limit is "
            f"{HARD_WORKING_SET_LIMIT_BYTES} bytes"
        )


class _ObservationStore(Sequence[dict[str, Any]]):
    """Disk-backed, reiterable normalized observations."""

    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        self.connection = sqlite3.connect(self.path)
        self.connection.execute("PRAGMA journal_mode=OFF")
        self.connection.execute("PRAGMA synchronous=OFF")
        self.connection.execute("PRAGMA temp_store=FILE")
        self.connection.execute(
            f"PRAGMA cache_size=-{_SQLITE_CACHE_KIB}"
        )
        self.connection.execute(
            "CREATE TABLE observations ("
            "id INTEGER PRIMARY KEY, "
            "unique_key BLOB NOT NULL UNIQUE, "
            "payload BLOB NOT NULL)"
        )
        self._count = 0
        self._group_number = 0

    def append(
        self,
        record: Mapping[str, Any],
        *,
        unique_key: tuple[object, ...],
    ) -> None:
        try:
            self.connection.execute(
                "INSERT INTO observations(unique_key, payload) VALUES (?, ?)",
                (
                    sqlite3.Binary(
                        pickle.dumps(unique_key, protocol=5)
                    ),
                    sqlite3.Binary(pickle.dumps(dict(record), protocol=5)),
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise SupplementalPostprocessError(
                "duplicate occurrence/configuration in completed evidence: "
                f"{unique_key}"
            ) from exc
        self._count += 1

    def commit(self) -> None:
        self.connection.commit()

    def __len__(self) -> int:
        return self._count

    def __iter__(self):
        cursor = self.connection.execute(
            "SELECT id, payload FROM observations ORDER BY id"
        )
        for row_id, payload in cursor:
            record = pickle.loads(payload)
            record["_observation_store_id"] = int(row_id)
            yield record

    def __getitem__(self, index):
        if isinstance(index, slice):
            return list(self)[index]
        normalized = int(index)
        if normalized < 0:
            normalized += self._count
        row = self.connection.execute(
            "SELECT payload FROM observations WHERE id = ?",
            (normalized + 1,),
        ).fetchone()
        if row is None:
            raise IndexError(index)
        record = pickle.loads(row[0])
        record["_observation_store_id"] = normalized + 1
        return record

    def get(self, row_id: int) -> dict[str, Any]:
        row = self.connection.execute(
            "SELECT payload FROM observations WHERE id = ?",
            (int(row_id),),
        ).fetchone()
        if row is None:
            raise KeyError(row_id)
        record = pickle.loads(row[0])
        record["_observation_store_id"] = int(row_id)
        return record

    def close(self) -> None:
        self.connection.close()

    def view(
        self,
        *,
        fields: Sequence[str] | None = None,
        predicate=None,
    ) -> "_ObservationView":
        return _ObservationView(
            self,
            fields=None if fields is None else tuple(fields),
            predicate=predicate,
        )


class _ObservationView(Sequence[dict[str, Any]]):
    def __init__(
        self,
        store: _ObservationStore,
        *,
        fields: tuple[str, ...] | None,
        predicate,
    ) -> None:
        self.store = store
        self.fields = fields
        self.predicate = predicate

    def _project(
        self, record: dict[str, Any]
    ) -> dict[str, Any] | None:
        if self.predicate is not None and not self.predicate(record):
            return None
        if self.fields is None:
            return record
        output = {field: record[field] for field in self.fields}
        output["_observation_store_id"] = record[
            "_observation_store_id"
        ]
        return output

    def __iter__(self):
        for record in self.store:
            projected = self._project(record)
            if projected is not None:
                yield projected

    def get(self, row_id: int) -> dict[str, Any]:
        projected = self._project(self.store.get(row_id))
        if projected is None:
            raise KeyError(row_id)
        return projected

    def __len__(self) -> int:
        if self.predicate is None:
            return len(self.store)
        return sum(1 for _ in self)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return list(self)[index]
        normalized = int(index)
        if normalized < 0:
            normalized += len(self)
        for position, record in enumerate(self):
            if position == normalized:
                return record
        raise IndexError(index)


class _SpilledGroups:
    """Group observation IDs on disk and decode only one group at a time."""

    def __init__(self, records, key) -> None:
        self.records = records
        self.store = (
            records
            if isinstance(records, (_ObservationStore, _RowSpool))
            else records.store
        )
        self.store._group_number += 1
        self.table = f"spilled_groups_{self.store._group_number}"
        self.store.connection.execute(
            f"CREATE TEMP TABLE {self.table} ("
            "group_id INTEGER NOT NULL, observation_id INTEGER NOT NULL)"
        )
        keys: list[tuple[object, ...]] = []
        key_ids: dict[tuple[object, ...], int] = {}
        batch: list[tuple[int, int]] = []
        source_records = (
            records.iter_with_ids()
            if isinstance(records, _RowSpool)
            else records
        )
        for record in source_records:
            group_key = tuple(key(record))
            group_id = key_ids.get(group_key)
            if group_id is None:
                group_id = len(keys)
                key_ids[group_key] = group_id
                keys.append(group_key)
            batch.append(
                (
                    group_id,
                    int(
                        record["_row_spool_id"]
                        if isinstance(records, _RowSpool)
                        else record["_observation_store_id"]
                    ),
                )
            )
            if len(batch) >= 4096:
                self.store.connection.executemany(
                    f"INSERT INTO {self.table} VALUES (?, ?)",
                    batch,
                )
                batch.clear()
            if len(batch) % 1024 == 0:
                _guard_working_set(f"building {self.table}")
        if batch:
            self.store.connection.executemany(
                f"INSERT INTO {self.table} VALUES (?, ?)",
                batch,
            )
        self.store.connection.execute(
            f"CREATE INDEX {self.table}_group_id "
            f"ON {self.table}(group_id, observation_id)"
        )
        self.keys = keys

    def items(self, *, sorted_keys: bool = False):
        ordered = (
            sorted(enumerate(self.keys), key=lambda item: item[1])
            if sorted_keys
            else enumerate(self.keys)
        )
        try:
            for group_id, key in ordered:
                identifiers = self.store.connection.execute(
                    f"SELECT observation_id FROM {self.table} "
                    "WHERE group_id = ? ORDER BY observation_id",
                    (group_id,),
                )
                records = [
                    self.records.get(int(row_id))
                    for (row_id,) in identifiers
                ]
                _guard_working_set(f"decoding one group from {self.table}")
                yield key, records
                del records
        finally:
            self.store.connection.execute(
                f"DROP TABLE IF EXISTS {self.table}"
            )

    def streaming_items(self, *, sorted_keys: bool = False):
        ordered = (
            sorted(enumerate(self.keys), key=lambda item: item[1])
            if sorted_keys
            else enumerate(self.keys)
        )
        active_records = None
        try:
            for group_id, key in ordered:
                identifiers = self.store.connection.execute(
                    f"SELECT observation_id FROM {self.table} "
                    "WHERE group_id = ? ORDER BY observation_id",
                    (group_id,),
                )

                def records(cursor=identifiers):
                    try:
                        for (row_id,) in cursor:
                            yield self.records.get(int(row_id))
                    finally:
                        cursor.close()

                active_records = records()
                try:
                    yield key, active_records
                finally:
                    active_records.close()
                    active_records = None
        finally:
            if active_records is not None:
                active_records.close()
            self.store.connection.execute(
                f"DROP TABLE IF EXISTS {self.table}"
            )

    def values(self):
        for _, records in self.items():
            yield records


class _RowSpool(Sequence[dict[str, object]]):
    """Disk-backed rows for high-cardinality output tables."""

    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        self.connection = sqlite3.connect(self.path)
        self.connection.execute("PRAGMA journal_mode=OFF")
        self.connection.execute("PRAGMA synchronous=OFF")
        self.connection.execute("PRAGMA temp_store=FILE")
        self.connection.execute(
            f"PRAGMA cache_size=-{_SQLITE_CACHE_KIB}"
        )
        self.connection.execute(
            "CREATE TABLE rows (id INTEGER PRIMARY KEY, payload BLOB NOT NULL)"
        )
        self._count = 0
        self._group_number = 0

    def append(self, row: Mapping[str, object]) -> None:
        self.connection.execute(
            "INSERT INTO rows(payload) VALUES (?)",
            (sqlite3.Binary(pickle.dumps(dict(row), protocol=5)),),
        )
        self._count += 1
        if self._count % 4096 == 0:
            self.connection.commit()
            _guard_working_set(f"spilling rows to {self.path.name}")

    def commit(self) -> None:
        self.connection.commit()

    def __len__(self) -> int:
        return self._count

    def __iter__(self):
        cursor = self.connection.execute(
            "SELECT payload FROM rows ORDER BY id"
        )
        for (payload,) in cursor:
            yield pickle.loads(payload)

    def iter_with_ids(self):
        cursor = self.connection.execute(
            "SELECT id, payload FROM rows ORDER BY id"
        )
        for row_id, payload in cursor:
            row = pickle.loads(payload)
            row["_row_spool_id"] = int(row_id)
            yield row

    def __getitem__(self, index):
        if isinstance(index, slice):
            return list(self)[index]
        normalized = int(index)
        if normalized < 0:
            normalized += self._count
        row = self.connection.execute(
            "SELECT payload FROM rows WHERE id = ?",
            (normalized + 1,),
        ).fetchone()
        if row is None:
            raise IndexError(index)
        return pickle.loads(row[0])

    def get(self, row_id: int) -> dict[str, object]:
        row = self.connection.execute(
            "SELECT payload FROM rows WHERE id = ?",
            (int(row_id),),
        ).fetchone()
        if row is None:
            raise KeyError(row_id)
        return pickle.loads(row[0])

    def close(self) -> None:
        self.connection.close()


class _ScratchResources:
    def __init__(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(
            prefix="rankbounds-supplemental-"
        )
        self.path = Path(self.temporary.name)
        self.stores: list[_ObservationStore | _RowSpool] = []
        self.closed = False

    def add(self, store):
        self.stores.append(store)
        return store

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        for store in reversed(self.stores):
            try:
                store.close()
            except sqlite3.Error:
                pass
        self.temporary.cleanup()

    def __del__(self) -> None:
        try:
            self.close()
        except (OSError, PermissionError):
            pass


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SupplementalPostprocessError(f"required JSON is absent: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SupplementalPostprocessError(
            f"cannot read JSON object: {path}"
        ) from exc
    if not isinstance(value, dict):
        raise SupplementalPostprocessError(
            f"JSON root must be an object: {path}"
        )
    return value


def _mapping(value: object, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SupplementalPostprocessError(f"{name} must be a JSON object")
    return value


def _sequence(value: object, *, name: str) -> Sequence[Any]:
    if not isinstance(value, list):
        raise SupplementalPostprocessError(f"{name} must be a JSON array")
    return value


def _string(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SupplementalPostprocessError(f"{name} must be non-empty text")
    return value


def _integer(
    value: object, *, name: str, minimum: int | None = None
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SupplementalPostprocessError(f"{name} must be an integer")
    result = int(value)
    if minimum is not None and result < minimum:
        raise SupplementalPostprocessError(
            f"{name} must be at least {minimum}"
        )
    return result


def _number(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SupplementalPostprocessError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise SupplementalPostprocessError(f"{name} must be finite")
    return result


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_identity(path: Path) -> tuple[str, str] | None:
    stem = path.stem
    if stem.startswith("validation_"):
        codec = stem.removeprefix("validation_")
        return ("validation", codec) if codec else None
    if stem.startswith("test_selected_"):
        codec = stem.removeprefix("test_selected_")
        return ("test", codec) if codec else None
    if stem.startswith("test_"):
        codec = stem.removeprefix("test_").removeprefix("selected_")
        return ("test", codec) if codec else None
    return None


def _context(
    run_dir: str | Path, *, allow_partial: bool
) -> _Context:
    root = Path(run_dir).resolve()
    if not root.is_dir():
        raise SupplementalPostprocessError(f"run directory is absent: {root}")
    resolved = _load_json(root / "resolved_config.json")
    provenance = _load_json(root / "provenance.json")
    summary_path = root / "summary.json"
    summary = _load_json(summary_path) if summary_path.is_file() else {}

    run_id = _string(resolved.get("run_id"), name="resolved_config.run_id")
    model = _mapping(provenance.get("model"), name="provenance.model")
    traces = _mapping(provenance.get("traces"), name="provenance.traces")
    model_sha = _string(model.get("sha256"), name="provenance.model.sha256")
    trace_sha = _string(
        traces.get("compact_manifest_sha256"),
        name="provenance.traces.compact_manifest_sha256",
    ).lower()
    source_evidence_grade = _string(
        provenance.get("evidence_grade"), name="provenance.evidence_grade"
    )
    target_dtype = _string(
        resolved.get("target_dtype"), name="resolved_config.target_dtype"
    )

    expected_model = resolved.get("expected_model_sha256")
    if expected_model is not None and expected_model != model_sha:
        raise SupplementalPostprocessError(
            "resolved config and provenance disagree on model SHA-256"
        )
    expected_evidence = resolved.get("evidence_grade")
    if (
        expected_evidence is not None
        and expected_evidence != source_evidence_grade
    ):
        raise SupplementalPostprocessError(
            "resolved config and provenance disagree on evidence grade"
        )

    completion_flags = {
        name: summary.get(name) is True
        for name in (
            "complete",
            "validation_complete",
            "test_finalized_after_validation_selection",
        )
    }
    authoritative_complete = all(completion_flags.values())
    if not authoritative_complete and not allow_partial:
        missing = [
            name for name, complete in completion_flags.items() if not complete
        ]
        raise SupplementalPostprocessError(
            "authoritative post-processing requires summary.json with true "
            "completion flags: " + ", ".join(missing)
        )
    for name, expected in (
        ("run_id", run_id),
        ("model_sha256", model_sha),
        ("evidence_grade", source_evidence_grade),
    ):
        declared = summary.get(name)
        if declared is not None and declared != expected:
            raise SupplementalPostprocessError(
                f"summary.{name} disagrees with resolved provenance"
            )
    diagnostic_partial = bool(allow_partial)
    evidence_grade = (
        "diagnostic_partial_non_efficacy"
        if diagnostic_partial
        else source_evidence_grade
    )

    raw_manifest = _string(
        resolved.get("compact_manifest"),
        name="resolved_config.compact_manifest",
    )
    manifest = Path(raw_manifest)
    if not manifest.is_absolute():
        manifest = root / manifest
    manifest = manifest.resolve()
    if not manifest.is_file():
        raise SupplementalPostprocessError(
            f"compact trace manifest is absent: {manifest}"
        )
    if _sha256_file(manifest) != trace_sha:
        raise SupplementalPostprocessError(
            "compact trace manifest SHA-256 disagrees with provenance"
        )

    sequence_splits: dict[str, str] = {}
    split_config = _mapping(
        resolved.get("split_config", {}), name="resolved_config.split_config"
    )
    for split in ("train", "validation", "test"):
        identifiers = split_config.get(split, [])
        for raw_identifier in _sequence(
            identifiers, name=f"resolved_config.split_config.{split}"
        ):
            identifier = _string(
                raw_identifier,
                name=f"resolved_config.split_config.{split} sequence",
            )
            previous = sequence_splits.setdefault(identifier, split)
            if previous != split:
                raise SupplementalPostprocessError(
                    f"sequence {identifier!r} occurs in multiple splits"
                )

    return _Context(
        run_dir=root,
        resolved=resolved,
        provenance=provenance,
        summary=summary,
        run_id=run_id,
        model_sha256=model_sha,
        trace_sha256=trace_sha,
        evidence_grade=evidence_grade,
        source_evidence_grade=source_evidence_grade,
        target_dtype=target_dtype,
        sequence_splits=sequence_splits,
        trace_manifest=manifest,
        diagnostic_partial=diagnostic_partial,
    )


def _completed_results(context: _Context) -> list[_Completed]:
    checkpoint_root = (context.run_dir / "checkpoints").resolve()
    if not checkpoint_root.is_dir():
        raise SupplementalPostprocessError(
            f"checkpoint directory is absent: {checkpoint_root}"
        )
    manifests: list[tuple[Path, str, str]] = []
    for path in sorted(checkpoint_root.glob("*.json")):
        identity = _checkpoint_identity(path)
        if identity is not None:
            manifests.append((path, *identity))
    if not manifests:
        raise SupplementalPostprocessError(
            "no validation/test checkpoint manifests found"
        )

    completed_results: list[_Completed] = []
    for manifest_path, split, codec in manifests:
        manifest = _load_json(manifest_path)
        completed = _mapping(
            manifest.get("completed"), name=f"{manifest_path.name}.completed"
        )
        for checkpoint_key, raw_entry in sorted(completed.items()):
            entry = _mapping(
                raw_entry,
                name=f"{manifest_path.name}.completed[{checkpoint_key!r}]",
            )
            raw_relative = _string(
                entry.get("result_path"),
                name=f"{manifest_path.name}.{checkpoint_key}.result_path",
            )
            relative = Path(raw_relative.replace("\\", "/"))
            if relative.is_absolute() or ".." in relative.parts:
                raise SupplementalPostprocessError(
                    f"unsafe completed-result path: {raw_relative!r}"
                )
            result_path = (checkpoint_root / relative).resolve()
            try:
                result_path.relative_to(checkpoint_root)
            except ValueError as exc:
                raise SupplementalPostprocessError(
                    f"completed result escapes checkpoint root: {raw_relative}"
                ) from exc
            if not result_path.is_file():
                raise SupplementalPostprocessError(
                    f"completed result is absent: {result_path}"
                )
            actual_sha = _sha256_file(result_path)
            declared_sha = _string(
                entry.get("sha256"),
                name=f"{manifest_path.name}.{checkpoint_key}.sha256",
            ).lower()
            if actual_sha != declared_sha:
                raise SupplementalPostprocessError(
                    f"completed-result SHA-256 mismatch: {result_path}"
                )
            completed_results.append(
                _Completed(
                    split=split,
                    codec=codec,
                    manifest_path=manifest_path,
                    checkpoint_key=str(checkpoint_key),
                    result_path=result_path,
                    result_relative_path=result_path.relative_to(
                        context.run_dir
                    ).as_posix(),
                    entry=dict(entry),
                )
            )
    if not completed_results:
        raise SupplementalPostprocessError(
            "checkpoint manifests contain no completed results"
        )
    return completed_results


def _decode_row_set(
    accounting: Mapping[str, Any], *, rows: int, name: str
) -> frozenset[int]:
    declared_count = _integer(
        accounting.get("row_count"), name=f"{name}.row_count", minimum=0
    )
    encoding = accounting.get("row_index_encoding")
    if encoding is None:
        raw_indices = _sequence(
            accounting.get("row_indices"), name=f"{name}.row_indices"
        )
        indices = [
            _integer(value, name=f"{name}.row_indices item", minimum=0)
            for value in raw_indices
        ]
    else:
        if encoding != "half_open_ranges":
            raise SupplementalPostprocessError(
                f"{name}.row_index_encoding is unsupported: {encoding!r}"
            )
        raw_ranges = _sequence(
            accounting.get("row_ranges"), name=f"{name}.row_ranges"
        )
        indices = []
        prior_stop = 0
        for range_number, raw_range in enumerate(raw_ranges):
            pair = _sequence(
                raw_range, name=f"{name}.row_ranges[{range_number}]"
            )
            if len(pair) != 2:
                raise SupplementalPostprocessError(
                    f"{name}.row_ranges[{range_number}] must have two items"
                )
            start = _integer(
                pair[0],
                name=f"{name}.row_ranges[{range_number}][0]",
                minimum=0,
            )
            stop = _integer(
                pair[1],
                name=f"{name}.row_ranges[{range_number}][1]",
                minimum=0,
            )
            if start >= stop:
                raise SupplementalPostprocessError(
                    f"{name}.row_ranges contains an empty/reversed range"
                )
            if range_number and start < prior_stop:
                raise SupplementalPostprocessError(
                    f"{name}.row_ranges overlap or are out of order"
                )
            indices.extend(range(start, stop))
            prior_stop = stop
        declared_digest = accounting.get("row_indices_sha256")
        if declared_digest is not None:
            digest = _string(
                declared_digest, name=f"{name}.row_indices_sha256"
            ).lower()
            encoded = np.asarray(indices, dtype="<i8").tobytes()
            if hashlib.sha256(encoded).hexdigest() != digest:
                raise SupplementalPostprocessError(
                    f"{name}.row_indices_sha256 does not match decoded ranges"
                )

    if indices != sorted(set(indices)):
        raise SupplementalPostprocessError(
            f"{name} row indices must be sorted and unique"
        )
    if len(indices) != declared_count:
        raise SupplementalPostprocessError(
            f"{name}.row_count disagrees with its row encoding"
        )
    if any(index >= rows for index in indices):
        raise SupplementalPostprocessError(
            f"{name} contains a row outside [0, {rows})"
        )
    return frozenset(indices)


def _normalise_observations(
    context: _Context,
    completed_results: Sequence[_Completed],
    *,
    store: _ObservationStore,
    trace_occurrences: Mapping[
        tuple[str, int, int, int], _TraceOccurrence
    ]
    | None = None,
) -> _ObservationStore:
    for completed in completed_results:
        _guard_working_set(
            f"before loading {completed.result_relative_path}"
        )
        working_set = _working_set_bytes()
        result_size = completed.result_path.stat().st_size
        if (
            working_set is not None
            and working_set + result_size * 12
            >= HARD_WORKING_SET_LIMIT_BYTES
        ):
            raise SupplementalPostprocessError(
                "refusing to parse a completed group whose conservative JSON "
                "expansion could cross the working-set hard limit: "
                f"{completed.result_path}"
            )
        payload = _load_json(completed.result_path)
        group = _mapping(payload.get("group"), name="result.group")
        layer = _integer(group.get("layer"), name="group.layer", minimum=0)
        expert = _integer(group.get("expert"), name="group.expert", minimum=0)
        projection = _string(
            group.get("projection"), name="group.projection"
        )
        if projection not in {"gate", "up", "down"}:
            raise SupplementalPostprocessError(
                f"unsupported group projection: {projection!r}"
            )
        for field_name, actual in (
            ("layer", layer),
            ("expert", expert),
            ("projection", projection),
        ):
            declared = completed.entry.get(field_name)
            if declared is not None and declared != actual:
                raise SupplementalPostprocessError(
                    "checkpoint manifest and result group disagree for "
                    f"{completed.result_relative_path}"
                )

        occurrences = _sequence(
            payload.get("occurrences"),
            name=f"{completed.result_relative_path}.occurrences",
        )
        declared_count = payload.get("occurrence_count")
        if declared_count is not None and _integer(
            declared_count, name="occurrence_count", minimum=0
        ) != len(occurrences):
            raise SupplementalPostprocessError(
                f"occurrence count mismatch: {completed.result_path}"
            )

        for occurrence_number, raw_occurrence in enumerate(occurrences):
            occurrence = _mapping(
                raw_occurrence,
                name=(
                    f"{completed.result_relative_path}.occurrences"
                    f"[{occurrence_number}]"
                ),
            )
            sequence_id = _string(
                occurrence.get("sequence_id"), name="occurrence.sequence_id"
            )
            assigned_split = context.sequence_splits.get(sequence_id)
            if assigned_split is not None and assigned_split != completed.split:
                raise SupplementalPostprocessError(
                    f"sequence {sequence_id!r} is assigned to {assigned_split}, "
                    f"not {completed.split}"
                )
            sample_id = _string(
                occurrence.get("sample_id"), name="occurrence.sample_id"
            )
            token_position = _integer(
                occurrence.get("token_position"),
                name="occurrence.token_position",
                minimum=0,
            )
            context_length = _integer(
                occurrence.get("context_length"),
                name="occurrence.context_length",
                minimum=0,
            )
            prompt_domain = _string(
                occurrence.get("prompt_domain"),
                name="occurrence.prompt_domain",
            )
            routing_weight = _number(
                occurrence.get("routing_weight"),
                name="occurrence.routing_weight",
            )
            active_slot_raw = occurrence.get("active_slot")
            active_slot = (
                None
                if active_slot_raw is None
                else _integer(
                    active_slot_raw, name="occurrence.active_slot", minimum=0
                )
            )
            rank_results = _mapping(
                occurrence.get("rank_results"),
                name="occurrence.rank_results",
            )
            configurations = _sequence(
                rank_results.get("configurations"),
                name="occurrence.rank_results.configurations",
            )
            for config_number, raw_configuration in enumerate(configurations):
                item = _mapping(
                    raw_configuration,
                    name=f"rank configuration {config_number}",
                )
                basis_method = _string(
                    item.get("basis_method"), name="configuration.basis_method"
                )
                rank = _integer(
                    item.get("rank"), name="configuration.rank", minimum=0
                )
                precision = _integer(
                    item.get("coefficient_precision"),
                    name="configuration.coefficient_precision",
                    minimum=1,
                )
                target_dtype = _string(
                    item.get("target_dtype"),
                    name="configuration.target_dtype",
                )
                rows = _integer(
                    item.get("rows"), name="configuration.rows", minimum=0
                )
                rows_unresolved = _integer(
                    item.get("rows_unresolved"),
                    name="configuration.rows_unresolved",
                    minimum=0,
                )
                rows_sealed = _integer(
                    item.get("rows_sealed"),
                    name="configuration.rows_sealed",
                    minimum=0,
                )
                if rows_unresolved + rows_sealed != rows:
                    raise SupplementalPostprocessError(
                        "configuration row counts are inconsistent"
                    )
                fallback = _mapping(
                    item.get("fallback"), name="configuration.fallback"
                )
                unresolved_set = _decode_row_set(
                    fallback,
                    rows=rows,
                    name="configuration.fallback",
                )
                if len(unresolved_set) != rows_unresolved:
                    raise SupplementalPostprocessError(
                        "configuration.rows_unresolved disagrees with fallback "
                        "row identity"
                    )
                complete_vector = bool(
                    item.get("complete_vector_sealed", False)
                )
                if complete_vector != (rows_unresolved == 0):
                    raise SupplementalPostprocessError(
                        "complete_vector_sealed disagrees with unresolved rows"
                    )
                fallback_bytes = _integer(
                    fallback.get("requested_aligned_bytes"),
                    name="fallback.requested_aligned_bytes",
                    minimum=0,
                )
                row_stride_raw = fallback.get("row_stride_bytes")
                row_stride = (
                    None
                    if row_stride_raw is None
                    else _integer(
                        row_stride_raw,
                        name="fallback.row_stride_bytes",
                        minimum=1,
                    )
                )
                if (
                    row_stride is not None
                    and fallback_bytes != rows_unresolved * row_stride
                ):
                    raise SupplementalPostprocessError(
                        "fallback requested bytes disagree with row stride"
                    )
                complete = _mapping(
                    item.get("complete_residual"),
                    name="configuration.complete_residual",
                )
                complete_bytes = _integer(
                    complete.get("requested_aligned_bytes"),
                    name="complete_residual.requested_aligned_bytes",
                    minimum=0,
                )
                total_repair_bytes = _integer(
                    item.get("total_repair_bytes"),
                    name="configuration.total_repair_bytes",
                    minimum=0,
                )
                if total_repair_bytes < fallback_bytes:
                    raise SupplementalPostprocessError(
                        "configuration total repair bytes are smaller than "
                        "fallback bytes"
                    )
                metadata_bytes = total_repair_bytes - fallback_bytes
                metadata_components: dict[str, int] | None = None
                raw_metadata = item.get("metadata")
                if raw_metadata is not None:
                    metadata = _mapping(
                        raw_metadata, name="configuration.metadata"
                    )
                    declared_metadata_bytes = _integer(
                        metadata.get("total_encoded_bytes"),
                        name="metadata.total_encoded_bytes",
                        minimum=0,
                    )
                    if declared_metadata_bytes != metadata_bytes:
                        raise SupplementalPostprocessError(
                            "metadata total does not equal total repair minus "
                            "fallback bytes"
                        )
                    metadata_components = {}
                    for component_number, raw_component in enumerate(
                        _sequence(
                            metadata.get("components"),
                            name="metadata.components",
                        )
                    ):
                        component = _mapping(
                            raw_component,
                            name=(
                                "metadata.components"
                                f"[{component_number}]"
                            ),
                        )
                        component_name = _string(
                            component.get("name"),
                            name="metadata component.name",
                        )
                        if component_name in metadata_components:
                            raise SupplementalPostprocessError(
                                "metadata repeats component "
                                f"{component_name!r}"
                            )
                        metadata_components[component_name] = _integer(
                            component.get("payload_bytes"),
                            name=(
                                f"metadata component {component_name}."
                                "payload_bytes"
                            ),
                            minimum=0,
                        )
                soundness_failures = _integer(
                    item.get("soundness_failures", 0),
                    name="configuration.soundness_failures",
                    minimum=0,
                )
                raw_bound_grade = item.get("bound_grade")
                bound_grade = (
                    ""
                    if raw_bound_grade is None
                    else _string(
                        raw_bound_grade, name="configuration.bound_grade"
                    )
                )
                raw_metadata_grade = item.get("metadata_grade")
                metadata_grade = (
                    ""
                    if raw_metadata_grade is None
                    else _string(
                        raw_metadata_grade,
                        name="configuration.metadata_grade",
                    )
                )
                ideal_geometry: dict[str, Any] | None = None
                raw_ideal = item.get("ideal_geometry")
                if raw_ideal is not None:
                    ideal = _mapping(
                        raw_ideal, name="configuration.ideal_geometry"
                    )
                    if precision != 64:
                        raise SupplementalPostprocessError(
                            "ideal_geometry is only valid for exact-64 "
                            "configurations"
                        )
                    ideal_rows = _integer(
                        ideal.get("rows"),
                        name="ideal_geometry.rows",
                        minimum=0,
                    )
                    ideal_unresolved = _integer(
                        ideal.get("rows_unresolved"),
                        name="ideal_geometry.rows_unresolved",
                        minimum=0,
                    )
                    ideal_sealed = _integer(
                        ideal.get("rows_sealed"),
                        name="ideal_geometry.rows_sealed",
                        minimum=0,
                    )
                    if ideal_rows != rows:
                        raise SupplementalPostprocessError(
                            "ideal_geometry and deployable configuration have "
                            "different row counts"
                        )
                    if ideal_unresolved + ideal_sealed != ideal_rows:
                        raise SupplementalPostprocessError(
                            "ideal_geometry row counts are inconsistent"
                        )
                    ideal_fallback = _mapping(
                        ideal.get("fallback"),
                        name="ideal_geometry.fallback",
                    )
                    ideal_set = _decode_row_set(
                        ideal_fallback,
                        rows=ideal_rows,
                        name="ideal_geometry.fallback",
                    )
                    if len(ideal_set) != ideal_unresolved:
                        raise SupplementalPostprocessError(
                            "ideal_geometry unresolved count disagrees with "
                            "its fallback row identity"
                        )
                    ideal_complete = bool(
                        ideal.get("complete_vector_sealed", False)
                    )
                    if ideal_complete != (ideal_unresolved == 0):
                        raise SupplementalPostprocessError(
                            "ideal_geometry complete-vector flag disagrees "
                            "with unresolved rows"
                        )
                    ideal_geometry = {
                        "bound_grade": _string(
                            ideal.get("bound_grade"),
                            name="ideal_geometry.bound_grade",
                        ),
                        "definition": _string(
                            ideal.get("definition"),
                            name="ideal_geometry.definition",
                        ),
                        "rows_unresolved": ideal_unresolved,
                        "unresolved_set": ideal_set,
                        "complete_vector_sealed": ideal_complete,
                        "interval_misses": _integer(
                            ideal.get(
                                "interval_misses_against_float64_reference"
                            ),
                            name=(
                                "ideal_geometry."
                                "interval_misses_against_float64_reference"
                            ),
                            minimum=0,
                        ),
                        "sealed_value_mismatches": _integer(
                            ideal.get("sealed_value_mismatches"),
                            name="ideal_geometry.sealed_value_mismatches",
                            minimum=0,
                        ),
                        "total_repair_bytes": _integer(
                            ideal.get("total_repair_bytes"),
                            name="ideal_geometry.total_repair_bytes",
                            minimum=0,
                        ),
                        "unresolved_row_geometry": ideal.get(
                            "unresolved_row_geometry"
                        ),
                    }
                config = (
                    completed.split,
                    completed.codec,
                    basis_method,
                    rank,
                    precision,
                    target_dtype,
                )
                identity = (
                    sequence_id,
                    token_position,
                    layer,
                    expert,
                    projection,
                )
                unique_key = config + identity
                record = {
                        "split": completed.split,
                        "codec": completed.codec,
                        "basis_method": basis_method,
                        "rank": rank,
                        "coefficient_precision": precision,
                        "target_dtype": target_dtype,
                        "sequence_id": sequence_id,
                        "sample_id": sample_id,
                        "token_position": token_position,
                        "context_length": context_length,
                        "prompt_domain": prompt_domain,
                        "layer": layer,
                        "expert": expert,
                        "projection": projection,
                        "routing_weight_checkpoint": routing_weight,
                        "active_slot_checkpoint": active_slot,
                        "rows": rows,
                        "rows_unresolved": rows_unresolved,
                        "unresolved_set": unresolved_set,
                        "complete_vector_sealed": complete_vector,
                        "fallback_bytes": fallback_bytes,
                        "row_stride_bytes": row_stride,
                        "complete_residual_bytes": complete_bytes,
                        "total_repair_bytes": total_repair_bytes,
                        "metadata_bytes": metadata_bytes,
                        "metadata_components": metadata_components,
                        "soundness_failures": soundness_failures,
                        "bound_grade": bound_grade,
                        "metadata_grade": metadata_grade,
                        "ideal_geometry": ideal_geometry,
                        "unresolved_row_geometry": item.get(
                            "unresolved_row_geometry"
                        ),
                        "result_relative_path": completed.result_relative_path,
                    }
                if trace_occurrences is not None:
                    _attach_trace_record(record, trace_occurrences)
                store.append(record, unique_key=unique_key)
        del payload
        store.commit()
        _guard_working_set(
            f"after spilling {completed.result_relative_path}"
        )
    if not store:
        raise SupplementalPostprocessError(
            "completed results contain no rank configurations"
        )
    return store


def _array_text(value: object) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8")
    return str(value)


def _load_trace_occurrences(
    context: _Context,
) -> dict[tuple[str, int, int, int], _TraceOccurrence]:
    geometry = _mapping(
        context.resolved.get("geometry"), name="resolved_config.geometry"
    )
    try:
        dataset = TraceDataset.open(
            context.trace_manifest,
            expected_model_sha256=context.model_sha256,
            expected_geometry={
                str(name): _integer(
                    value,
                    name=f"resolved_config.geometry.{name}",
                    minimum=1,
                )
                for name, value in geometry.items()
            },
            allow_legacy_v1=False,
        )
        dataset.validate(
            require_complete_layers=True,
            require_callback_equivalence=True,
        )
    except (OSError, ValueError) as exc:
        raise SupplementalPostprocessError(
            f"compact trace validation failed: {exc}"
        ) from exc

    found: dict[tuple[str, int, int, int], _TraceOccurrence] = {}
    try:
        for arrays in dataset.iter_shards():
            records = int(arrays["layer"].shape[0])
            for row in range(records):
                sequence_id = _array_text(arrays["sequence_id"][row])
                token_position = int(arrays["token_position"][row])
                layer = int(arrays["layer"][row])
                selected = arrays["selected_experts"][row]
                gate_up_norm = float(
                    np.linalg.norm(
                        np.asarray(arrays["x_gu"][row], dtype=np.float64)
                    )
                )
                for slot, raw_expert in enumerate(selected):
                    expert = int(raw_expert)
                    key = (sequence_id, token_position, layer, expert)
                    if key in found:
                        raise SupplementalPostprocessError(
                            f"duplicate selected-expert trace occurrence: {key}"
                        )
                    found[key] = _TraceOccurrence(
                        sample_id=_array_text(arrays["sample_id"][row]),
                        prompt_domain=_array_text(
                            arrays["prompt_domain"][row]
                        ),
                        context_length=int(arrays["context_length"][row]),
                        active_slot=slot,
                        routing_weight=float(
                            arrays["routing_weights"][row, slot]
                        ),
                        gate_up_norm=gate_up_norm,
                        down_norm=float(
                            np.linalg.norm(
                                np.asarray(
                                    arrays["x_down"][row, slot],
                                    dtype=np.float64,
                                )
                            )
                        ),
                    )
            _guard_working_set("while indexing compact trace occurrences")
    except (OSError, UnicodeError, ValueError) as exc:
        raise SupplementalPostprocessError(
            f"cannot read authenticated trace tensors: {exc}"
        ) from exc
    return found


def _attach_trace_record(
    record: dict[str, Any],
    found: Mapping[tuple[str, int, int, int], _TraceOccurrence],
) -> None:
    key = (
        str(record["sequence_id"]),
        int(record["token_position"]),
        int(record["layer"]),
        int(record["expert"]),
    )
    trace = found.get(key)
    if trace is None:
        raise SupplementalPostprocessError(
            f"checkpoint occurrence is absent from compact trace: {key}"
        )
    if trace.sample_id != record["sample_id"]:
        raise SupplementalPostprocessError(
            f"sample ID mismatch between checkpoint and trace: {key}"
        )
    if trace.prompt_domain != record["prompt_domain"]:
        raise SupplementalPostprocessError(
            f"prompt-domain mismatch between checkpoint and trace: {key}"
        )
    if trace.context_length != record["context_length"]:
        raise SupplementalPostprocessError(
            f"context-length mismatch between checkpoint and trace: {key}"
        )
    active_slot = record["active_slot_checkpoint"]
    if active_slot is not None and trace.active_slot != active_slot:
        raise SupplementalPostprocessError(
            f"selected-expert slot mismatch between checkpoint and trace: {key}"
        )
    if not math.isclose(
        trace.routing_weight,
        float(record["routing_weight_checkpoint"]),
        rel_tol=1e-6,
        abs_tol=1e-7,
    ):
        raise SupplementalPostprocessError(
            f"routing-weight mismatch between checkpoint and trace: {key}"
        )
    record["routing_weight"] = trace.routing_weight
    record["activation_norm"] = (
        trace.down_norm
        if record["projection"] == "down"
        else trace.gate_up_norm
    )


def _attach_trace_evidence(
    context: _Context, observations: Sequence[dict[str, Any]]
) -> None:
    found = _load_trace_occurrences(context)
    for record in observations:
        _attach_trace_record(record, found)


def _validate_grade_consistency(
    observations: Sequence[dict[str, Any]],
) -> None:
    projected = _project_observations(
        observations,
        (*CONFIG_FIELDS, "bound_grade", "metadata_grade"),
    )
    by_configuration = _grouped(projected, _config_key)
    for config, records in by_configuration.items():
        grades = {
            (record["bound_grade"], record["metadata_grade"])
            for record in records
        }
        if len(grades) != 1:
            raise SupplementalPostprocessError(
                "one operating point mixes bound/metadata grades: "
                f"{config}: {sorted(grades)}"
            )


def _config_key(record: Mapping[str, Any]) -> tuple[object, ...]:
    return tuple(record[name] for name in CONFIG_FIELDS)


def _common(context: _Context, config: Sequence[object]) -> dict[str, object]:
    values = dict(zip(CONFIG_FIELDS, config, strict=True))
    return {
        "run_id": context.run_id,
        "model_sha256": context.model_sha256,
        "trace_manifest_sha256": context.trace_sha256,
        "split": values["split"],
        "evidence_grade": context.evidence_grade,
        "codec": values["codec"],
        "basis_method": values["basis_method"],
        "rank": values["rank"],
        "coefficient_precision": values["coefficient_precision"],
        "target_dtype": values["target_dtype"],
    }


def _grouped(
    records: Sequence[Any], key
):
    if isinstance(
        records, (_ObservationStore, _ObservationView, _RowSpool)
    ):
        return _SpilledGroups(records, key)
    result: dict[tuple[object, ...], list[Any]] = defaultdict(list)
    for record in records:
        result[tuple(key(record))].append(record)
    return dict(result)


def _sorted_group_items(groups):
    if isinstance(groups, _SpilledGroups):
        return groups.items(sorted_keys=True)
    return sorted(groups.items(), key=lambda item: item[0])


def _streaming_sorted_group_items(groups):
    if isinstance(groups, _SpilledGroups):
        return groups.streaming_items(sorted_keys=True)
    return sorted(groups.items(), key=lambda item: item[0])


def _project_observations(
    observations: Sequence[dict[str, Any]],
    fields: Sequence[str],
    *,
    predicate=None,
):
    if isinstance(observations, _ObservationStore):
        return observations.view(fields=fields, predicate=predicate)
    return [
        {field: record[field] for field in fields}
        for record in observations
        if predicate is None or predicate(record)
    ]


def _first_seal_rows(
    context: _Context, observations: Sequence[dict[str, Any]]
) -> tuple[list[dict[str, object]], int]:
    scope_fields = (
        "split",
        "codec",
        "basis_method",
        "coefficient_precision",
        "target_dtype",
        "prompt_domain",
        "layer",
        "projection",
    )
    projected = _project_observations(
        observations,
        (
            *scope_fields,
            "sequence_id",
            "token_position",
            "expert",
            "rank",
            "rows",
            "unresolved_set",
        ),
    )
    occurrence_groups = _grouped(
        projected,
        lambda record: (
            *(record[name] for name in scope_fields),
            record["sequence_id"],
            record["token_position"],
            record["expert"],
        ),
    )
    aggregates: dict[tuple[object, ...], dict[str, Any]] = {}
    for key, records in _sorted_group_items(occurrence_groups):
        scope = key[: len(scope_fields)]
        ranks = tuple(sorted(int(record["rank"]) for record in records))
        state = aggregates.get(scope)
        if state is None:
            state = {
                "ranks": ranks,
                "counts": {
                    **{rank: 0 for rank in ranks},
                    "exact_residual_row": 0,
                },
                "total_rows": 0,
                "consistent": bool(ranks),
            }
            aggregates[scope] = state
        elif state["ranks"] != ranks:
            state["consistent"] = False
            continue
        by_rank = {
            int(record["rank"]): record for record in records
        }
        row_counts = {int(record["rows"]) for record in records}
        if len(by_rank) != len(ranks) or len(row_counts) != 1:
            state["consistent"] = False
            continue
        rows = next(iter(row_counts))
        state["total_rows"] += rows
        for row_index in range(rows):
            first: int | str = "exact_residual_row"
            for rank in ranks:
                if row_index not in by_rank[rank]["unresolved_set"]:
                    first = rank
                    break
            state["counts"][first] += 1

    output: list[dict[str, object]] = []
    incompatible_scopes = 0
    for scope, state in sorted(aggregates.items()):
        ranks = state["ranks"]
        counts = state["counts"]
        total_rows = int(state["total_rows"])
        if not state["consistent"] or total_rows <= 0:
            incompatible_scopes += 1
            continue
        (
            split,
            codec,
            basis_method,
            precision,
            target_dtype,
            prompt_domain,
            layer,
            projection,
        ) = scope
        config = (
            split,
            codec,
            basis_method,
            max(ranks),
            precision,
            target_dtype,
        )
        cumulative = 0
        for label in (*ranks, "exact_residual_row"):
            count = counts[label]
            cumulative += count
            row = _common(context, config)
            row.update(
                {
                    "prompt_domain": prompt_domain,
                    "layer": layer,
                    "projection": projection,
                    "first_seal_rank": label,
                    "rows": count,
                    "fraction_of_rows": count / total_rows,
                    "cumulative_fraction": cumulative / total_rows,
                }
            )
            output.append(row)
    return output, incompatible_scopes


def _pearson(left: Sequence[int], right: Sequence[int]) -> float | str:
    if len(left) < 2:
        return ""
    left_values = np.asarray(left, dtype=np.float64)
    right_values = np.asarray(right, dtype=np.float64)
    if np.ptp(left_values) == 0 or np.ptp(right_values) == 0:
        return ""
    return float(np.corrcoef(left_values, right_values)[0, 1])


def _joint_rows(
    context: _Context, observations: Sequence[dict[str, Any]]
) -> tuple[list[dict[str, object]], dict[str, int]]:
    fields = (
        *CONFIG_FIELDS,
        "sequence_id",
        "sample_id",
        "token_position",
        "context_length",
        "prompt_domain",
        "layer",
        "expert",
        "projection",
        "rows",
        "rows_unresolved",
        "unresolved_set",
        "row_stride_bytes",
    )
    projected = _project_observations(
        observations,
        fields,
        predicate=lambda record: record["projection"] in {"gate", "up"},
    )
    occurrence_groups = _grouped(
        projected,
        lambda record: (
            *_config_key(record),
            record["sequence_id"],
            record["token_position"],
            record["layer"],
            record["expert"],
        ),
    )
    aggregates: dict[tuple[object, ...], dict[str, Any]] = {}
    unmatched_occurrences = 0
    missing_stride_pairs = 0
    for _, records in _sorted_group_items(occurrence_groups):
        by_projection = {
            str(record["projection"]): record for record in records
        }
        if set(by_projection) != {"gate", "up"}:
            unmatched_occurrences += 1
            continue
        gate = by_projection["gate"]
        up = by_projection["up"]
        for field in (
            "prompt_domain",
            "context_length",
            "rows",
            "sample_id",
        ):
            if gate[field] != up[field]:
                raise SupplementalPostprocessError(
                    f"gate/up occurrence mismatch for {field}"
                )
        key = (
            *_config_key(gate),
            gate["prompt_domain"],
            gate["layer"],
        )
        aggregate = aggregates.setdefault(
            key,
            {
                "gate_unresolved": [],
                "up_unresolved": [],
                "unions": 0,
                "fallback_rows": 0,
                "joint_bytes": 0,
                "bytes_available": True,
                "identities": set(),
                "both_complete": 0,
                "gate_complete": 0,
                "up_complete": 0,
            },
        )
        gate_count = int(gate["rows_unresolved"])
        up_count = int(up["rows_unresolved"])
        aggregate["gate_unresolved"].append(gate_count)
        aggregate["up_unresolved"].append(up_count)
        aggregate["gate_complete"] += int(gate_count == 0)
        aggregate["up_complete"] += int(up_count == 0)
        aggregate["both_complete"] += int(
            gate_count == 0 and up_count == 0
        )
        aggregate["unions"] += len(
            gate["unresolved_set"] | up["unresolved_set"]
        )
        aggregate["fallback_rows"] += gate_count + up_count
        gate_stride = gate["row_stride_bytes"]
        up_stride = up["row_stride_bytes"]
        if (
            (gate_count and gate_stride is None)
            or (up_count and up_stride is None)
        ):
            aggregate["bytes_available"] = False
            missing_stride_pairs += 1
        else:
            aggregate["joint_bytes"] += (
                0
                if gate_count == 0
                else gate_count * int(gate_stride)
            ) + (
                0 if up_count == 0 else up_count * int(up_stride)
            )
        aggregate["identities"].add(
            (
                gate["sequence_id"],
                gate["token_position"],
                gate["layer"],
                gate["expert"],
            )
        )

    summaries: list[dict[str, Any]] = []
    for key, aggregate in sorted(aggregates.items()):
        config = key[: len(CONFIG_FIELDS)]
        prompt_domain = key[-2]
        layer = key[-1]
        gate_unresolved = aggregate["gate_unresolved"]
        up_unresolved = aggregate["up_unresolved"]
        count = len(gate_unresolved)
        summaries.append(
            {
                "config": config,
                "prompt_domain": prompt_domain,
                "layer": layer,
                "occurrences": count,
                "gate_complete_fraction": (
                    aggregate["gate_complete"] / count
                ),
                "up_complete_fraction": (
                    aggregate["up_complete"] / count
                ),
                "both_complete_fraction": (
                    aggregate["both_complete"] / count
                ),
                "union_unresolved_rows": aggregate["unions"],
                "gate_up_fallback_rows": aggregate["fallback_rows"],
                "gate_up_fallback_bytes": (
                    aggregate["joint_bytes"]
                    if aggregate["bytes_available"]
                    else ""
                ),
                "limiting_projection": (
                    "gate"
                    if sum(gate_unresolved) > sum(up_unresolved)
                    else (
                        "up"
                        if sum(up_unresolved) > sum(gate_unresolved)
                        else "tie"
                    )
                ),
                "difficulty_correlation": _pearson(
                    gate_unresolved, up_unresolved
                ),
                "all_complete": aggregate["both_complete"] == count,
                "identities": frozenset(aggregate["identities"]),
            }
        )
    del aggregates

    no_rank_groups = _grouped(
        summaries,
        lambda summary: (
            summary["config"][0],
            summary["config"][1],
            summary["config"][2],
            summary["config"][4],
            summary["config"][5],
            summary["prompt_domain"],
            summary["layer"],
        ),
    )
    first_complete: dict[tuple[object, ...], int | str] = {}
    inconsistent_populations = 0
    for key, group in no_rank_groups.items():
        identity_sets = {summary["identities"] for summary in group}
        max_rank = max(int(summary["config"][3]) for summary in group)
        if len(identity_sets) != 1:
            first_complete[key] = ""
            inconsistent_populations += 1
            continue
        complete_ranks = [
            int(summary["config"][3])
            for summary in group
            if summary["all_complete"]
        ]
        first_complete[key] = (
            min(complete_ranks) if complete_ranks else f">{max_rank}"
        )

    output: list[dict[str, object]] = []
    for summary in summaries:
        config = summary["config"]
        no_rank = (
            config[0],
            config[1],
            config[2],
            config[4],
            config[5],
            summary["prompt_domain"],
            summary["layer"],
        )
        row = _common(context, config)
        row.update(
            {
                "prompt_domain": summary["prompt_domain"],
                "layer": summary["layer"],
                "occurrences": summary["occurrences"],
                "gate_complete_fraction": summary[
                    "gate_complete_fraction"
                ],
                "up_complete_fraction": summary["up_complete_fraction"],
                "both_complete_fraction": summary[
                    "both_complete_fraction"
                ],
                "union_unresolved_rows": summary[
                    "union_unresolved_rows"
                ],
                "gate_up_fallback_rows": summary[
                    "gate_up_fallback_rows"
                ],
                "gate_up_fallback_bytes": summary[
                    "gate_up_fallback_bytes"
                ],
                "first_both_complete_rank": first_complete[no_rank],
                "limiting_projection": summary["limiting_projection"],
                "difficulty_correlation": summary[
                    "difficulty_correlation"
                ],
            }
        )
        output.append(row)
    return output, {
        "unmatched_occurrences": unmatched_occurrences,
        "missing_stride_pairs": missing_stride_pairs,
        "inconsistent_populations": inconsistent_populations,
    }


def _down_rows(
    context: _Context, observations: Sequence[dict[str, Any]]
) -> list[dict[str, object]]:
    records = _project_observations(
        observations,
        (
            *CONFIG_FIELDS,
            "prompt_domain",
            "layer",
            "expert",
            "rows_unresolved",
            "rows",
            "complete_vector_sealed",
            "routing_weight",
            "fallback_bytes",
        ),
        predicate=lambda record: record["projection"] == "down",
    )
    groups = _grouped(
        records,
        lambda record: (
            *_config_key(record),
            record["prompt_domain"],
            record["layer"],
            record["expert"],
        ),
    )
    output: list[dict[str, object]] = []
    for key, group in _sorted_group_items(groups):
        config = key[: len(CONFIG_FIELDS)]
        unresolved = sum(int(record["rows_unresolved"]) for record in group)
        rows = sum(int(record["rows"]) for record in group)
        row = _common(context, config)
        row.update(
            {
                "prompt_domain": key[-3],
                "layer": key[-2],
                "expert": key[-1],
                "occurrences": len(group),
                "rows_unresolved": unresolved,
                "unresolved_fraction": unresolved / rows if rows else "",
                "complete_vector_fraction": sum(
                    int(record["complete_vector_sealed"])
                    for record in group
                )
                / len(group),
                "routing_weight_mean": float(
                    np.mean(
                        [
                            float(record["routing_weight"])
                            for record in group
                        ]
                    )
                ),
                "fallback_bytes": sum(
                    int(record["fallback_bytes"]) for record in group
                ),
            }
        )
        output.append(row)
    return output


def _rank_deciles(
    records: Sequence[dict[str, Any]], value_field: str
) -> dict[int, str]:
    ordered = sorted(
        enumerate(records),
        key=lambda item: (
            float(item[1][value_field]),
            str(item[1]["sequence_id"]),
            int(item[1]["token_position"]),
            int(item[1]["layer"]),
            int(item[1]["expert"]),
        ),
    )
    count = len(ordered)
    return {
        original_index: f"D{min(9, position * 10 // count) + 1:02d}"
        for position, (original_index, _) in enumerate(ordered)
    }


def _strata_rows(
    context: _Context,
    observations: Sequence[dict[str, Any]],
    *,
    value_field: str,
    output_field: str,
) -> list[dict[str, object]]:
    projected = _project_observations(
        observations,
        (
            *CONFIG_FIELDS,
            "projection",
            value_field,
            "sequence_id",
            "token_position",
            "layer",
            "expert",
            "rows",
            "rows_unresolved",
            "fallback_bytes",
        ),
    )
    scopes = _grouped(
        projected,
        lambda record: (*_config_key(record), record["projection"]),
    )
    output: list[dict[str, object]] = []
    for key, records in _sorted_group_items(scopes):
        labels = _rank_deciles(records, value_field)
        labelled = _grouped(
            list(enumerate(records)),
            lambda item: (labels[item[0]],),
        )
        for (label,), indexed_records in sorted(labelled.items()):
            group = [record for _, record in indexed_records]
            total_rows = sum(int(record["rows"]) for record in group)
            unresolved = sum(
                int(record["rows_unresolved"]) for record in group
            )
            row = _common(context, key[: len(CONFIG_FIELDS)])
            row.update(
                {
                    "projection": key[-1],
                    output_field: label,
                    "occurrences": len(group),
                    "unresolved_fraction": (
                        unresolved / total_rows if total_rows else ""
                    ),
                    "fallback_bytes_mean": float(
                        np.mean(
                            [
                                int(record["fallback_bytes"])
                                for record in group
                            ]
                        )
                    ),
                }
            )
            output.append(row)
    return output


def _context_bucket(length: int) -> str:
    if length == 0:
        return "0"
    for stop in (32, 64, 128, 256):
        if length <= stop:
            start = 1 if stop == 32 else stop // 2 + 1
            return f"{start}-{stop}"
    return "257+"


def _token_bucket(position: int) -> str:
    if position == 0:
        return "0"
    if position <= 31:
        return "1-31"
    if position <= 127:
        return "32-127"
    if position <= 511:
        return "128-511"
    return "512+"


def _context_rows(
    context: _Context, observations: Sequence[dict[str, Any]]
) -> list[dict[str, object]]:
    projected = _project_observations(
        observations,
        (
            *CONFIG_FIELDS,
            "prompt_domain",
            "projection",
            "context_length",
            "token_position",
            "rows",
            "rows_unresolved",
            "fallback_bytes",
        ),
    )
    groups = _grouped(
        projected,
        lambda record: (
            *_config_key(record),
            record["prompt_domain"],
            record["projection"],
            _context_bucket(int(record["context_length"])),
            _token_bucket(int(record["token_position"])),
        ),
    )
    output: list[dict[str, object]] = []
    for key, records in _sorted_group_items(groups):
        total_rows = sum(int(record["rows"]) for record in records)
        unresolved = sum(int(record["rows_unresolved"]) for record in records)
        row = _common(context, key[: len(CONFIG_FIELDS)])
        row.update(
            {
                "prompt_domain": key[-4],
                "projection": key[-3],
                "context_length_bucket": key[-2],
                "token_position_bucket": key[-1],
                "occurrences": len(records),
                "unresolved_fraction": (
                    unresolved / total_rows if total_rows else ""
                ),
                "fallback_bytes_mean": float(
                    np.mean(
                        [int(record["fallback_bytes"]) for record in records]
                    )
                ),
            }
        )
        output.append(row)
    return output


def _oracle_rows(
    context: _Context,
    observations: Sequence[dict[str, Any]],
    *,
    output: _RowSpool | None = None,
):
    action_order = {action: index for index, action in enumerate(ORACLE_ACTIONS)}
    destination: list[dict[str, object]] | _RowSpool = (
        [] if output is None else output
    )
    projected = _project_observations(
        observations,
        (
            *CONFIG_FIELDS,
            "sequence_id",
            "token_position",
            "layer",
            "expert",
            "projection",
            "soundness_failures",
            "rows_unresolved",
            "fallback_bytes",
            "complete_residual_bytes",
        ),
    )
    for record in projected:
        if int(record["soundness_failures"]) != 0:
            continue
        unresolved = int(record["rows_unresolved"])
        if unresolved == 0:
            chosen_action = "stop_completely_sealed"
            costs = {
                "stop_completely_sealed": 0,
                "fetch_complete_residual_projection": int(
                    record["complete_residual_bytes"]
                ),
            }
        else:
            chosen_action = "fetch_exact_residual_rows"
            costs = {
                "fetch_exact_residual_rows": int(record["fallback_bytes"]),
                "fetch_complete_residual_projection": int(
                    record["complete_residual_bytes"]
                ),
            }
        oracle_action, oracle_cost = min(
            costs.items(), key=lambda item: (item[1], action_order[item[0]])
        )
        chosen_cost = costs[chosen_action]
        row = _common(context, _config_key(record))
        row.update(
            {
                "sequence_id": record["sequence_id"],
                "token_position": record["token_position"],
                "layer": record["layer"],
                "expert": record["expert"],
                "projection": record["projection"],
                "oracle_action": oracle_action,
                "chosen_action": chosen_action,
                "action_cost_bytes": chosen_cost,
                "oracle_cost_bytes": oracle_cost,
                "byte_regret": chosen_cost - oracle_cost,
                "action_time_seconds": "",
                "oracle_time_seconds": "",
                "time_regret_seconds": "",
                "action_match": chosen_action == oracle_action,
            }
        )
        destination.append(row)
    if isinstance(destination, _RowSpool):
        destination.commit()
    return destination


def _sum_traffic_group(
    context: _Context,
    records: Sequence[Mapping[str, Any]],
    *,
    aggregation_level: str,
    sequence_id: str,
    token_position: int,
    prompt_domain: str,
    context_length: int,
    layer: int | str,
    expert: int | str,
    projection: str,
    selected_expert_occurrences: int,
    layers: int,
) -> dict[str, object]:
    config = _config_key(records[0])
    grade_pairs = {
        (record["bound_grade"], record["metadata_grade"])
        for record in records
    }
    if len(grade_pairs) != 1:
        raise SupplementalPostprocessError(
            "traffic group mixes bound/metadata grades"
        )
    bound_grade, metadata_grade = next(iter(grade_pairs))
    metadata_bytes = sum(int(record["metadata_bytes"]) for record in records)
    fallback_bytes = sum(
        int(record["fallback_bytes"]) for record in records
    )
    total_bytes = sum(
        int(record["total_repair_bytes"]) for record in records
    )
    if metadata_bytes + fallback_bytes != total_bytes:
        raise SupplementalPostprocessError(
            "traffic group metadata plus fallback does not equal total repair"
        )
    row = _common(context, config)
    row.update(
        {
            "bound_grade": bound_grade,
            "metadata_grade": metadata_grade,
            "aggregation_level": aggregation_level,
            "sequence_id": sequence_id,
            "token_position": token_position,
            "prompt_domain": prompt_domain,
            "context_length": context_length,
            "layer": layer,
            "expert": expert,
            "projection": projection,
            "projection_occurrences": len(records),
            "selected_expert_occurrences": selected_expert_occurrences,
            "layers": layers,
            "metadata_bytes": metadata_bytes,
            "fallback_only_bytes": fallback_bytes,
            "metadata_plus_fallback_bytes": total_bytes,
        }
    )
    return row


def _traffic_distribution_rows(
    context: _Context,
    observations: Sequence[dict[str, Any]],
    *,
    detail_output: _RowSpool | None = None,
    token_output: _RowSpool | None = None,
) -> tuple[
    Sequence[dict[str, object]],
    list[dict[str, object]],
    Sequence[dict[str, object]],
    dict[str, int],
]:
    fields = (
        *CONFIG_FIELDS,
        "bound_grade",
        "metadata_grade",
        "sequence_id",
        "token_position",
        "prompt_domain",
        "context_length",
        "layer",
        "expert",
        "projection",
        "metadata_bytes",
        "fallback_bytes",
        "total_repair_bytes",
    )
    held_out = _project_observations(
        observations,
        fields,
        predicate=lambda record: record["split"] == "test",
    )
    detail_destination: list[dict[str, object]] | _RowSpool = (
        [] if detail_output is None else detail_output
    )
    token_destination: list[dict[str, object]] | _RowSpool = (
        [] if token_output is None else token_output
    )
    projection_row_count = 0
    for record in held_out:
        detail_destination.append(
            _sum_traffic_group(
            context,
            [record],
            aggregation_level="projection_occurrence",
            sequence_id=str(record["sequence_id"]),
            token_position=int(record["token_position"]),
            prompt_domain=str(record["prompt_domain"]),
            context_length=int(record["context_length"]),
            layer=int(record["layer"]),
            expert=int(record["expert"]),
            projection=str(record["projection"]),
            selected_expert_occurrences=1,
            layers=1,
            )
        )
        projection_row_count += 1

    expert_groups = _grouped(
        held_out,
        lambda record: (
            *_config_key(record),
            record["bound_grade"],
            record["metadata_grade"],
            record["sequence_id"],
            record["token_position"],
            record["layer"],
            record["expert"],
        ),
    )
    expert_row_count = 0
    incomplete_expert_groups = 0
    for _, records in _sorted_group_items(expert_groups):
        projections = {str(record["projection"]) for record in records}
        if projections != {"gate", "up", "down"} or len(records) != 3:
            incomplete_expert_groups += 1
            continue
        first = records[0]
        for field in ("prompt_domain", "context_length"):
            if any(record[field] != first[field] for record in records):
                raise SupplementalPostprocessError(
                    f"selected-expert traffic metadata differs for {field}"
                )
        detail_destination.append(
            _sum_traffic_group(
                context,
                records,
                aggregation_level="selected_expert_occurrence",
                sequence_id=str(first["sequence_id"]),
                token_position=int(first["token_position"]),
                prompt_domain=str(first["prompt_domain"]),
                context_length=int(first["context_length"]),
                layer=int(first["layer"]),
                expert=int(first["expert"]),
                projection="all",
                selected_expert_occurrences=1,
                layers=1,
            )
        )
        expert_row_count += 1

    expected_experts = _integer(
        _mapping(
            context.resolved.get("geometry"),
            name="resolved_config.geometry",
        ).get("experts_per_token"),
        name="resolved_config.geometry.experts_per_token",
        minimum=1,
    )
    layer_groups = _grouped(
        held_out,
        lambda record: (
            *_config_key(record),
            record["bound_grade"],
            record["metadata_grade"],
            record["sequence_id"],
            record["token_position"],
            record["layer"],
        ),
    )
    layer_row_count = 0
    incomplete_layer_groups = 0
    for _, source_records in _sorted_group_items(layer_groups):
        expert_ids = {
            int(record["expert"]) for record in source_records
        }
        if (
            len(expert_ids) != expected_experts
            or len(source_records) != expected_experts * 3
        ):
            incomplete_layer_groups += 1
            continue
        first = source_records[0]
        detail_destination.append(
            _sum_traffic_group(
                context,
                source_records,
                aggregation_level="layer",
                sequence_id=str(first["sequence_id"]),
                token_position=int(first["token_position"]),
                prompt_domain=str(first["prompt_domain"]),
                context_length=int(first["context_length"]),
                layer=int(first["layer"]),
                expert="all",
                projection="all",
                selected_expert_occurrences=expected_experts,
                layers=1,
            )
        )
        layer_row_count += 1

    expected_layers = _integer(
        _mapping(
            context.resolved.get("geometry"),
            name="resolved_config.geometry",
        ).get("layers"),
        name="resolved_config.geometry.layers",
        minimum=1,
    )
    token_groups = _grouped(
        held_out,
        lambda record: (
            *_config_key(record),
            record["bound_grade"],
            record["metadata_grade"],
            record["sequence_id"],
            record["token_position"],
        ),
    )
    token_row_count = 0
    incomplete_token_groups = 0
    for _, source_records in _sorted_group_items(token_groups):
        layer_ids = {
            int(record["layer"]) for record in source_records
        }
        if (
            len(layer_ids) != expected_layers
            or len(source_records)
            != expected_layers * expected_experts * 3
        ):
            incomplete_token_groups += 1
            continue
        first = source_records[0]
        token_traffic = _sum_traffic_group(
                context,
                source_records,
                aggregation_level="token",
                sequence_id=str(first["sequence_id"]),
                token_position=int(first["token_position"]),
                prompt_domain=str(first["prompt_domain"]),
                context_length=int(first["context_length"]),
                layer="all",
                expert="all",
                projection="all",
                selected_expert_occurrences=(
                    expected_layers * expected_experts
                ),
                layers=expected_layers,
            )
        detail_destination.append(token_traffic)
        token_row_count += 1
        row = {field: token_traffic[field] for field in COMMON_KEYS}
        row.update(
            {
                "bound_grade": token_traffic["bound_grade"],
                "metadata_grade": token_traffic["metadata_grade"],
                "sequence_id": token_traffic["sequence_id"],
                "token_position": token_traffic["token_position"],
                "prompt_domain": token_traffic["prompt_domain"],
                "context_length": token_traffic["context_length"],
                "layers": token_traffic["layers"],
                "selected_expert_occurrences": token_traffic[
                    "selected_expert_occurrences"
                ],
                "projection_occurrences": token_traffic[
                    "projection_occurrences"
                ],
                "metadata_bytes": token_traffic["metadata_bytes"],
                "fallback_only_bytes": token_traffic[
                    "fallback_only_bytes"
                ],
                "metadata_plus_fallback_bytes": token_traffic[
                    "metadata_plus_fallback_bytes"
                ],
            }
        )
        token_destination.append(row)
    if isinstance(detail_destination, _RowSpool):
        detail_destination.commit()
    if isinstance(token_destination, _RowSpool):
        token_destination.commit()
    summary_groups = _grouped(
        detail_destination,
        lambda row: (
            *(row[field] for field in COMMON_KEYS),
            row["bound_grade"],
            row["metadata_grade"],
            row["aggregation_level"],
            row["projection"],
        ),
    )
    summary: list[dict[str, object]] = []
    for key, records in _sorted_group_items(summary_groups):
        fallback = np.asarray(
            [int(record["fallback_only_bytes"]) for record in records],
            dtype=np.float64,
        )
        total = np.asarray(
            [
                int(record["metadata_plus_fallback_bytes"])
                for record in records
            ],
            dtype=np.float64,
        )
        row = {field: key[index] for index, field in enumerate(COMMON_KEYS)}
        offset = len(COMMON_KEYS)
        row.update(
            {
                "bound_grade": key[offset],
                "metadata_grade": key[offset + 1],
                "aggregation_level": key[offset + 2],
                "projection": key[offset + 3],
                "groups": len(records),
                "fallback_only_bytes_mean": float(np.mean(fallback)),
                "fallback_only_bytes_p50": float(
                    np.percentile(fallback, 50)
                ),
                "fallback_only_bytes_p90": float(
                    np.percentile(fallback, 90)
                ),
                "fallback_only_bytes_p95": float(
                    np.percentile(fallback, 95)
                ),
                "fallback_only_bytes_p99": float(
                    np.percentile(fallback, 99)
                ),
                "fallback_only_bytes_max": int(np.max(fallback)),
                "metadata_plus_fallback_bytes_mean": float(np.mean(total)),
                "metadata_plus_fallback_bytes_p50": float(
                    np.percentile(total, 50)
                ),
                "metadata_plus_fallback_bytes_p90": float(
                    np.percentile(total, 90)
                ),
                "metadata_plus_fallback_bytes_p95": float(
                    np.percentile(total, 95)
                ),
                "metadata_plus_fallback_bytes_p99": float(
                    np.percentile(total, 99)
                ),
                "metadata_plus_fallback_bytes_max": int(np.max(total)),
            }
        )
        summary.append(row)

    return detail_destination, summary, token_destination, {
        "projection_rows": projection_row_count,
        "expert_rows": expert_row_count,
        "layer_rows": layer_row_count,
        "token_rows": token_row_count,
        "incomplete_expert_groups": incomplete_expert_groups,
        "incomplete_layer_groups": incomplete_layer_groups,
        "incomplete_token_groups": incomplete_token_groups,
    }


def _memory_assumptions_path(
    supplied: str | Path | None,
) -> Path | None:
    if supplied is not None:
        raw = Path(supplied)
        candidates = (
            (raw,)
            if raw.is_absolute()
            else (Path.cwd() / raw, PROJECT_ROOT / raw)
        )
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved.is_file():
                return resolved
        raise SupplementalPostprocessError(
            f"memory assumptions file is absent: {supplied}"
        )
    for candidate in (
        PROJECT_ROOT / "config" / "memory_residency_assumptions.json",
        Path.cwd() / "config" / "memory_residency_assumptions.json",
    ):
        resolved = candidate.resolve()
        if resolved.is_file():
            return resolved
    return None


def _load_memory_assumptions(
    context: _Context,
    supplied: str | Path | None,
) -> _MemoryAssumptions | None:
    path = _memory_assumptions_path(supplied)
    if path is None:
        return None
    raw = _load_json(path)
    if raw.get("schema") != MEMORY_ASSUMPTIONS_SCHEMA:
        raise SupplementalPostprocessError(
            "memory assumptions use an unsupported schema"
        )
    if raw.get("byte_unit") != "binary bytes":
        raise SupplementalPostprocessError(
            "memory assumptions must use binary bytes"
        )
    _string(raw.get("purpose"), name="memory assumptions.purpose")
    fixed = _mapping(
        raw.get("fixed_components"),
        name="memory assumptions.fixed_components",
    )
    fixed_integer_fields = (
        "q8fp2_routed_base_bytes",
        "non_expert_backbone_bytes",
        "kv_cache_bytes",
        "runtime_scratch_bytes",
        "safety_allowance_bytes",
        "host_staging_cache_bytes",
    )
    normalized_fixed: dict[str, Any] = {}
    for field in fixed_integer_fields:
        normalized_fixed[field] = _integer(
            fixed.get(field),
            name=f"memory assumptions.fixed_components.{field}",
            minimum=0,
        )
    for field in (
        "q8fp2_routed_base_source",
        "non_expert_backbone_source",
        "kv_cache_assumption",
        "runtime_scratch_assumption",
        "safety_allowance_assumption",
        "host_staging_cache_assumption",
    ):
        normalized_fixed[field] = _string(
            fixed.get(field),
            name=f"memory assumptions.fixed_components.{field}",
        )

    gguf = dict(
        _mapping(
            raw.get("gguf_metadata_evidence"),
            name="memory assumptions.gguf_metadata_evidence",
        )
    )
    cache_policy = dict(
        _mapping(
            raw.get("cache_policy"),
            name="memory assumptions.cache_policy",
        )
    )
    for field in (
        "context_length_max",
        "attention_head_count",
        "attention_head_count_kv",
        "attention_key_length",
        "attention_value_length",
        "accounted_context_length",
    ):
        gguf[field] = _integer(
            gguf.get(field),
            name=f"memory assumptions.gguf_metadata_evidence.{field}",
            minimum=1,
        )
    if gguf.get("kv_cache_dtype") != "float16":
        raise SupplementalPostprocessError(
            "memory assumptions v1 requires float16 KV accounting"
        )
    for field in (
        "measured_hot_experts_per_layer",
        "prefetched_experts_per_current_layer",
        "all_routed_experts_per_layer",
        "layers",
    ):
        cache_policy[field] = _integer(
            cache_policy.get(field),
            name=f"memory assumptions.cache_policy.{field}",
            minimum=1,
        )
    cache_policy["hot_expert_selection"] = _string(
        cache_policy.get("hot_expert_selection"),
        name="memory assumptions.cache_policy.hot_expert_selection",
    )
    geometry = _mapping(
        context.resolved.get("geometry"), name="resolved_config.geometry"
    )
    if (
        cache_policy["layers"] != int(geometry["layers"])
        or cache_policy["all_routed_experts_per_layer"]
        != int(geometry["experts"])
        or cache_policy["prefetched_experts_per_current_layer"]
        != int(geometry["experts_per_token"])
    ):
        raise SupplementalPostprocessError(
            "memory cache policy disagrees with resolved model geometry"
        )
    derived_kv = (
        int(gguf["accounted_context_length"])
        * int(cache_policy["layers"])
        * int(gguf["attention_head_count_kv"])
        * (
            int(gguf["attention_key_length"])
            + int(gguf["attention_value_length"])
        )
        * 2
    )
    if derived_kv != normalized_fixed["kv_cache_bytes"]:
        raise SupplementalPostprocessError(
            "memory KV byte assumption disagrees with its GGUF formula"
        )

    raw_scenarios = _sequence(
        raw.get("scenarios"), name="memory assumptions.scenarios"
    )
    scenarios: list[Mapping[str, Any]] = []
    scenario_ids: list[str] = []
    for index, raw_scenario in enumerate(raw_scenarios):
        scenario = dict(
            _mapping(
                raw_scenario,
                name=f"memory assumptions.scenarios[{index}]",
            )
        )
        scenario_id = _string(
            scenario.get("id"),
            name=f"memory assumptions.scenarios[{index}].id",
        )
        if not isinstance(
            scenario.get("resident_layer_shared_basis"), bool
        ):
            raise SupplementalPostprocessError(
                "memory scenario resident_layer_shared_basis must be boolean"
            )
        for field in (
            "resident_expert_metadata",
            "streamed_expert_metadata",
        ):
            _string(
                scenario.get(field),
                name=f"memory assumptions.scenarios[{index}].{field}",
            )
        scenarios.append(scenario)
        scenario_ids.append(scenario_id)
    if tuple(scenario_ids) != MEMORY_SCENARIO_IDS:
        raise SupplementalPostprocessError(
            "memory assumptions must contain the five required scenarios in "
            "the v1 order"
        )
    fit_limit = _integer(
        raw.get("fit_limit_bytes"),
        name="memory assumptions.fit_limit_bytes",
        minimum=1,
    )
    fit_policy = _string(
        raw.get("fit_policy"), name="memory assumptions.fit_policy"
    )
    return _MemoryAssumptions(
        path=path,
        sha256=_sha256_file(path),
        fixed=normalized_fixed,
        gguf=gguf,
        cache_policy=cache_policy,
        scenarios=tuple(scenarios),
        fit_limit_bytes=fit_limit,
        fit_policy=fit_policy,
    )


def _selected_test_config(
    context: _Context,
) -> tuple[tuple[object, ...], str] | tuple[None, str]:
    selection = context.summary.get("selection")
    if not isinstance(selection, Mapping):
        return None, "summary.selection is unavailable"
    chosen = selection.get("chosen")
    if not isinstance(chosen, Mapping):
        return None, "summary.selection.chosen is unavailable"
    try:
        config = (
            "test",
            _string(chosen.get("codec"), name="summary.selection.chosen.codec"),
            _string(
                chosen.get("basis_method"),
                name="summary.selection.chosen.basis_method",
            ),
            _integer(
                chosen.get("rank"),
                name="summary.selection.chosen.rank",
                minimum=0,
            ),
            _integer(
                chosen.get("coefficient_precision"),
                name="summary.selection.chosen.coefficient_precision",
                minimum=1,
            ),
            context.target_dtype,
        )
    except SupplementalPostprocessError:
        raise
    return config, "validation-selected held-out operating point"


def _classified_metadata(
    record: Mapping[str, Any],
) -> dict[str, int] | None:
    components = record["metadata_components"]
    if components is None:
        return None
    required = {
        "basis",
        "coefficients",
        "coefficient_row_scales",
        "row_radii",
        "selector",
    }
    if not required.issubset(components):
        return None
    basis = int(components["basis"])
    coefficient = int(components["coefficients"]) + int(
        components["coefficient_row_scales"]
    )
    radius = int(components["row_radii"])
    selector = int(components["selector"])
    mask_index = (
        int(record["metadata_bytes"])
        - basis
        - coefficient
        - radius
        - selector
    )
    if mask_index < 0:
        raise SupplementalPostprocessError(
            "classified metadata components exceed total encoded metadata"
        )
    return {
        "basis_bytes": basis,
        "coefficient_bytes": coefficient,
        "radius_bytes": radius,
        "selector_bytes": selector,
        "mask_index_bytes": mask_index,
    }


def _memory_rows(
    context: _Context,
    observations: Sequence[dict[str, Any]],
    *,
    memory_assumptions: str | Path | None,
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    str,
]:
    assumptions = _load_memory_assumptions(context, memory_assumptions)
    if assumptions is None:
        return (
            [],
            [],
            "no external memory_residency_assumptions.json was supplied or "
            "auto-detected; residency is not inferred",
        )
    config, selection_reason = _selected_test_config(context)
    config_available = config is not None
    output_config: tuple[object, ...] = (
        config
        if config is not None
        else (
            "test",
            "selection_unavailable",
            "selection_unavailable",
            -1,
            -1,
            context.target_dtype,
        )
    )
    selected_records = (
        list(
            _project_observations(
                observations,
                (
                    *CONFIG_FIELDS,
                    "bound_grade",
                    "metadata_components",
                    "metadata_bytes",
                    "layer",
                    "projection",
                    "expert",
                    "sequence_id",
                    "token_position",
                ),
                predicate=lambda record: (
                    _config_key(record) == config
                    and record["bound_grade"] == "mathematical_sound"
                ),
            )
        )
        if config is not None
        else []
    )
    classified: list[tuple[dict[str, Any], dict[str, int]]] = []
    metadata_complete = bool(selected_records)
    for record in selected_records:
        component = _classified_metadata(record)
        if component is None:
            metadata_complete = False
            continue
        classified.append((record, component))
    if len(classified) != len(selected_records):
        metadata_complete = False

    basis_by_layer_projection: dict[tuple[int, str], int] = {}
    capacity_by_group: dict[tuple[int, str, int], dict[str, int]] = {}
    frequency: dict[tuple[int, int], set[tuple[str, int]]] = defaultdict(set)
    selected_by_token_layer: dict[
        tuple[str, int, int], set[int]
    ] = defaultdict(set)
    for record, component in classified:
        layer = int(record["layer"])
        projection = str(record["projection"])
        expert = int(record["expert"])
        layer_projection = (layer, projection)
        basis_by_layer_projection[layer_projection] = max(
            basis_by_layer_projection.get(layer_projection, 0),
            component["basis_bytes"],
        )
        group_key = (layer, projection, expert)
        destination = capacity_by_group.setdefault(
            group_key,
            {
                "coefficient_bytes": 0,
                "radius_bytes": 0,
                "selector_bytes": 0,
                "mask_index_bytes": 0,
            },
        )
        for field in destination:
            destination[field] = max(destination[field], component[field])
        if projection == "gate":
            occurrence = (
                str(record["sequence_id"]),
                int(record["token_position"]),
            )
            frequency[(layer, expert)].add(occurrence)
            selected_by_token_layer[
                (occurrence[0], occurrence[1], layer)
            ].add(expert)

    policy = assumptions.cache_policy
    layer_count = int(policy["layers"])
    hot_count = int(policy["measured_hot_experts_per_layer"])
    prefetch_count = int(policy["prefetched_experts_per_current_layer"])
    expected_layer_projections = {
        (layer, projection)
        for layer in range(layer_count)
        for projection in ("gate", "up", "down")
    }
    if set(basis_by_layer_projection) != expected_layer_projections:
        metadata_complete = False

    def empty_components() -> dict[str, int]:
        return {
            "basis_bytes": 0,
            "coefficient_bytes": 0,
            "radius_bytes": 0,
            "selector_bytes": 0,
            "mask_index_bytes": 0,
        }

    def add_group(
        destination: dict[str, int],
        layer: int,
        expert: int,
    ) -> bool:
        complete = True
        for projection in ("gate", "up", "down"):
            component = capacity_by_group.get((layer, projection, expert))
            if component is None:
                complete = False
                continue
            for field, value in component.items():
                destination[field] += value
        return complete

    basis_total = sum(basis_by_layer_projection.values())
    hot_components = empty_components()
    hot_complete = True
    hot_experts_by_layer: dict[int, tuple[int, ...]] = {}
    for layer in range(layer_count):
        ranked = sorted(
            (
                (len(occurrences), expert)
                for (observed_layer, expert), occurrences in frequency.items()
                if observed_layer == layer
            ),
            key=lambda item: (-item[0], item[1]),
        )
        experts = tuple(expert for _, expert in ranked[:hot_count])
        hot_experts_by_layer[layer] = experts
        if len(experts) != hot_count:
            hot_complete = False
        for expert in experts:
            hot_complete &= add_group(hot_components, layer, expert)

    selected_candidates: list[tuple[int, set[int], dict[str, int]]] = []
    selected_complete = True
    for (_, _, layer), experts in selected_by_token_layer.items():
        if len(experts) != prefetch_count:
            selected_complete = False
            continue
        components = empty_components()
        for expert in experts:
            selected_complete &= add_group(components, layer, expert)
        selected_candidates.append((layer, experts, components))
    if not selected_candidates:
        selected_complete = False

    def maximum_components(
        candidates: Sequence[Mapping[str, int]],
    ) -> dict[str, int]:
        if not candidates:
            return empty_components()
        return {
            field: max(int(candidate[field]) for candidate in candidates)
            for field in empty_components()
        }

    selected_components = maximum_components(
        [components for _, _, components in selected_candidates]
    )
    cold_candidates: list[dict[str, int]] = []
    cold_complete = selected_complete
    for layer, experts, _ in selected_candidates:
        components = empty_components()
        for expert in experts.difference(hot_experts_by_layer[layer]):
            cold_complete &= add_group(components, layer, expert)
        cold_candidates.append(components)
    cold_components = maximum_components(cold_candidates)

    basis_stream_capacity = (
        max(basis_by_layer_projection.values())
        if basis_by_layer_projection
        else 0
    )
    metadata_complete &= selected_complete

    fixed = assumptions.fixed
    q8_bytes = int(fixed["q8fp2_routed_base_bytes"])
    backbone_bytes = int(fixed["non_expert_backbone_bytes"])
    kv_bytes = int(fixed["kv_cache_bytes"])
    runtime_scratch = int(fixed["runtime_scratch_bytes"])
    safety = int(fixed["safety_allowance_bytes"])
    host_staging = int(fixed["host_staging_cache_bytes"])
    fixed_vram = (
        q8_bytes
        + backbone_bytes
        + kv_bytes
        + runtime_scratch
        + safety
    )

    memory_rows: list[dict[str, object]] = []
    evidence_rows: list[dict[str, object]] = []
    for scenario in assumptions.scenarios:
        scenario_id = str(scenario["id"])
        if scenario_id == "all_metadata_streamed_cold":
            device_metadata = dict(selected_components)
            device_metadata["basis_bytes"] += basis_stream_capacity
            stream_components = dict(device_metadata)
            scenario_complete = metadata_complete
        elif scenario_id == "measured_hot_expert_cache":
            device_metadata = {
                field: hot_components[field] + cold_components[field]
                for field in empty_components()
            }
            device_metadata["basis_bytes"] += basis_stream_capacity
            stream_components = dict(cold_components)
            stream_components["basis_bytes"] += basis_stream_capacity
            scenario_complete = (
                metadata_complete and hot_complete and cold_complete
            )
        elif scenario_id == "currently_prefetched_experts_only":
            device_metadata = dict(selected_components)
            device_metadata["basis_bytes"] += basis_stream_capacity
            stream_components = empty_components()
            scenario_complete = metadata_complete
        elif scenario_id == (
            "layer_shared_basis_resident_expert_coefficients_streamed"
        ):
            device_metadata = dict(selected_components)
            device_metadata["basis_bytes"] = basis_total
            stream_components = dict(selected_components)
            stream_components["basis_bytes"] = 0
            scenario_complete = metadata_complete
        elif scenario_id == (
            "layer_shared_basis_and_hot_expert_coefficients_resident"
        ):
            device_metadata = {
                field: hot_components[field] + cold_components[field]
                for field in empty_components()
            }
            device_metadata["basis_bytes"] = basis_total
            stream_components = dict(cold_components)
            stream_components["basis_bytes"] = 0
            scenario_complete = (
                metadata_complete and hot_complete and cold_complete
            )
        else:  # pragma: no cover - schema validation above
            raise AssertionError(scenario_id)

        stream_buffer = sum(stream_components.values())
        unknown_metadata = not (config_available and scenario_complete)
        metadata_values: dict[str, int | str] = {
            field: ("" if unknown_metadata else device_metadata[field])
            for field in (
                "basis_bytes",
                "coefficient_bytes",
                "radius_bytes",
                "selector_bytes",
                "mask_index_bytes",
            )
        }
        known_resident_metadata = (
            sum(int(value) for value in metadata_values.values())
            if not unknown_metadata
            else None
        )
        total_vram_known = (
            fixed_vram
            + (
                0
                if known_resident_metadata is None
                else known_resident_metadata
            )
        )
        if known_resident_metadata is None:
            total_vram: int | str = ""
            fits: bool | str = (
                False
                if fixed_vram > assumptions.fit_limit_bytes
                else "indeterminate"
            )
        else:
            total_vram = total_vram_known
            fits = total_vram_known <= assumptions.fit_limit_bytes
        total_ram: int | str = (
            ""
            if unknown_metadata
            else host_staging + stream_buffer
        )
        row = _common(context, output_config)
        row.update(
            {
                "residency_scenario": scenario_id,
                "q8fp2_base_bytes": q8_bytes,
                "non_expert_backbone_bytes": backbone_bytes,
                **metadata_values,
                "kv_cache_bytes": kv_bytes,
                "scratch_bytes": runtime_scratch + safety,
                "total_ram_bytes": total_ram,
                "total_eventual_vram_bytes": total_vram,
                "fits_12gib": fits,
            }
        )
        memory_rows.append(row)

        component_evidence = (
            (
                "q8fp2_base_bytes",
                q8_bytes,
                "user_supplied_measured",
                fixed["q8fp2_routed_base_source"],
                "vram",
                "GPU-resident; not also counted as physically resident RAM",
            ),
            (
                "non_expert_backbone_bytes",
                backbone_bytes,
                "user_supplied_measured",
                fixed["non_expert_backbone_source"],
                "vram",
                "GPU-resident; not also counted as physically resident RAM",
            ),
            (
                "kv_cache_bytes",
                kv_bytes,
                "derived_assumption",
                fixed["kv_cache_assumption"],
                "vram",
                "Explicit 4096-token float16 KV calculation",
            ),
            (
                "runtime_scratch_bytes",
                runtime_scratch,
                "unmeasured_conservative_assumption",
                fixed["runtime_scratch_assumption"],
                "vram",
                "Engineering allowance, not a measured runtime peak",
            ),
            (
                "safety_allowance_bytes",
                safety,
                "conservative_assumption",
                fixed["safety_allowance_assumption"],
                "vram",
                "Added to eventual VRAM before the fit decision",
            ),
            (
                "host_staging_cache_bytes",
                host_staging,
                "conservative_assumption",
                fixed["host_staging_cache_assumption"],
                "host_ram",
                "Bounded staging/cache; GGUF mmap and OS page cache excluded",
            ),
            (
                "streamed_metadata_buffer_bytes",
                "" if unknown_metadata else stream_buffer,
                (
                    "unavailable"
                    if unknown_metadata
                    else "authenticated_held_out_maximum"
                ),
                selection_reason,
                "host_ram",
                "Maximum one-at-a-time refreshed metadata buffer capacity",
            ),
        )
        for (
            component_name,
            component_bytes,
            evidence_kind,
            source,
            residency,
            note,
        ) in component_evidence:
            evidence = _common(context, output_config)
            evidence.update(
                {
                    "residency_scenario": scenario_id,
                    "component": component_name,
                    "bytes": component_bytes,
                    "evidence_kind": evidence_kind,
                    "source": source,
                    "residency": residency,
                    "semantic_note": note,
                    "assumptions_sha256": assumptions.sha256,
                }
            )
            evidence_rows.append(evidence)
        for field in (
            "basis_bytes",
            "coefficient_bytes",
            "radius_bytes",
            "selector_bytes",
            "mask_index_bytes",
        ):
            evidence = _common(context, output_config)
            evidence.update(
                {
                    "residency_scenario": scenario_id,
                    "component": field,
                    "bytes": metadata_values[field],
                    "evidence_kind": (
                        "unavailable"
                        if unknown_metadata
                        else "authenticated_held_out_maximum_capacity"
                    ),
                    "source": selection_reason,
                    "residency": "vram",
                    "semantic_note": (
                        "GPU working-set capacity, including cached metadata "
                        "and any current streamed/prefetched buffer; stable "
                        "basis/coefficients are reusable, while radii, "
                        "selectors, masks, indices and encoding overhead are "
                        "refreshed occurrence-dependent buffer capacity"
                    ),
                    "assumptions_sha256": assumptions.sha256,
                }
            )
            evidence_rows.append(evidence)
        unavailable = _common(context, output_config)
        unavailable.update(
            {
                "residency_scenario": scenario_id,
                "component": "other_cpu_runtime_and_os_page_cache",
                "bytes": "",
                "evidence_kind": "unavailable",
                "source": "not measured by the scenario assumptions",
                "residency": "host_ram",
                "semantic_note": (
                    "total_ram_bytes is a bounded staging/current-metadata "
                    "capacity, not current-experiment peak RAM"
                ),
                "assumptions_sha256": assumptions.sha256,
            }
        )
        evidence_rows.append(unavailable)

    reason = (
        f"five external v1 scenarios from {assumptions.path} "
        f"(sha256={assumptions.sha256}); selected_metadata_complete="
        f"{metadata_complete}; {selection_reason}; fixed base/backbone are "
        "VRAM-only, total RAM is bounded staging/current metadata and excludes "
        "GGUF mmap, other CPU runtime, and OS page cache"
    )
    return memory_rows, evidence_rows, reason


def _configuration_grade_rows(
    context: _Context,
    observations: Sequence[dict[str, Any]],
    *,
    output: _RowSpool | None = None,
) -> tuple[Sequence[dict[str, object]], int]:
    destination: list[dict[str, object]] | _RowSpool = (
        [] if output is None else output
    )
    missing = 0
    projected = _project_observations(
        observations,
        (
            *CONFIG_FIELDS,
            "sequence_id",
            "token_position",
            "layer",
            "expert",
            "projection",
            "bound_grade",
            "metadata_grade",
            "result_relative_path",
        ),
    )
    for record in projected:
        if not record["bound_grade"] or not record["metadata_grade"]:
            missing += 1
        row = _common(context, _config_key(record))
        row.update(
            {
                "sequence_id": record["sequence_id"],
                "token_position": record["token_position"],
                "layer": record["layer"],
                "expert": record["expert"],
                "projection": record["projection"],
                "bound_grade": record["bound_grade"],
                "metadata_grade": record["metadata_grade"],
                "source_result": record["result_relative_path"],
            }
        )
        destination.append(row)
    if isinstance(destination, _RowSpool):
        destination.commit()
    return destination, missing


def _ideal_comparison_rows(
    context: _Context,
    observations: Sequence[dict[str, Any]],
    *,
    output: _RowSpool | None = None,
) -> tuple[Sequence[dict[str, object]], int, int]:
    def match_key(record: Mapping[str, Any]) -> tuple[object, ...]:
        return (
            record["split"],
            record["codec"],
            record["basis_method"],
            record["rank"],
            record["target_dtype"],
            record["sequence_id"],
            record["token_position"],
            record["layer"],
            record["expert"],
            record["projection"],
        )

    projected = _project_observations(
        observations,
        (
            *CONFIG_FIELDS,
            "sequence_id",
            "token_position",
            "layer",
            "expert",
            "projection",
            "metadata_grade",
            "bound_grade",
            "rows_unresolved",
            "total_repair_bytes",
            "complete_vector_sealed",
            "ideal_geometry",
        ),
    )
    groups = _grouped(projected, match_key)
    destination: list[dict[str, object]] | _RowSpool = (
        [] if output is None else output
    )
    unmatched_ideal = 0
    ideal_controls = 0
    for _, records in groups.items():
        candidates = sorted(
            (
                record
                for record in records
                if record["metadata_grade"] == "deployable_metadata"
            ),
            key=lambda record: int(record["coefficient_precision"]),
        )
        for source in records:
            ideal = source["ideal_geometry"]
            if ideal is None:
                continue
            ideal_controls += 1
            if not candidates:
                unmatched_ideal += 1
                continue
            for candidate in candidates:
                deployable_unresolved = int(
                    candidate["rows_unresolved"]
                )
                ideal_unresolved = int(ideal["rows_unresolved"])
                deployable_bytes = int(
                    candidate["total_repair_bytes"]
                )
                ideal_bytes = int(ideal["total_repair_bytes"])
                row = _common(context, _config_key(candidate))
                row.update(
                    {
                        "sequence_id": candidate["sequence_id"],
                        "token_position": candidate["token_position"],
                        "layer": candidate["layer"],
                        "expert": candidate["expert"],
                        "projection": candidate["projection"],
                        "deployable_bound_grade": candidate[
                            "bound_grade"
                        ],
                        "deployable_metadata_grade": candidate[
                            "metadata_grade"
                        ],
                        "ideal_bound_grade": ideal["bound_grade"],
                        "ideal_definition": ideal["definition"],
                        "ideal_source_coefficient_precision": source[
                            "coefficient_precision"
                        ],
                        "deployable_rows_unresolved": deployable_unresolved,
                        "ideal_rows_unresolved": ideal_unresolved,
                        "unresolved_row_delta": (
                            deployable_unresolved - ideal_unresolved
                        ),
                        "deployable_total_repair_bytes": deployable_bytes,
                        "ideal_total_repair_bytes": ideal_bytes,
                        "repair_byte_delta": (
                            deployable_bytes - ideal_bytes
                        ),
                        "deployable_complete_vector_sealed": candidate[
                            "complete_vector_sealed"
                        ],
                        "ideal_complete_vector_sealed": ideal[
                            "complete_vector_sealed"
                        ],
                        "ideal_interval_misses": ideal[
                            "interval_misses"
                        ],
                        "ideal_sealed_value_mismatches": ideal[
                            "sealed_value_mismatches"
                        ],
                    }
                )
                destination.append(row)
    if isinstance(destination, _RowSpool):
        destination.commit()
    return destination, unmatched_ideal, ideal_controls


def _validate_deficit_stats(
    value: object,
    *,
    name: str,
    expected_count: int,
) -> dict[str, int | float | None]:
    raw = _mapping(value, name=name)
    if set(raw) != set(_SEAL_DEFICIT_STAT_FIELDS):
        raise SupplementalPostprocessError(
            f"{name} has an unexpected statistics schema"
        )
    count = _integer(raw.get("count"), name=f"{name}.count", minimum=0)
    finite_count = _integer(
        raw.get("finite_count"),
        name=f"{name}.finite_count",
        minimum=0,
    )
    if count != expected_count or finite_count > count:
        raise SupplementalPostprocessError(
            f"{name} count does not match its selected unresolved population"
        )
    result: dict[str, int | float | None] = {
        "count": count,
        "finite_count": finite_count,
    }
    numeric_names = _SEAL_DEFICIT_STAT_FIELDS[2:]
    for field in numeric_names:
        raw_number = raw.get(field)
        if raw_number is None:
            result[field] = None
        else:
            result[field] = _number(
                raw_number, name=f"{name}.{field}"
            )
    if finite_count == 0:
        if any(result[field] is not None for field in numeric_names):
            raise SupplementalPostprocessError(
                f"{name} reports values with no finite samples"
            )
        return result
    if any(result[field] is None for field in numeric_names):
        raise SupplementalPostprocessError(
            f"{name} omits statistics for finite samples"
        )
    ordered = [
        float(result[field])
        for field in (
            "minimum",
            "p10",
            "p50",
            "p90",
            "p95",
            "p99",
            "maximum",
        )
    ]
    if any(left > right for left, right in zip(ordered, ordered[1:])):
        raise SupplementalPostprocessError(
            f"{name} quantiles are not monotone"
        )
    mean = float(result["mean"])
    tolerated_minimum = ordered[0]
    tolerated_maximum = ordered[-1]
    for _ in range(_SEAL_DEFICIT_MEAN_EXTREMA_TOLERANCE_ULPS):
        tolerated_minimum = math.nextafter(tolerated_minimum, -math.inf)
        tolerated_maximum = math.nextafter(tolerated_maximum, math.inf)
    if mean < tolerated_minimum or mean > tolerated_maximum:
        raise SupplementalPostprocessError(
            f"{name}.mean lies outside its extrema"
        )
    return result


def _validate_deficit_histogram(
    value: object,
    *,
    unresolved_rows: int,
    finite_count: int,
) -> dict[str, object]:
    name = "unresolved_row_geometry.endpoint_deficit_local_ulps_histogram"
    raw = _mapping(value, name=name)
    expected_fields = {
        "scale",
        "bin_start",
        "bin_width",
        "bin_count",
        "zero_count",
        "underflow_count",
        "overflow_count",
        "finite_nonnegative_count",
        "nonfinite_count",
        "counts",
    }
    if set(raw) != expected_fields:
        raise SupplementalPostprocessError(
            f"{name} has an unexpected histogram schema"
        )
    if raw.get("scale") != "log2_local_ulp":
        raise SupplementalPostprocessError(
            f"{name}.scale must be log2_local_ulp"
        )
    bin_start = _number(raw.get("bin_start"), name=f"{name}.bin_start")
    bin_width = _number(raw.get("bin_width"), name=f"{name}.bin_width")
    bin_count = _integer(
        raw.get("bin_count"), name=f"{name}.bin_count", minimum=1
    )
    if (
        bin_start != -32.0
        or bin_width != 0.5
        or bin_count != 192
    ):
        raise SupplementalPostprocessError(
            f"{name} does not use the v1 fixed histogram grid"
        )
    counts = [
        _integer(item, name=f"{name}.counts item", minimum=0)
        for item in _sequence(raw.get("counts"), name=f"{name}.counts")
    ]
    if len(counts) != bin_count:
        raise SupplementalPostprocessError(
            f"{name}.counts length differs from bin_count"
        )
    zero_count = _integer(
        raw.get("zero_count"), name=f"{name}.zero_count", minimum=0
    )
    underflow = _integer(
        raw.get("underflow_count"),
        name=f"{name}.underflow_count",
        minimum=0,
    )
    overflow = _integer(
        raw.get("overflow_count"),
        name=f"{name}.overflow_count",
        minimum=0,
    )
    finite = _integer(
        raw.get("finite_nonnegative_count"),
        name=f"{name}.finite_nonnegative_count",
        minimum=0,
    )
    nonfinite = _integer(
        raw.get("nonfinite_count"),
        name=f"{name}.nonfinite_count",
        minimum=0,
    )
    if zero_count + underflow + overflow + sum(counts) != finite:
        raise SupplementalPostprocessError(
            f"{name} component counts do not equal its finite count"
        )
    if finite != finite_count or finite + nonfinite != unresolved_rows:
        raise SupplementalPostprocessError(
            f"{name} population differs from endpoint-deficit statistics"
        )
    return {
        "scale": "log2_local_ulp",
        "bin_start": bin_start,
        "bin_width": bin_width,
        "bin_count": bin_count,
        "zero_count": zero_count,
        "underflow_count": underflow,
        "overflow_count": overflow,
        "finite_nonnegative_count": finite,
        "nonfinite_count": nonfinite,
        "counts": counts,
    }


def _validate_deficit_progress(
    value: object,
    *,
    rank: int,
) -> dict[str, object] | None:
    if value is None:
        return None
    name = "unresolved_row_geometry.progress_from_previous_rank"
    raw = _mapping(value, name=name)
    expected = {
        "previous_rank",
        "comparable_unresolved_rows",
        "deficit_reduction_local_ulps",
        "improved_count",
        "unchanged_count",
        "worsened_count",
        "improved_fraction",
        "worsened_fraction",
    }
    if set(raw) != expected:
        raise SupplementalPostprocessError(
            f"{name} has an unexpected progress schema"
        )
    previous_rank = _integer(
        raw.get("previous_rank"), name=f"{name}.previous_rank", minimum=0
    )
    if previous_rank >= rank:
        raise SupplementalPostprocessError(
            f"{name}.previous_rank must precede the current rank"
        )
    comparable = _integer(
        raw.get("comparable_unresolved_rows"),
        name=f"{name}.comparable_unresolved_rows",
        minimum=0,
    )
    improved = _integer(
        raw.get("improved_count"),
        name=f"{name}.improved_count",
        minimum=0,
    )
    unchanged = _integer(
        raw.get("unchanged_count"),
        name=f"{name}.unchanged_count",
        minimum=0,
    )
    worsened = _integer(
        raw.get("worsened_count"),
        name=f"{name}.worsened_count",
        minimum=0,
    )
    if improved + unchanged + worsened != comparable:
        raise SupplementalPostprocessError(
            f"{name} outcome counts do not equal comparable rows"
        )
    stats = _validate_deficit_stats(
        raw.get("deficit_reduction_local_ulps"),
        name=f"{name}.deficit_reduction_local_ulps",
        expected_count=comparable,
    )
    expected_improved = improved / comparable if comparable else None
    expected_worsened = worsened / comparable if comparable else None
    for field, expected_fraction in (
        ("improved_fraction", expected_improved),
        ("worsened_fraction", expected_worsened),
    ):
        actual = raw.get(field)
        if expected_fraction is None:
            if actual is not None:
                raise SupplementalPostprocessError(
                    f"{name}.{field} must be null for zero comparable rows"
                )
        elif not math.isclose(
            _number(actual, name=f"{name}.{field}"),
            expected_fraction,
            rel_tol=1e-12,
            abs_tol=1e-15,
        ):
            raise SupplementalPostprocessError(
                f"{name}.{field} disagrees with its exact count"
            )
    return {
        "previous_rank": previous_rank,
        "comparable_unresolved_rows": comparable,
        "deficit_reduction_local_ulps": stats,
        "improved_count": improved,
        "unchanged_count": unchanged,
        "worsened_count": worsened,
        "improved_fraction": expected_improved,
        "worsened_fraction": expected_worsened,
    }


def _validate_deficit_payload(
    record: Mapping[str, Any],
    raw_value: object,
) -> dict[str, object]:
    name = "configuration.unresolved_row_geometry"
    raw = _mapping(raw_value, name=name)
    expected_fields = {
        "schema",
        "diagnostic_id",
        "definition",
        "normalization",
        "rows",
        "unresolved_rows",
        "centre_correct_cell_count",
        "centre_wrong_cell_count",
        "not_rescuable_by_same_centre_radius_shrink_count",
        *_SEAL_DEFICIT_STAT_NAMES,
        "within_local_ulp_threshold_counts",
        "within_local_ulp_threshold_fractions",
        "endpoint_deficit_local_ulps_histogram",
        "progress_from_previous_rank",
    }
    if set(raw) != expected_fields:
        raise SupplementalPostprocessError(
            f"{name} has an unexpected v1 payload schema"
        )
    if raw.get("schema") != SEAL_DEFICIT_GEOMETRY_SCHEMA:
        raise SupplementalPostprocessError(
            f"{name}.schema is not {SEAL_DEFICIT_GEOMETRY_SCHEMA}"
        )
    if raw.get("diagnostic_id") != "target_cell_endpoint_deficit_loghist_v1":
        raise SupplementalPostprocessError(
            f"{name}.diagnostic_id is not the authenticated v1 diagnostic"
        )
    _string(raw.get("definition"), name=f"{name}.definition")
    _string(raw.get("normalization"), name=f"{name}.normalization")
    rows = _integer(raw.get("rows"), name=f"{name}.rows", minimum=0)
    unresolved = _integer(
        raw.get("unresolved_rows"),
        name=f"{name}.unresolved_rows",
        minimum=0,
    )
    if rows != int(record["rows"]) or unresolved != int(
        record["rows_unresolved"]
    ):
        raise SupplementalPostprocessError(
            f"{name} row counts disagree with authenticated configuration"
        )
    centre_correct = _integer(
        raw.get("centre_correct_cell_count"),
        name=f"{name}.centre_correct_cell_count",
        minimum=0,
    )
    centre_wrong = _integer(
        raw.get("centre_wrong_cell_count"),
        name=f"{name}.centre_wrong_cell_count",
        minimum=0,
    )
    not_rescuable = _integer(
        raw.get("not_rescuable_by_same_centre_radius_shrink_count"),
        name=(
            f"{name}."
            "not_rescuable_by_same_centre_radius_shrink_count"
        ),
        minimum=0,
    )
    if (
        centre_correct + centre_wrong != unresolved
        or not_rescuable != centre_wrong
    ):
        raise SupplementalPostprocessError(
            f"{name} centre-cell counts are inconsistent"
        )
    expected_stat_counts = {
        "endpoint_deficit_absolute": unresolved,
        "endpoint_deficit_local_ulps": unresolved,
        "endpoint_deficit_cell_widths": unresolved,
        "lower_endpoint_overrun_local_ulps": unresolved,
        "upper_endpoint_overrun_local_ulps": unresolved,
        "same_centre_required_radius_reduction_local_ulps": centre_correct,
        "centre_distance_to_target_cell_local_ulps": centre_wrong,
        "required_radius_reduction_fraction": centre_correct,
    }
    stats = {
        stat_name: _validate_deficit_stats(
            raw.get(stat_name),
            name=f"{name}.{stat_name}",
            expected_count=expected_stat_counts[stat_name],
        )
        for stat_name in _SEAL_DEFICIT_STAT_NAMES
    }
    histogram = _validate_deficit_histogram(
        raw.get("endpoint_deficit_local_ulps_histogram"),
        unresolved_rows=unresolved,
        finite_count=int(
            stats["endpoint_deficit_local_ulps"]["finite_count"]
        ),
    )
    raw_counts = _mapping(
        raw.get("within_local_ulp_threshold_counts"),
        name=f"{name}.within_local_ulp_threshold_counts",
    )
    raw_fractions = _mapping(
        raw.get("within_local_ulp_threshold_fractions"),
        name=f"{name}.within_local_ulp_threshold_fractions",
    )
    if (
        set(raw_counts) != set(_SEAL_DEFICIT_THRESHOLD_LABELS)
        or set(raw_fractions) != set(_SEAL_DEFICIT_THRESHOLD_LABELS)
    ):
        raise SupplementalPostprocessError(
            f"{name} threshold grid differs from the v1 contract"
        )
    threshold_counts: dict[str, int] = {}
    threshold_fractions: dict[str, float | None] = {}
    previous_count = -1
    for label in _SEAL_DEFICIT_THRESHOLD_LABELS:
        count = _integer(
            raw_counts.get(label),
            name=f"{name}.threshold_counts[{label}]",
            minimum=0,
        )
        if count < previous_count or count > centre_correct:
            raise SupplementalPostprocessError(
                f"{name} threshold counts are not cumulative and bounded"
            )
        previous_count = count
        expected_fraction = count / unresolved if unresolved else None
        raw_fraction = raw_fractions.get(label)
        if expected_fraction is None:
            if raw_fraction is not None:
                raise SupplementalPostprocessError(
                    f"{name} threshold fraction must be null for zero rows"
                )
        elif not math.isclose(
            _number(
                raw_fraction,
                name=f"{name}.threshold_fractions[{label}]",
            ),
            expected_fraction,
            rel_tol=1e-12,
            abs_tol=1e-15,
        ):
            raise SupplementalPostprocessError(
                f"{name} threshold fraction disagrees with its count"
            )
        threshold_counts[label] = count
        threshold_fractions[label] = expected_fraction
    progress = _validate_deficit_progress(
        raw.get("progress_from_previous_rank"),
        rank=int(record["rank"]),
    )
    return {
        "rows": rows,
        "unresolved_rows": unresolved,
        "centre_correct_cell_count": centre_correct,
        "centre_wrong_cell_count": centre_wrong,
        "not_rescuable_by_same_centre_radius_shrink_count": not_rescuable,
        "stats": stats,
        "histogram": histogram,
        "threshold_counts": threshold_counts,
        "threshold_fractions": threshold_fractions,
        "progress": progress,
    }


def _merge_deficit_stats(
    values: Sequence[Mapping[str, int | float | None]],
) -> dict[str, int | float | str]:
    count = sum(int(value["count"]) for value in values)
    finite_count = sum(int(value["finite_count"]) for value in values)
    if finite_count == 0:
        return {
            "count": count,
            "finite_count": 0,
            "mean": "",
            "minimum": "",
            "maximum": "",
        }
    mean = sum(
        int(value["finite_count"]) * float(value["mean"])
        for value in values
        if int(value["finite_count"])
    ) / finite_count
    minima = [
        float(value["minimum"])
        for value in values
        if int(value["finite_count"])
    ]
    maxima = [
        float(value["maximum"])
        for value in values
        if int(value["finite_count"])
    ]
    return {
        "count": count,
        "finite_count": finite_count,
        "mean": mean,
        "minimum": min(minima),
        "maximum": max(maxima),
    }


def _merge_deficit_histograms(
    values: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    first = values[0]
    for value in values[1:]:
        for field in ("scale", "bin_start", "bin_width", "bin_count"):
            if value[field] != first[field]:
                raise SupplementalPostprocessError(
                    "seal-deficit histogram grids differ within one "
                    "operating point"
                )
    counts = np.sum(
        np.asarray([value["counts"] for value in values], dtype=np.int64),
        axis=0,
        dtype=np.int64,
    )
    return {
        "scale": first["scale"],
        "bin_start": first["bin_start"],
        "bin_width": first["bin_width"],
        "bin_count": first["bin_count"],
        "zero_count": sum(int(value["zero_count"]) for value in values),
        "underflow_count": sum(
            int(value["underflow_count"]) for value in values
        ),
        "overflow_count": sum(
            int(value["overflow_count"]) for value in values
        ),
        "finite_nonnegative_count": sum(
            int(value["finite_nonnegative_count"]) for value in values
        ),
        "nonfinite_count": sum(
            int(value["nonfinite_count"]) for value in values
        ),
        "counts": counts.tolist(),
    }


def _collapse_deficit_payloads(
    payloads: Sequence[Mapping[str, Any]],
) -> dict[str, object]:
    if not payloads:
        raise SupplementalPostprocessError(
            "cannot collapse an empty seal-deficit payload batch"
        )
    progress_values = [payload["progress"] for payload in payloads]
    if all(progress is None for progress in progress_values):
        progress: dict[str, object] | None = None
    elif any(progress is None for progress in progress_values):
        raise SupplementalPostprocessError(
            "seal-deficit progress is missing for only part of one "
            "operating point"
        )
    else:
        typed = [
            value for value in progress_values if value is not None
        ]
        previous_ranks = {
            int(value["previous_rank"]) for value in typed
        }
        if len(previous_ranks) != 1:
            raise SupplementalPostprocessError(
                "seal-deficit previous ranks differ within one operating "
                "point"
            )
        comparable = sum(
            int(value["comparable_unresolved_rows"]) for value in typed
        )
        improved = sum(int(value["improved_count"]) for value in typed)
        unchanged = sum(int(value["unchanged_count"]) for value in typed)
        worsened = sum(int(value["worsened_count"]) for value in typed)
        if improved + unchanged + worsened != comparable:
            raise SupplementalPostprocessError(
                "merged seal-deficit progress counts are inconsistent"
            )
        progress = {
            "previous_rank": next(iter(previous_ranks)),
            "comparable_unresolved_rows": comparable,
            "deficit_reduction_local_ulps": _merge_deficit_stats(
                [
                    value["deficit_reduction_local_ulps"]
                    for value in typed
                ]
            ),
            "improved_count": improved,
            "unchanged_count": unchanged,
            "worsened_count": worsened,
            "improved_fraction": (
                improved / comparable if comparable else None
            ),
            "worsened_fraction": (
                worsened / comparable if comparable else None
            ),
        }
    return {
        "rows": sum(int(payload["rows"]) for payload in payloads),
        "unresolved_rows": sum(
            int(payload["unresolved_rows"]) for payload in payloads
        ),
        "centre_correct_cell_count": sum(
            int(payload["centre_correct_cell_count"])
            for payload in payloads
        ),
        "centre_wrong_cell_count": sum(
            int(payload["centre_wrong_cell_count"])
            for payload in payloads
        ),
        "not_rescuable_by_same_centre_radius_shrink_count": sum(
            int(
                payload[
                    "not_rescuable_by_same_centre_radius_shrink_count"
                ]
            )
            for payload in payloads
        ),
        "stats": {
            name: _merge_deficit_stats(
                [payload["stats"][name] for payload in payloads]
            )
            for name in _SEAL_DEFICIT_STAT_NAMES
        },
        "histogram": _merge_deficit_histograms(
            [payload["histogram"] for payload in payloads]
        ),
        "threshold_counts": {
            label: sum(
                int(payload["threshold_counts"][label])
                for payload in payloads
            )
            for label in _SEAL_DEFICIT_THRESHOLD_LABELS
        },
        "progress": progress,
    }


def _histogram_quantile_bounds(
    histogram: Mapping[str, object],
    quantile: float,
    *,
    exact_maximum: float | str,
) -> tuple[float | str, float | str]:
    total = int(histogram["finite_nonnegative_count"])
    if total == 0:
        return "", ""
    target = max(1, math.ceil(float(quantile) * total))
    cumulative = int(histogram["zero_count"])
    if target <= cumulative:
        return 0.0, 0.0
    start = float(histogram["bin_start"])
    width = float(histogram["bin_width"])
    underflow = int(histogram["underflow_count"])
    cumulative += underflow
    if target <= cumulative:
        return 0.0, 2.0**start
    for index, raw_count in enumerate(histogram["counts"]):
        cumulative += int(raw_count)
        if target <= cumulative:
            lower = 2.0 ** (start + index * width)
            upper = 2.0 ** (start + (index + 1) * width)
            if exact_maximum != "":
                upper = min(upper, float(exact_maximum))
            return lower, upper
    if target <= cumulative + int(histogram["overflow_count"]):
        lower = 2.0 ** (
            start + int(histogram["bin_count"]) * width
        )
        return lower, exact_maximum
    raise SupplementalPostprocessError(
        "seal-deficit histogram cannot locate a declared finite quantile"
    )


def _canonical_json_sha256(value: object) -> str:
    try:
        encoded = (
            json.dumps(
                value,
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise SupplementalPostprocessError(
            "down-aggregate scientific payload is not canonical JSON"
        ) from exc
    return hashlib.sha256(encoded).hexdigest()


def _down_aggregate_candidates(
    context: _Context,
    supplied: str | Path | None,
    *,
    output: _RowSpool | None = None,
) -> tuple[Sequence[dict[str, Any]], dict[str, object]]:
    if supplied is None:
        return [], {
            "provided": False,
            "records": 0,
            "payloads": 0,
            "missing_ranks": list(SEAL_DEFICIT_RANKS),
            "source": "not supplied",
        }
    raw_path = Path(supplied)
    candidates = (
        (raw_path,)
        if raw_path.is_absolute()
        else (
            Path.cwd() / raw_path,
            context.run_dir / raw_path,
            PROJECT_ROOT / raw_path,
        )
    )
    directory: Path | None = None
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_dir():
            directory = resolved
            break
    if directory is None:
        raise SupplementalPostprocessError(
            f"down-aggregate directory is absent: {supplied}"
        )

    summary = _load_json(directory / "summary.json")
    checkpoint = _load_json(directory / "checkpoint.json")
    if summary.get("format") != DOWN_AGGREGATE_SUMMARY_FORMAT:
        raise SupplementalPostprocessError(
            "down-aggregate summary uses an unsupported format"
        )
    if checkpoint.get("format") != DOWN_AGGREGATE_CHECKPOINT_FORMAT:
        raise SupplementalPostprocessError(
            "down-aggregate checkpoint uses an unsupported format"
        )
    if (
        summary.get("status") != "complete"
        or summary.get("complete") is not True
    ):
        raise SupplementalPostprocessError(
            "down-aggregate evidence is not complete"
        )
    if summary.get("split") != "test":
        raise SupplementalPostprocessError(
            "down-aggregate evidence must be held-out test evidence"
        )
    if summary.get("model_sha256") != context.model_sha256:
        raise SupplementalPostprocessError(
            "down-aggregate model SHA disagrees with the screening run"
        )
    if summary.get("trace_manifest_sha256") != context.trace_sha256:
        raise SupplementalPostprocessError(
            "down-aggregate trace SHA disagrees with the screening run"
        )
    if summary.get("evidence_grade") != context.source_evidence_grade:
        raise SupplementalPostprocessError(
            "down-aggregate evidence grade disagrees with the screening run"
        )
    if summary.get("bound_evaluator") != DOWN_AGGREGATE_BOUND_EVALUATOR:
        raise SupplementalPostprocessError(
            "down-aggregate bound evaluator is not the v1 audited evaluator"
        )
    if (
        summary.get("seal_deficit_diagnostic")
        != "target_cell_endpoint_deficit_loghist_v1"
    ):
        raise SupplementalPostprocessError(
            "down-aggregate seal-deficit diagnostic is unsupported"
        )
    source_run_id = _string(
        summary.get("run_id"), name="down-aggregate summary.run_id"
    )
    completed = _mapping(
        checkpoint.get("completed"),
        name="down-aggregate checkpoint.completed",
    )
    completed_count = _integer(
        summary.get("completed_records"),
        name="down-aggregate summary.completed_records",
        minimum=0,
    )
    eligible_count = _integer(
        summary.get("eligible_records"),
        name="down-aggregate summary.eligible_records",
        minimum=0,
    )
    if completed_count != len(completed) or eligible_count != completed_count:
        raise SupplementalPostprocessError(
            "down-aggregate completed/eligible record counts disagree"
        )
    declared_failures = _integer(
        summary.get("soundness_failures"),
        name="down-aggregate summary.soundness_failures",
        minimum=0,
    )
    if declared_failures:
        raise SupplementalPostprocessError(
            "down-aggregate summary reports soundness failures"
        )

    record_directory = (directory / "checkpoint_records").resolve()
    scientific_hasher = hashlib.sha256()
    scientific_hasher.update(b"{")
    first_scientific_record = True
    reference_hashes: dict[str, str] = {}
    destination: list[dict[str, Any]] | _RowSpool = (
        [] if output is None else output
    )
    output_count = 0
    observed_ranks: set[int] = set()
    calculated_failures = 0
    for checkpoint_key, raw_entry in sorted(completed.items()):
        _guard_working_set("before loading a down-aggregate record")
        entry = _mapping(
            raw_entry,
            name=f"down-aggregate completed[{checkpoint_key!r}]",
        )
        raw_relative = _string(
            entry.get("path"),
            name=f"down-aggregate completed[{checkpoint_key!r}].path",
        )
        relative = Path(raw_relative.replace("\\", "/"))
        if relative.is_absolute() or ".." in relative.parts:
            raise SupplementalPostprocessError(
                "down-aggregate completed result has an unsafe path"
            )
        result_path = (directory / relative).resolve()
        try:
            result_path.relative_to(record_directory)
        except ValueError as exc:
            raise SupplementalPostprocessError(
                "down-aggregate completed result escapes checkpoint_records"
            ) from exc
        if not result_path.is_file():
            raise SupplementalPostprocessError(
                f"down-aggregate result is absent: {result_path}"
            )
        declared_sha = _string(
            entry.get("sha256"),
            name=f"down-aggregate completed[{checkpoint_key!r}].sha256",
        ).lower()
        if _sha256_file(result_path) != declared_sha:
            raise SupplementalPostprocessError(
                f"down-aggregate result SHA-256 mismatch: {result_path}"
            )
        result = _load_json(result_path)
        record = _mapping(
            result.get("record"), name="down-aggregate result.record"
        )
        sequence_id = _string(
            record.get("sequence_id"),
            name="down-aggregate record.sequence_id",
        )
        token_position = _integer(
            record.get("token_position"),
            name="down-aggregate record.token_position",
            minimum=0,
        )
        layer = _integer(
            record.get("layer"),
            name="down-aggregate record.layer",
            minimum=0,
        )
        derived_key = (
            f"{len(sequence_id)}:{sequence_id}:{token_position}:{layer}"
        )
        if str(checkpoint_key) != derived_key:
            raise SupplementalPostprocessError(
                "down-aggregate checkpoint key disagrees with its result"
            )
        entry_record = _mapping(
            entry.get("record"),
            name=f"down-aggregate completed[{checkpoint_key!r}].record",
        )
        if dict(entry_record) != dict(record):
            raise SupplementalPostprocessError(
                "down-aggregate checkpoint record identity disagrees"
            )
        if context.sequence_splits.get(sequence_id) != "test":
            raise SupplementalPostprocessError(
                "down-aggregate result is not a configured test sequence"
            )
        geometry = _mapping(
            context.resolved.get("geometry"), name="resolved_config.geometry"
        )
        if layer >= int(geometry["layers"]):
            raise SupplementalPostprocessError(
                "down-aggregate result layer is outside model geometry"
            )

        if not first_scientific_record:
            scientific_hasher.update(b",")
        first_scientific_record = False
        try:
            scientific_hasher.update(
                json.dumps(
                    derived_key,
                    allow_nan=False,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
            )
            scientific_hasher.update(b":")
            scientific_hasher.update(
                json.dumps(
                    result,
                    allow_nan=False,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                ).encode("utf-8")
            )
        except (TypeError, ValueError) as exc:
            raise SupplementalPostprocessError(
                "down-aggregate scientific payload is not canonical JSON"
            ) from exc
        reference_hashes[derived_key] = _string(
            result.get("authoritative_ordered_sum_sha256"),
            name="down-aggregate authoritative_ordered_sum_sha256",
        )
        raw_configurations = _sequence(
            result.get("configurations"),
            name="down-aggregate result.configurations",
        )
        seen_configurations: set[tuple[object, ...]] = set()
        for raw_configuration in raw_configurations:
            item = _mapping(
                raw_configuration,
                name="down-aggregate configuration",
            )
            for field, expected in (
                ("run_id", source_run_id),
                ("model_sha256", context.model_sha256),
                ("trace_manifest_sha256", context.trace_sha256),
                ("split", "test"),
                ("evidence_grade", context.source_evidence_grade),
                ("target_dtype", context.target_dtype),
            ):
                if item.get(field) != expected:
                    raise SupplementalPostprocessError(
                        "down-aggregate configuration disagrees with "
                        f"authenticated {field}"
                    )
            item_failures = _integer(
                item.get("soundness_failures"),
                name="down-aggregate configuration.soundness_failures",
                minimum=0,
            )
            calculated_failures += item_failures
            if item_failures:
                raise SupplementalPostprocessError(
                    "down-aggregate configuration has soundness failures"
                )
            rank = _integer(
                item.get("rank"),
                name="down-aggregate configuration.rank",
                minimum=0,
            )
            if rank not in SEAL_DEFICIT_RANKS:
                continue
            rows = _integer(
                item.get("rows"),
                name="down-aggregate configuration.rows",
                minimum=0,
            )
            unresolved = _integer(
                item.get("aggregate_unresolved_rows"),
                name=(
                    "down-aggregate configuration."
                    "aggregate_unresolved_rows"
                ),
                minimum=0,
            )
            if unresolved > rows:
                raise SupplementalPostprocessError(
                    "down-aggregate unresolved rows exceed total rows"
                )
            codec = _string(
                item.get("codec"),
                name="down-aggregate configuration.codec",
            )
            basis_method = _string(
                item.get("basis_method"),
                name="down-aggregate configuration.basis_method",
            )
            precision = _integer(
                item.get("coefficient_precision"),
                name=(
                    "down-aggregate configuration."
                    "coefficient_precision"
                ),
                minimum=1,
            )
            identity = (
                derived_key,
                codec,
                basis_method,
                rank,
                precision,
                context.target_dtype,
            )
            if identity in seen_configurations:
                raise SupplementalPostprocessError(
                    "down-aggregate result repeats a configuration"
                )
            seen_configurations.add(identity)
            raw_bound_grade = item.get("bound_grade")
            if (
                raw_bound_grade is not None
                and raw_bound_grade != "mathematical_sound"
            ):
                raise SupplementalPostprocessError(
                    "down-aggregate configuration has a non-sound bound grade"
                )
            raw_metadata_grade = item.get("metadata_grade")
            metadata_grade = (
                (
                    "exact_float64_research_control"
                    if precision == 64
                    else "deployable_metadata"
                )
                if raw_metadata_grade is None
                else _string(
                    raw_metadata_grade,
                    name="down-aggregate configuration.metadata_grade",
                )
            )
            destination.append(
                {
                    "split": "test",
                    "codec": codec,
                    "basis_method": basis_method,
                    "rank": rank,
                    "coefficient_precision": precision,
                    "target_dtype": context.target_dtype,
                    "bound_grade": "mathematical_sound",
                    "metadata_grade": metadata_grade,
                    "layer": layer,
                    "projection": "down_aggregate",
                    "rows": rows,
                    "rows_unresolved": unresolved,
                    "unresolved_row_geometry": item.get(
                        "unresolved_row_geometry"
                    ),
                }
            )
            output_count += 1
            observed_ranks.add(rank)
        del result
        _guard_working_set("after spilling a down-aggregate record")

    if calculated_failures != declared_failures:
        raise SupplementalPostprocessError(
            "down-aggregate calculated soundness failures disagree"
        )
    declared_references = _mapping(
        summary.get("reference_hashes"),
        name="down-aggregate summary.reference_hashes",
    )
    if dict(declared_references) != reference_hashes:
        raise SupplementalPostprocessError(
            "down-aggregate authoritative reference hashes disagree"
        )
    scientific_sha = _string(
        summary.get("scientific_sha256"),
        name="down-aggregate summary.scientific_sha256",
    ).lower()
    scientific_hasher.update(b"}\n")
    if scientific_hasher.hexdigest() != scientific_sha:
        raise SupplementalPostprocessError(
            "down-aggregate scientific SHA-256 mismatch"
        )
    missing_ranks = [
        rank for rank in SEAL_DEFICIT_RANKS if rank not in observed_ranks
    ]
    if isinstance(destination, _RowSpool):
        destination.commit()
    return destination, {
        "provided": True,
        "records": len(completed),
        "payloads": output_count,
        "missing_ranks": missing_ranks,
        "source": str(directory),
        "source_run_id": source_run_id,
    }


def _seal_deficit_candidates(
    observations: Sequence[dict[str, Any]],
    *,
    output: _RowSpool | None = None,
) -> Sequence[dict[str, Any]]:
    destination: list[dict[str, Any]] | _RowSpool = (
        [] if output is None else output
    )
    projected = _project_observations(
        observations,
        (
            *CONFIG_FIELDS,
            "bound_grade",
            "metadata_grade",
            "layer",
            "projection",
            "rows",
            "rows_unresolved",
            "complete_vector_sealed",
            "ideal_geometry",
            "unresolved_row_geometry",
        ),
    )
    for record in projected:
        if int(record["rank"]) not in SEAL_DEFICIT_RANKS:
            continue
        destination.append(record)
        ideal = record["ideal_geometry"]
        if ideal is None:
            continue
        ideal_record = dict(record)
        ideal_record.update(
            {
                "bound_grade": ideal["bound_grade"],
                "rows_unresolved": ideal["rows_unresolved"],
                "complete_vector_sealed": ideal[
                    "complete_vector_sealed"
                ],
                "unresolved_row_geometry": ideal[
                    "unresolved_row_geometry"
                ],
            }
        )
        destination.append(ideal_record)
    if isinstance(destination, _RowSpool):
        destination.commit()
    return destination


def _seal_deficit_rows(
    context: _Context,
    observations: Sequence[dict[str, Any]],
    *,
    extra_candidates: Sequence[dict[str, Any]] = (),
    candidates: Sequence[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    if candidates is None:
        candidate_records: Sequence[dict[str, Any]] = [
            *_seal_deficit_candidates(observations),
            *extra_candidates,
        ]
    else:
        if extra_candidates:
            raise SupplementalPostprocessError(
                "prebuilt deficit candidates must already include extras"
            )
        candidate_records = candidates
    groups = _grouped(
        candidate_records,
        lambda record: (
            *_config_key(record),
            record["bound_grade"],
            record["metadata_grade"],
            record["layer"],
            record["projection"],
        ),
    )
    present_by_split: dict[str, int] = defaultdict(int)
    missing_by_split: dict[str, int] = defaultdict(int)
    ranks_by_split: dict[str, set[int]] = defaultdict(set)

    output: list[dict[str, object]] = []
    omitted_groups = 0
    for key, records in _streaming_sorted_group_items(groups):
        payloads: list[dict[str, object]] = []
        batch: list[dict[str, object]] = []
        missing = 0
        occurrence_count = 0
        for record in records:
            occurrence_count += 1
            raw = record["unresolved_row_geometry"]
            split = str(record["split"])
            if raw is None:
                missing += 1
                missing_by_split[split] += 1
                continue
            batch.append(_validate_deficit_payload(record, raw))
            present_by_split[split] += 1
            ranks_by_split[split].add(int(record["rank"]))
            if len(batch) >= 256:
                payloads.append(_collapse_deficit_payloads(batch))
                batch.clear()
                _guard_working_set(
                    "while merging one seal-deficit operating point"
                )
        if batch:
            payloads.append(_collapse_deficit_payloads(batch))
            batch.clear()
        if missing:
            omitted_groups += 1
            continue
        if not payloads:
            omitted_groups += 1
            continue
        config = key[: len(CONFIG_FIELDS)]
        bound_grade = key[-4]
        metadata_grade = key[-3]
        layer = key[-2]
        projection = key[-1]
        unresolved = sum(
            int(payload["unresolved_rows"]) for payload in payloads
        )
        centre_correct = sum(
            int(payload["centre_correct_cell_count"])
            for payload in payloads
        )
        centre_wrong = sum(
            int(payload["centre_wrong_cell_count"])
            for payload in payloads
        )
        not_rescuable = sum(
            int(
                payload[
                    "not_rescuable_by_same_centre_radius_shrink_count"
                ]
            )
            for payload in payloads
        )
        merged_stats = {
            name: _merge_deficit_stats(
                [payload["stats"][name] for payload in payloads]
            )
            for name in _SEAL_DEFICIT_STAT_NAMES
        }
        histogram = _merge_deficit_histograms(
            [payload["histogram"] for payload in payloads]
        )
        local_stats = merged_stats["endpoint_deficit_local_ulps"]
        quantiles = {
            label: _histogram_quantile_bounds(
                histogram,
                quantile,
                exact_maximum=local_stats["maximum"],
            )
            for label, quantile in (
                ("p50", 0.50),
                ("p90", 0.90),
                ("p95", 0.95),
                ("p99", 0.99),
            )
        }
        threshold_counts = {
            label: sum(
                int(payload["threshold_counts"][label])
                for payload in payloads
            )
            for label in _SEAL_DEFICIT_THRESHOLD_LABELS
        }

        progresses = [payload["progress"] for payload in payloads]
        if all(progress is None for progress in progresses):
            previous_rank: int | str = ""
            comparable = 0
            progress_stats: dict[str, int | float | str] = {
                "mean": "",
                "minimum": "",
                "maximum": "",
            }
            improved = 0
            unchanged = 0
            worsened = 0
            improved_fraction: float | str = ""
            worsened_fraction: float | str = ""
        elif any(progress is None for progress in progresses):
            raise SupplementalPostprocessError(
                "seal-deficit progress is missing for only part of one "
                "operating point"
            )
        else:
            typed_progresses = [
                progress for progress in progresses if progress is not None
            ]
            previous_ranks = {
                int(progress["previous_rank"])
                for progress in typed_progresses
            }
            if len(previous_ranks) != 1:
                raise SupplementalPostprocessError(
                    "seal-deficit previous ranks differ within one operating "
                    "point"
                )
            previous_rank = next(iter(previous_ranks))
            comparable = sum(
                int(progress["comparable_unresolved_rows"])
                for progress in typed_progresses
            )
            progress_stats = _merge_deficit_stats(
                [
                    progress["deficit_reduction_local_ulps"]
                    for progress in typed_progresses
                ]
            )
            improved = sum(
                int(progress["improved_count"])
                for progress in typed_progresses
            )
            unchanged = sum(
                int(progress["unchanged_count"])
                for progress in typed_progresses
            )
            worsened = sum(
                int(progress["worsened_count"])
                for progress in typed_progresses
            )
            if improved + unchanged + worsened != comparable:
                raise SupplementalPostprocessError(
                    "merged seal-deficit progress counts are inconsistent"
                )
            improved_fraction = (
                improved / comparable if comparable else ""
            )
            worsened_fraction = (
                worsened / comparable if comparable else ""
            )

        absolute = merged_stats["endpoint_deficit_absolute"]
        cell_widths = merged_stats["endpoint_deficit_cell_widths"]
        lower = merged_stats["lower_endpoint_overrun_local_ulps"]
        upper = merged_stats["upper_endpoint_overrun_local_ulps"]
        required = merged_stats[
            "same_centre_required_radius_reduction_local_ulps"
        ]
        centre_distance = merged_stats[
            "centre_distance_to_target_cell_local_ulps"
        ]
        reduction_fraction = merged_stats[
            "required_radius_reduction_fraction"
        ]
        row = _common(context, config)
        row.update(
            {
                "bound_grade": bound_grade,
                "metadata_grade": metadata_grade,
                "layer": layer,
                "projection": projection,
                "occurrences": occurrence_count,
                "unresolved_rows": unresolved,
                "rows_unresolved": unresolved,
                "centre_correct_cell_count": centre_correct,
                "centre_wrong_cell_count": centre_wrong,
                "centre_wrong_fraction": (
                    centre_wrong / unresolved if unresolved else ""
                ),
                "not_rescuable_by_same_centre_radius_shrink_count": (
                    not_rescuable
                ),
                "endpoint_deficit_absolute_mean": absolute["mean"],
                "endpoint_deficit_absolute_max": absolute["maximum"],
                "lower_shortfall_ulps_mean": lower["mean"],
                "lower_shortfall_ulps_max": lower["maximum"],
                "upper_overrun_ulps_mean": upper["mean"],
                "upper_overrun_ulps_max": upper["maximum"],
                "endpoint_deficit_local_ulps_mean": local_stats["mean"],
                "endpoint_deficit_local_ulps_p50": quantiles["p50"][1],
                "endpoint_deficit_local_ulps_p50_lower_bound": (
                    quantiles["p50"][0]
                ),
                "endpoint_deficit_local_ulps_p50_upper_bound": (
                    quantiles["p50"][1]
                ),
                "endpoint_deficit_local_ulps_p90": quantiles["p90"][1],
                "endpoint_deficit_local_ulps_p90_lower_bound": (
                    quantiles["p90"][0]
                ),
                "endpoint_deficit_local_ulps_p90_upper_bound": (
                    quantiles["p90"][1]
                ),
                "endpoint_deficit_local_ulps_p95": quantiles["p95"][1],
                "endpoint_deficit_local_ulps_p95_lower_bound": (
                    quantiles["p95"][0]
                ),
                "endpoint_deficit_local_ulps_p95_upper_bound": (
                    quantiles["p95"][1]
                ),
                "endpoint_deficit_local_ulps_p99": quantiles["p99"][1],
                "endpoint_deficit_local_ulps_p99_lower_bound": (
                    quantiles["p99"][0]
                ),
                "endpoint_deficit_local_ulps_p99_upper_bound": (
                    quantiles["p99"][1]
                ),
                "endpoint_deficit_local_ulps_max": local_stats["maximum"],
                "endpoint_deficit_cell_widths_mean": cell_widths["mean"],
                "endpoint_deficit_cell_widths_max": cell_widths["maximum"],
                "same_centre_required_radius_reduction_ulps_mean": (
                    required["mean"]
                ),
                "same_centre_required_radius_reduction_ulps_max": (
                    required["maximum"]
                ),
                "centre_distance_to_target_cell_ulps_mean": (
                    centre_distance["mean"]
                ),
                "centre_distance_to_target_cell_ulps_max": (
                    centre_distance["maximum"]
                ),
                "required_radius_reduction_fraction_mean": (
                    reduction_fraction["mean"]
                ),
                "required_radius_reduction_fraction_max": (
                    reduction_fraction["maximum"]
                ),
                "quantile_kind": (
                    "conservative_fixed_log2_histogram_upper_bound"
                ),
                "quantile_method": "log2_histogram_bin_bounds",
                "histogram_bin_start_log2": histogram["bin_start"],
                "histogram_bin_width_log2": histogram["bin_width"],
                "histogram_bin_count": histogram["bin_count"],
                "histogram_underflow_count": histogram[
                    "underflow_count"
                ],
                "histogram_overflow_count": histogram["overflow_count"],
                "histogram_nonfinite_count": histogram["nonfinite_count"],
                "within_0_25_ulp_count": threshold_counts["0.25"],
                "fraction_within_0_25_ulp": (
                    threshold_counts["0.25"] / unresolved
                    if unresolved
                    else ""
                ),
                "within_0_5_ulp_count": threshold_counts["0.5"],
                "fraction_within_0_5_ulp": (
                    threshold_counts["0.5"] / unresolved
                    if unresolved
                    else ""
                ),
                "within_1_ulp_count": threshold_counts["1"],
                "fraction_within_1_ulp": (
                    threshold_counts["1"] / unresolved
                    if unresolved
                    else ""
                ),
                "within_2_ulp_count": threshold_counts["2"],
                "fraction_within_2_ulp": (
                    threshold_counts["2"] / unresolved
                    if unresolved
                    else ""
                ),
                "within_4_ulp_count": threshold_counts["4"],
                "fraction_within_4_ulp": (
                    threshold_counts["4"] / unresolved
                    if unresolved
                    else ""
                ),
                "within_8_ulp_count": threshold_counts["8"],
                "fraction_within_8_ulp": (
                    threshold_counts["8"] / unresolved
                    if unresolved
                    else ""
                ),
                "previous_rank": previous_rank,
                "comparable_unresolved_rows": comparable,
                "deficit_reduction_from_previous_rank_ulps_mean": (
                    progress_stats["mean"]
                ),
                "deficit_reduction_from_previous_rank_ulps_min": (
                    progress_stats["minimum"]
                ),
                "deficit_reduction_from_previous_rank_ulps_max": (
                    progress_stats["maximum"]
                ),
                "improved_count": improved,
                "unchanged_count": unchanged,
                "worsened_count": worsened,
                "improved_fraction": improved_fraction,
                "worsened_fraction": worsened_fraction,
            }
        )
        output.append(row)

    missing_ranks = {
        split: [
            rank
            for rank in SEAL_DEFICIT_RANKS
            if rank not in ranks_by_split.get(split, set())
        ]
        for split in ("validation", "test")
    }
    return output, {
        "candidate_payloads": len(candidate_records),
        "present_by_split": dict(present_by_split),
        "missing_by_split": dict(missing_by_split),
        "omitted_groups": omitted_groups,
        "missing_ranks": missing_ranks,
    }


def _seal_deficit_overall_rows(
    context: _Context,
    observations: Sequence[dict[str, Any]],
    *,
    extra_candidates: Sequence[dict[str, Any]] = (),
    candidates: Sequence[dict[str, Any]] | None = None,
    pooled_output: _RowSpool | None = None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Pool mergeable diagnostic populations without using layer summaries."""

    if candidates is None:
        candidate_records: Sequence[dict[str, Any]] = [
            *_seal_deficit_candidates(observations),
            *extra_candidates,
        ]
    else:
        if extra_candidates:
            raise SupplementalPostprocessError(
                "prebuilt overall candidates must already include extras"
            )
        candidate_records = candidates
    base_projection_sets: dict[tuple[object, ...], set[str]] = defaultdict(
        set
    )
    for record in candidate_records:
        if int(record["rank"]) not in SEAL_DEFICIT_RANKS:
            continue
        base_key = (
            *_config_key(record),
            record["bound_grade"],
            record["metadata_grade"],
        )
        base_projection_sets[base_key].add(str(record["projection"]))

    pooled_candidates: list[dict[str, Any]] | _RowSpool = (
        [] if pooled_output is None else pooled_output
    )
    layers_by_key: dict[tuple[object, ...], set[int]] = defaultdict(set)
    sources_by_key: dict[tuple[object, ...], set[str]] = defaultdict(set)

    def append_candidate(
        record: Mapping[str, Any],
        *,
        projection: str,
    ) -> None:
        transformed = dict(record)
        source_projection = str(record["projection"])
        source_layer = int(record["layer"])
        transformed["layer"] = -1
        transformed["projection"] = projection
        pooled_candidates.append(transformed)
        key = (
            *_config_key(transformed),
            transformed["bound_grade"],
            transformed["metadata_grade"],
            projection,
        )
        layers_by_key[key].add(source_layer)
        sources_by_key[key].add(source_projection)

    for record in candidate_records:
        if int(record["rank"]) not in SEAL_DEFICIT_RANKS:
            continue
        projection = str(record["projection"])
        append_candidate(record, projection=projection)
        base_key = (
            *_config_key(record),
            record["bound_grade"],
            record["metadata_grade"],
        )
        if (
            projection in {"gate", "up"}
            and {"gate", "up"}.issubset(base_projection_sets[base_key])
        ):
            append_candidate(record, projection="gate_up_pooled_rows")
    if isinstance(pooled_candidates, _RowSpool):
        pooled_candidates.commit()

    pooled_rows, pooled_info = _seal_deficit_rows(
        context,
        (),
        candidates=pooled_candidates,
    )
    metric_columns = SEAL_DEFICIT_AGGREGATE_COLUMNS[
        SEAL_DEFICIT_AGGREGATE_COLUMNS.index("unresolved_rows") :
    ]
    output: list[dict[str, object]] = []
    incomplete_gate_up = 0
    for source_row in pooled_rows:
        key = (
            *(source_row[field] for field in CONFIG_FIELDS),
            source_row["bound_grade"],
            source_row["metadata_grade"],
            source_row["projection"],
        )
        sources = sources_by_key[key]
        projection = str(source_row["projection"])
        if (
            projection == "gate_up_pooled_rows"
            and sources != {"gate", "up"}
        ):
            incomplete_gate_up += 1
            continue
        row = {field: source_row[field] for field in COMMON_KEYS}
        row.update(
            {
                "bound_grade": source_row["bound_grade"],
                "metadata_grade": source_row["metadata_grade"],
                "projection": projection,
                "projection_rollup": (
                    "concatenated_projection_row_populations"
                    if projection == "gate_up_pooled_rows"
                    else "single_projection"
                ),
                "source_projections": (
                    "gate+up"
                    if projection == "gate_up_pooled_rows"
                    else projection
                ),
                "layers": len(layers_by_key[key]),
                "occurrences": source_row["occurrences"],
                **{
                    field: source_row[field]
                    for field in metric_columns
                },
            }
        )
        output.append(row)
    return output, {
        "source_candidates": len(candidate_records),
        "pooled_candidates": len(pooled_candidates),
        "rows": len(output),
        "omitted_groups": int(pooled_info["omitted_groups"]),
        "incomplete_gate_up_groups": incomplete_gate_up,
        "missing_ranks": pooled_info["missing_ranks"],
    }


def _write_custom_rows(
    path: Path,
    rows: Sequence[Mapping[str, object]],
    columns: Sequence[str],
) -> None:
    expected = set(columns)
    for index, row in enumerate(rows):
        if set(row) != expected:
            raise SupplementalPostprocessError(
                f"{path.name} row {index} has wrong columns"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=columns, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _availability_common(context: _Context) -> dict[str, object]:
    return _common(
        context,
        (
            "all",
            "not_applicable",
            "not_applicable",
            -1,
            -1,
            context.target_dtype,
        ),
    )


def _write_availability(
    path: Path, rows: Sequence[Mapping[str, object]]
) -> None:
    expected = set(AVAILABILITY_COLUMNS)
    for index, row in enumerate(rows):
        if set(row) != expected:
            raise SupplementalPostprocessError(
                f"supplemental availability row {index} has wrong columns"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=AVAILABILITY_COLUMNS, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _availability_rows(
    context: _Context,
    table_rows: Mapping[str, Sequence[Mapping[str, object]]],
    custom_rows: Mapping[str, Sequence[Mapping[str, object]]],
    completed_results: Sequence[_Completed],
    *,
    first_seal_gaps: int,
    joint_gaps: Mapping[str, int],
    memory_reason: str,
    missing_grades: int,
    unmatched_ideal: int,
    ideal_controls: int,
    deficit_info: Mapping[str, object],
    overall_deficit_info: Mapping[str, object],
    traffic_info: Mapping[str, int],
    down_aggregate_info: Mapping[str, object],
) -> list[dict[str, object]]:
    manifest_sources = {
        result.manifest_path.relative_to(context.run_dir).as_posix()
        for result in completed_results
    }
    manifest_sources.add("summary.json")
    try:
        trace_source = context.trace_manifest.relative_to(
            context.run_dir
        ).as_posix()
    except ValueError:
        trace_source = str(context.trace_manifest)
    source = ";".join(sorted((*manifest_sources, trace_source)))
    rows: list[dict[str, object]] = []

    reasons: dict[str, tuple[str, str]] = {
        "first_seal_waterfall.csv": (
            "available" if not first_seal_gaps else "partial",
            (
                "exact row identities decoded across the observed rank grid; "
                f"{first_seal_gaps} scopes omitted for incompatible grids"
            ),
        ),
        "gate_up_joint_sealing.csv": (
            (
                "available"
                if all(value == 0 for value in joint_gaps.values())
                else "partial"
            ),
            (
                "exact gate/up unresolved-row unions; "
                f"{joint_gaps['unmatched_occurrences']} unmatched projection "
                f"occurrences, {joint_gaps['missing_stride_pairs']} pairs "
                "without exact joint-byte stride, and "
                f"{joint_gaps['inconsistent_populations']} rank scopes with "
                "inconsistent paired populations"
            ),
        ),
        "down_expert_sealing.csv": (
            "available",
            "per-expert down results with trace-authenticated routing weights",
        ),
        "routing_weight_strata.csv": (
            "available",
            "deterministic equal-frequency deciles of authenticated routing "
            "weights within each operating point and projection",
        ),
        "activation_norm_strata.csv": (
            "available",
            "deterministic equal-frequency deciles of norms recomputed from "
            "authenticated compact-trace activations",
        ),
        "context_strata.csv": (
            "available",
            "fixed context/token buckets from authenticated occurrence "
            "coordinates",
        ),
        "oracle_actions.csv": (
            "available_with_scope_limit",
            "byte oracle compares only eligible stop, exact-row fetch, and "
            "complete-projection fetch actions; unsound configurations are "
            "excluded and unrecorded action timings are blank",
        ),
        "memory_footprint.csv": (
            (
                "unavailable"
                if not table_rows["memory_footprint.csv"]
                else (
                    "partial"
                    if any(
                        row["total_eventual_vram_bytes"] == ""
                        for row in table_rows["memory_footprint.csv"]
                    )
                    else "available_with_external_assumptions"
                )
            ),
            memory_reason,
        ),
    }
    for artifact in OUTPUT_TABLES:
        status, reason = reasons[artifact]
        evidence_rows = table_rows[artifact]
        if not evidence_rows and status.startswith("available"):
            status = "available_zero_events"
        row = _availability_common(context)
        row.update(
            {
                "artifact": artifact,
                "status": status,
                "reason": f"{reason}; rows={len(evidence_rows)}",
                "source": source,
            }
        )
        rows.append(row)

    present_by_split = deficit_info["present_by_split"]
    missing_by_split = deficit_info["missing_by_split"]
    missing_ranks = deficit_info["missing_ranks"]
    test_present = int(present_by_split.get("test", 0))
    test_missing = int(missing_by_split.get("test", 0))
    test_missing_ranks = list(missing_ranks.get("test", []))
    if test_present == 0:
        deficit_status = "unavailable"
    elif (
        test_missing
        or test_missing_ranks
        or (
            bool(down_aggregate_info["provided"])
            and bool(down_aggregate_info["missing_ranks"])
        )
    ):
        deficit_status = "partial"
    else:
        deficit_status = "available_with_scope_limit"
    deficit_reason = (
        "authenticated held-out aggregate geometry merged with exact counts, "
        "weighted means/extrema, and conservative p50/p90/p95/p99 bounds "
        "from the fixed mergeable log2 histogram; validation intentionally "
        "has no geometry; "
        f"test_payloads={test_present}, test_missing={test_missing}, "
        f"test_missing_ranks={test_missing_ranks}, "
        f"validation_missing={int(missing_by_split.get('validation', 0))}; "
        "down_aggregate_provided="
        f"{down_aggregate_info['provided']}, "
        f"down_aggregate_payloads={down_aggregate_info['payloads']}, "
        "down_aggregate_missing_ranks="
        f"{down_aggregate_info['missing_ranks']}"
    )
    traffic_incomplete = sum(
        int(traffic_info[name])
        for name in (
            "incomplete_expert_groups",
            "incomplete_layer_groups",
            "incomplete_token_groups",
        )
    )
    traffic_status = (
        "unavailable"
        if int(traffic_info["projection_rows"]) == 0
        else ("partial" if traffic_incomplete else "available")
    )
    traffic_reason = (
        "exact authenticated held-out grouped byte totals keep fallback-only "
        "and metadata-plus-fallback traffic distinct; summary quantiles are "
        "computed from the emitted grouped rows; "
        f"projection={traffic_info['projection_rows']}, "
        f"selected_expert={traffic_info['expert_rows']}, "
        f"layer={traffic_info['layer_rows']}, "
        f"token={traffic_info['token_rows']}, "
        f"incomplete_groups={traffic_incomplete}"
    )
    overall_omissions = (
        int(overall_deficit_info["omitted_groups"])
        + int(overall_deficit_info["incomplete_gate_up_groups"])
    )
    overall_missing_test_ranks = list(
        overall_deficit_info["missing_ranks"].get("test", [])
    )
    overall_status = (
        "unavailable"
        if int(overall_deficit_info["rows"]) == 0
        else (
            "partial"
            if overall_omissions or overall_missing_test_ranks
            else "available"
        )
    )
    overall_reason = (
        "raw authenticated fixed log2 histograms are summed across layers; "
        "p50/p90/p95/p99 are conservative pooled histogram-bin bounds, never "
        "layer medians; gate_up_pooled_rows concatenates gate and up "
        "projection "
        "row populations and is not a row-identity union; "
        f"rows={overall_deficit_info['rows']}, "
        f"source_candidates={overall_deficit_info['source_candidates']}, "
        f"omitted_groups={overall_omissions}, "
        f"test_missing_ranks={overall_missing_test_ranks}"
    )
    custom_reasons = {
        "configuration_grades.csv": (
            "available" if not missing_grades else "partial",
            "bound_grade and metadata_grade are preserved independently from "
            f"source evidence_grade; {missing_grades} configurations omitted "
            "one or both result-grade labels",
        ),
        "ideal_vs_deployable.csv": (
            (
                "unavailable"
                if ideal_controls == 0
                else ("available" if not unmatched_ideal else "partial")
            ),
            "nested exact-64 ideal_geometry controls are matched only to "
            "completed configurations explicitly labelled "
            f"deployable_metadata; {unmatched_ideal} ideal controls lacked a "
            "matched deployable configuration",
        ),
        "seal_deficit_detail.csv": (
            "unavailable",
            "v1 checkpoints intentionally retain mergeable aggregate "
            "statistics and a fixed histogram, not raw unresolved-row "
            "centres/endpoints; no synthetic detail rows are reconstructed",
        ),
        "seal_deficit_by_rank.csv": (
            deficit_status,
            deficit_reason,
        ),
        "seal_deficit_overall_by_rank.csv": (
            overall_status,
            overall_reason,
        ),
        "traffic_distribution_detail.csv": (
            traffic_status,
            traffic_reason,
        ),
        "traffic_distribution_summary.csv": (
            traffic_status,
            traffic_reason,
        ),
        "fallback_bytes_per_token.csv": (
            (
                "unavailable"
                if int(traffic_info["token_rows"]) == 0
                else ("partial" if traffic_incomplete else "available")
            ),
            traffic_reason,
        ),
        "memory_footprint_evidence.csv": (
            (
                "unavailable"
                if not table_rows["memory_footprint.csv"]
                else (
                    "partial"
                    if any(
                        row["total_eventual_vram_bytes"] == ""
                        for row in table_rows["memory_footprint.csv"]
                    )
                    else "available_with_external_assumptions"
                )
            ),
            memory_reason,
        ),
    }
    for artifact in CUSTOM_OUTPUT_TABLES:
        status, reason = custom_reasons[artifact]
        evidence_rows = custom_rows[artifact]
        if not evidence_rows and status == "available":
            status = "available_zero_events"
        row = _availability_common(context)
        row.update(
            {
                "artifact": artifact,
                "status": status,
                "reason": f"{reason}; rows={len(evidence_rows)}",
                "source": source,
            }
        )
        rows.append(row)

    for artifact, status, reason in (
        (
            "down_aggregate_sealing.csv",
            (
                (
                    "available_external_authenticated"
                    if not down_aggregate_info["missing_ranks"]
                    else "partial_external_authenticated"
                )
                if down_aggregate_info["provided"]
                else "unavailable"
            ),
            (
                "routed down-aggregate seal-deficit payloads are appended to "
                "seal_deficit_by_rank.csv from a complete checkpoint with "
                "authenticated result and scientific SHA-256 values; "
                f"records={down_aggregate_info['records']}, "
                f"payloads={down_aggregate_info['payloads']}, "
                f"missing_ranks={down_aggregate_info['missing_ranks']}, "
                f"source={down_aggregate_info['source']}"
                if down_aggregate_info["provided"]
                else (
                    "completed group checkpoints contain per-expert down "
                    "projections; pass --down-aggregate-dir to authenticate "
                    "and append a separate routed aggregate screen"
                )
            ),
        ),
        (
            "oracle_action_timings",
            "unavailable",
            "group-level elapsed time cannot be attributed to individual "
            "repair actions",
        ),
        (
            "compact_trace_authentication",
            "available",
            "manifest provenance SHA, model SHA, geometry, callback contract, "
            "shard declarations, and shard SHA-256 values were validated",
        ),
    ):
        row = _availability_common(context)
        row.update(
            {
                "artifact": artifact,
                "status": status,
                "reason": reason,
                "source": source,
            }
        )
        rows.append(row)
    if context.diagnostic_partial:
        for row in rows:
            underlying_status = row["status"]
            row["status"] = "diagnostic_partial_non_efficacy"
            row["reason"] = (
                "explicit allow_partial diagnostic override; "
                f"underlying_status={underlying_status}; {row['reason']}"
            )
    return rows


def postprocess_supplemental(
    run_dir: str | Path,
    *,
    allow_partial: bool = False,
    memory_assumptions: str | Path | None = None,
    down_aggregate_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Write supplemental evidence tables without modifying source evidence.

    By default a finalized validation-selected test run is mandatory.
    ``allow_partial`` is an explicit diagnostic escape hatch: it changes every
    emitted row's evidence grade and all availability statuses to
    ``diagnostic_partial_non_efficacy``.  ``memory_assumptions`` may name a
    versioned external assumptions file; when omitted, the project-local
    ``config/memory_residency_assumptions.json`` is auto-detected.  A complete
    ``down_aggregate_dir`` may be supplied to append its authenticated
    ``projection=down_aggregate`` deficit rows.
    """

    context = _context(run_dir, allow_partial=allow_partial)
    completed_results = _completed_results(context)
    resources = _ScratchResources()
    try:
        return _postprocess_supplemental_with_resources(
            context,
            completed_results,
            resources,
            memory_assumptions=memory_assumptions,
            down_aggregate_dir=down_aggregate_dir,
        )
    finally:
        resources.close()


def _postprocess_supplemental_with_resources(
    context: _Context,
    completed_results: Sequence[_Completed],
    resources: _ScratchResources,
    *,
    memory_assumptions: str | Path | None,
    down_aggregate_dir: str | Path | None,
) -> dict[str, Path]:
    scratch = resources.path

    observations = resources.add(
        _ObservationStore(scratch / "observations.sqlite3")
    )
    trace_occurrences = _load_trace_occurrences(context)
    observations = _normalise_observations(
        context,
        completed_results,
        store=observations,
        trace_occurrences=trace_occurrences,
    )
    del trace_occurrences
    _validate_grade_consistency(observations)

    first_rows, first_gaps = _first_seal_rows(context, observations)
    joint_rows, joint_gaps = _joint_rows(context, observations)
    memory_rows, memory_evidence_rows, memory_reason = _memory_rows(
        context,
        observations,
        memory_assumptions=memory_assumptions,
    )
    grade_spool = resources.add(
        _RowSpool(scratch / "configuration_grades.sqlite3")
    )
    grade_rows, missing_grades = _configuration_grade_rows(
        context,
        observations,
        output=grade_spool,
    )
    ideal_spool = resources.add(
        _RowSpool(scratch / "ideal_comparison.sqlite3")
    )
    ideal_rows, unmatched_ideal, ideal_controls = _ideal_comparison_rows(
        context,
        observations,
        output=ideal_spool,
    )
    deficit_candidates = resources.add(
        _RowSpool(scratch / "deficit_candidates.sqlite3")
    )
    _seal_deficit_candidates(
        observations,
        output=deficit_candidates,
    )
    _, down_aggregate_info = _down_aggregate_candidates(
        context,
        down_aggregate_dir,
        output=deficit_candidates,
    )
    deficit_rows, deficit_info = _seal_deficit_rows(
        context,
        (),
        candidates=deficit_candidates,
    )
    overall_candidate_spool = resources.add(
        _RowSpool(scratch / "overall_deficit_candidates.sqlite3")
    )
    overall_deficit_rows, overall_deficit_info = (
        _seal_deficit_overall_rows(
            context,
            (),
            candidates=deficit_candidates,
            pooled_output=overall_candidate_spool,
        )
    )
    traffic_detail_spool = resources.add(
        _RowSpool(scratch / "traffic_detail.sqlite3")
    )
    traffic_token_spool = resources.add(
        _RowSpool(scratch / "traffic_token.sqlite3")
    )
    (
        traffic_detail,
        traffic_summary,
        fallback_per_token,
        traffic_info,
    ) = _traffic_distribution_rows(
        context,
        observations,
        detail_output=traffic_detail_spool,
        token_output=traffic_token_spool,
    )
    oracle_spool = resources.add(
        _RowSpool(scratch / "oracle_rows.sqlite3")
    )
    table_rows: dict[str, Sequence[dict[str, object]]] = {
        "first_seal_waterfall.csv": first_rows,
        "gate_up_joint_sealing.csv": joint_rows,
        "down_expert_sealing.csv": _down_rows(context, observations),
        "routing_weight_strata.csv": _strata_rows(
            context,
            observations,
            value_field="routing_weight",
            output_field="routing_weight_decile",
        ),
        "activation_norm_strata.csv": _strata_rows(
            context,
            observations,
            value_field="activation_norm",
            output_field="activation_norm_decile",
        ),
        "context_strata.csv": _context_rows(context, observations),
        "oracle_actions.csv": _oracle_rows(
            context,
            observations,
            output=oracle_spool,
        ),
        "memory_footprint.csv": memory_rows,
    }
    custom_rows: dict[str, Sequence[dict[str, object]]] = {
        "configuration_grades.csv": grade_rows,
        "ideal_vs_deployable.csv": ideal_rows,
        "seal_deficit_detail.csv": [],
        "seal_deficit_by_rank.csv": deficit_rows,
        "seal_deficit_overall_by_rank.csv": overall_deficit_rows,
        "traffic_distribution_detail.csv": traffic_detail,
        "traffic_distribution_summary.csv": traffic_summary,
        "fallback_bytes_per_token.csv": fallback_per_token,
        "memory_footprint_evidence.csv": memory_evidence_rows,
    }

    tables_dir = context.run_dir / "tables"
    emitted: dict[str, Path] = {}
    for filename in OUTPUT_TABLES:
        path = tables_dir / filename
        write_study_rows(path, table_rows[filename])
        emitted[filename] = path.resolve()
    for filename, columns in (
        ("configuration_grades.csv", CONFIGURATION_GRADE_COLUMNS),
        ("ideal_vs_deployable.csv", IDEAL_COMPARISON_COLUMNS),
        ("seal_deficit_detail.csv", SEAL_DEFICIT_DETAIL_COLUMNS),
        ("seal_deficit_by_rank.csv", SEAL_DEFICIT_AGGREGATE_COLUMNS),
        (
            "seal_deficit_overall_by_rank.csv",
            SEAL_DEFICIT_OVERALL_COLUMNS,
        ),
        ("traffic_distribution_detail.csv", TRAFFIC_DETAIL_COLUMNS),
        ("traffic_distribution_summary.csv", TRAFFIC_SUMMARY_COLUMNS),
        ("fallback_bytes_per_token.csv", FALLBACK_PER_TOKEN_COLUMNS),
        ("memory_footprint_evidence.csv", MEMORY_EVIDENCE_COLUMNS),
    ):
        path = tables_dir / filename
        _write_custom_rows(path, custom_rows[filename], columns)
        emitted[filename] = path.resolve()

    availability = _availability_rows(
        context,
        table_rows,
        custom_rows,
        completed_results,
        first_seal_gaps=first_gaps,
        joint_gaps=joint_gaps,
        memory_reason=memory_reason,
        missing_grades=missing_grades,
        unmatched_ideal=unmatched_ideal,
        ideal_controls=ideal_controls,
        deficit_info=deficit_info,
        overall_deficit_info=overall_deficit_info,
        traffic_info=traffic_info,
        down_aggregate_info=down_aggregate_info,
    )
    availability_path = tables_dir / "evidence_availability_supplemental.csv"
    _write_availability(availability_path, availability)
    emitted[availability_path.name] = availability_path.resolve()
    return emitted


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Derive lossless supplemental tables from completed authenticated "
            "NVMe screening checkpoints and compact traces."
        )
    )
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help=(
            "diagnostic only: permit an incomplete/missing summary and mark "
            "all outputs partial non-efficacy"
        ),
    )
    parser.add_argument(
        "--memory-assumptions",
        type=Path,
        help=(
            "versioned external RAM/VRAM residency assumptions JSON; defaults "
            "to config/memory_residency_assumptions.json when auto-detected"
        ),
    )
    parser.add_argument(
        "--down-aggregate-dir",
        type=Path,
        help=(
            "complete routed-down aggregate output directory; authenticate "
            "checkpoint.json/results and append deficit rows"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    emitted = postprocess_supplemental(
        arguments.run_dir,
        allow_partial=arguments.allow_partial,
        memory_assumptions=arguments.memory_assumptions,
        down_aggregate_dir=arguments.down_aggregate_dir,
    )
    for name, path in sorted(emitted.items()):
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = (
    "AVAILABILITY_COLUMNS",
    "CONFIGURATION_GRADE_COLUMNS",
    "CUSTOM_OUTPUT_TABLES",
    "DOWN_AGGREGATE_CHECKPOINT_FORMAT",
    "DOWN_AGGREGATE_SUMMARY_FORMAT",
    "IDEAL_COMPARISON_COLUMNS",
    "MEMORY_ASSUMPTIONS_SCHEMA",
    "MEMORY_COMPONENT_FIELDS",
    "MEMORY_EVIDENCE_COLUMNS",
    "MEMORY_SCENARIO_IDS",
    "OUTPUT_TABLES",
    "SEAL_DEFICIT_OVERALL_COLUMNS",
    "SupplementalPostprocessError",
    "postprocess_supplemental",
)
