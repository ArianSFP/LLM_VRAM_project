"""Survivor-only signed direct-D refinement for the complete final MoE.

The coarse B5 scan encloses gate, up, SwiGLU and down uncertainty for every
vocabulary row.  This module refines only its surviving competitors.  A
direct-D coefficient interval is always contracted with the *SwiGLU input
interval* that produced the B5 enclosure; an exact captured down input is not
an accepted API input.

The database helpers deliberately persist the complete survivor identity and
the outward coefficient endpoints.  Quantized D4/D6 centres are useful signed
information, but soundness lives in the stored lower/upper endpoints and in
their intersection with the complete-vocabulary coarse interval.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    from .swiglu_bounds import (
        Interval,
        interval_add,
        interval_intersection,
        interval_mul,
        interval_scale,
        interval_sum,
    )
except ImportError:  # Unique file-spec execution used by the genuine runner.
    from swiglu_bounds import (
        Interval,
        interval_add,
        interval_intersection,
        interval_mul,
        interval_scale,
        interval_sum,
    )


V = 248_320
W = 512
PAGE = 4096
STAGES = ("D4", "D6", "DEXACT")
FULL_FINAL_MOE_SIX_BIT_BYTES = 18_874_560
FULL_FINAL_MOE_Q8_BYTES = 26_738_688
DEFAULT_MAX_SURVIVORS = 2_048
ENDPOINT_ARRAYS_PER_STAGE = 2
ENDPOINT_SCALAR_BYTES = np.dtype("<f8").itemsize


class SurvivorDirectDError(RuntimeError):
    """A survivor identity, interval, or economic invariant failed."""


@dataclass(frozen=True)
class DerivedActivationInterval:
    """Bind an activation interval to the gate/up-derived deployment path.

    Python types cannot prove the real-world provenance of numeric arrays.  The
    explicit record nevertheless prevents the runner-facing refinement API
    from accidentally accepting a captured point ``x`` or a bare
    :class:`Interval`.  Its checksum also binds the exact interval endpoints
    and their runtime token/method identity into every stage record.
    """

    interval: Interval
    sequence: str
    token_position: int
    slot: int
    nonlinear_method: str
    source: str
    record_checksum: str

    def __post_init__(self) -> None:
        if self.interval.lower.shape != (W,):
            raise SurvivorDirectDError("derived activation interval width differs")
        if self.source != "gate_up_derived_swiglu_interval":
            raise SurvivorDirectDError("derived activation source differs")
        if not self.sequence or self.slot not in range(8):
            raise SurvivorDirectDError("derived activation identity differs")
        expected = _canonical_sha(
            {
                "schema": "rankbounds-derived-swiglu-activation-v1",
                "sequence": self.sequence,
                "token_position": int(self.token_position),
                "slot": int(self.slot),
                "nonlinear_method": self.nonlinear_method,
                "source": self.source,
                "lower_sha256": _array_sha(self.interval.lower),
                "upper_sha256": _array_sha(self.interval.upper),
            }
        )
        if self.record_checksum != expected:
            raise SurvivorDirectDError("derived activation checksum differs")


def bind_derived_activation_interval(
    interval: Interval,
    *,
    sequence: str,
    token_position: int,
    slot: int,
    nonlinear_method: str,
) -> DerivedActivationInterval:
    """Create the only activation record accepted by ``execute_refinement``."""

    if not isinstance(interval, Interval):
        raise TypeError("a derived SwiGLU Interval is required")
    source = "gate_up_derived_swiglu_interval"
    checksum = _canonical_sha(
        {
            "schema": "rankbounds-derived-swiglu-activation-v1",
            "sequence": str(sequence),
            "token_position": int(token_position),
            "slot": int(slot),
            "nonlinear_method": str(nonlinear_method),
            "source": source,
            "lower_sha256": _array_sha(interval.lower),
            "upper_sha256": _array_sha(interval.upper),
        }
    )
    return DerivedActivationInterval(
        interval=interval,
        sequence=str(sequence),
        token_position=int(token_position),
        slot=int(slot),
        nonlinear_method=str(nonlinear_method),
        source=source,
        record_checksum=checksum,
    )


def _sha_bytes(value: bytes | bytearray | memoryview) -> str:
    return hashlib.sha256(value).hexdigest()


def _array_sha(value: object) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    return _sha_bytes(memoryview(array).cast("B"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("ascii")
    ).hexdigest()


def _write_json(path: Path, value: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    os.replace(temporary, path)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalized_survivor_ids(
    survivor_ids: object, *, candidate: int, vocabulary_rows: int = V
) -> np.ndarray:
    ids = np.asarray(survivor_ids, dtype=np.int64)
    if ids.ndim != 1:
        raise ValueError("survivor IDs must be one-dimensional")
    if ids.size and (
        np.any(ids[:-1] >= ids[1:])
        or np.any(ids < 0)
        or np.any(ids >= int(vocabulary_rows))
        or np.any(ids == int(candidate))
    ):
        raise SurvivorDirectDError(
            "survivor IDs must be sorted, unique, in range, and exclude candidate"
        )
    result = np.ascontiguousarray(ids.astype("<i4", copy=False))
    result.flags.writeable = False
    return result


def persist_survivor_set(
    directory: Path,
    *,
    sequence: str,
    token_position: int,
    candidate: int,
    survivor_ids: object,
    complete_scan_checksum: str,
    method: str,
    margin_mode: str,
    source_commit: str,
    model_sha: str,
    trace_sha: str,
) -> dict[str, Any]:
    """Persist the selected full-vocabulary survivor proposal and bind it."""

    ids = normalized_survivor_ids(survivor_ids, candidate=candidate)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    stem = f"{sequence}_position_{int(token_position):02d}_candidate_{int(candidate):06d}"
    payload_path = root / f"{stem}.survivors.i32"
    manifest_path = root / f"{stem}.manifest.json"
    temporary = payload_path.with_suffix(payload_path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(memoryview(ids).cast("B"))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, payload_path)
    payload_sha = sha256_file(payload_path)
    manifest = {
        "schema": "rankbounds-final-moe-selected-survivors-v1",
        "source_commit": source_commit,
        "model_sha": model_sha,
        "trace_sha": trace_sha,
        "sequence": sequence,
        "token_position": int(token_position),
        "candidate": int(candidate),
        "nonlinear_method": method,
        "margin_bound_mode": margin_mode,
        "complete_vocabulary_status": "complete_0_through_248319_exactly_once",
        "complete_scan_checksum": str(complete_scan_checksum),
        "survivor_count": int(ids.size),
        "survivor_ids_sha256": _array_sha(ids),
        "payload_sha256": payload_sha,
        "payload_bytes": int(payload_path.stat().st_size),
        "payload_file": payload_path.name,
        "candidate_excluded_after_tie_semantics": True,
        "strict_positive_clearance": True,
        "test_opened": False,
    }
    manifest["record_checksum"] = _canonical_sha(manifest)
    manifest_sha = _write_json(manifest_path, manifest)
    return {
        **manifest,
        "manifest_file": manifest_path.name,
        "manifest_sha256": manifest_sha,
    }


def authenticate_survivor_set(directory: Path, manifest_name: str) -> tuple[np.ndarray, dict[str, Any]]:
    root = Path(directory)
    manifest_path = root / manifest_name
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "rankbounds-final-moe-selected-survivors-v1":
        raise SurvivorDirectDError("selected-survivor manifest schema differs")
    record_checksum = manifest.pop("record_checksum", None)
    if record_checksum != _canonical_sha(manifest):
        raise SurvivorDirectDError("selected-survivor record checksum differs")
    manifest["record_checksum"] = record_checksum
    payload = root / str(manifest["payload_file"])
    if sha256_file(payload) != manifest["payload_sha256"]:
        raise SurvivorDirectDError("selected-survivor payload checksum differs")
    ids = np.fromfile(payload, dtype="<i4").astype(np.int64)
    normalized = normalized_survivor_ids(ids, candidate=int(manifest["candidate"]))
    if int(normalized.size) != int(manifest["survivor_count"]):
        raise SurvivorDirectDError("selected-survivor count differs")
    if _array_sha(normalized) != manifest["survivor_ids_sha256"]:
        raise SurvivorDirectDError("selected-survivor identity digest differs")
    return normalized, manifest


@dataclass(frozen=True)
class RefinementPolicy:
    """Predeclared, target-independent survivor traffic stop policy."""

    max_survivors: int = DEFAULT_MAX_SURVIVORS
    page_budget_bytes: int = FULL_FINAL_MOE_SIX_BIT_BYTES
    comparison_q8_bytes: int = FULL_FINAL_MOE_Q8_BYTES
    route_records: int = 8
    width: int = W

    def __post_init__(self) -> None:
        if min(
            self.max_survivors,
            self.page_budget_bytes,
            self.comparison_q8_bytes,
            self.route_records,
            self.width,
        ) <= 0:
            raise ValueError("refinement policy values must be positive")


def stage_payload_per_route(stage: str, width: int = W) -> int:
    if stage not in STAGES:
        raise ValueError(f"unknown direct-D stage: {stage}")
    # The implemented authenticated database stores and the evaluator consumes
    # independent binary64 lower and upper endpoint arrays at every stage.
    # Do not charge an unimplemented bit-packed D4/D6 representation.
    return int(width) * ENDPOINT_ARRAYS_PER_STAGE * ENDPOINT_SCALAR_BYTES


def stage_pages_per_route(stage: str, width: int = W) -> int:
    """Conservative pages touched by the two separately stored endpoint rows."""

    if stage not in STAGES:
        raise ValueError(f"unknown direct-D stage: {stage}")
    per_endpoint = int(width) * ENDPOINT_SCALAR_BYTES
    # Each endpoint row can begin at an arbitrary offset inside its NPZ member.
    # A page-sized 4,096-byte row can therefore touch two pages.  Charging the
    # two endpoints separately is conservative for the actual persisted layout.
    return ENDPOINT_ARRAYS_PER_STAGE * (math.ceil(per_endpoint / PAGE) + 1)


def projected_stage_cost(
    survivors: int, stage: str, policy: RefinementPolicy = RefinementPolicy()
) -> dict[str, int]:
    count = int(survivors)
    if count < 0:
        raise ValueError("survivor count cannot be negative")
    per_route = stage_payload_per_route(stage, policy.width)
    logical = count * policy.route_records * per_route
    # The authenticated database is expert-specific.  Charge one independently
    # addressed page for every expert/stage row rather than assuming a route
    # bundle that was not built.
    pages = count * policy.route_records * stage_pages_per_route(stage, policy.width)
    return {
        "survivors": count,
        "logical_bytes": logical,
        "pages_4k": pages,
        "page_bytes": pages * PAGE,
        "macs": count * policy.route_records * policy.width,
    }


def initial_refinement_decision(
    survivors: int, policy: RefinementPolicy = RefinementPolicy()
) -> dict[str, Any]:
    """Decide whether D4 may execute without observing any future outcome."""

    count = int(survivors)
    d4 = projected_stage_cost(count, "D4", policy)
    reasons: list[str] = []
    if count > policy.max_survivors:
        reasons.append("survivor_count_exceeds_predeclared_limit")
    if d4["page_bytes"] > policy.page_budget_bytes:
        reasons.append("projected_D4_page_traffic_exceeds_complete_final_MoE_six_bit")
    if d4["page_bytes"] > policy.comparison_q8_bytes:
        reasons.append("projected_D4_page_traffic_exceeds_complete_final_MoE_Q8")
    return {
        "status": "EXECUTE" if not reasons else "NOT_EXECUTED_PROJECTED",
        "execute": not reasons,
        "reasons": reasons,
        "survivors": count,
        "D4_projection": d4,
        "policy": {
            "max_survivors": policy.max_survivors,
            "page_budget_bytes": policy.page_budget_bytes,
            "comparison_q8_bytes": policy.comparison_q8_bytes,
            "page_layout": "expert_specific_random_stage_records",
        },
    }


def select_runtime_b5_scenario(
    scenario_list: Sequence[tuple[int, str, str, str]],
    survivor_counts: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Select a B5 method/margin mode using survivor geometry only.

    Candidate correctness and target logits are intentionally absent.  This
    function is called before the post-decision evidence boundary opens.
    """

    options: list[dict[str, Any]] = []
    methods = sorted({method for _, scope, method, _ in scenario_list if scope == "B5"})
    for method in methods:
        columns = np.asarray(
            [
                column
                for column, (_token, scope, observed_method, _grade) in enumerate(scenario_list)
                if scope == "B5" and observed_method == method
            ],
            dtype=np.int64,
        )
        if columns.size == 0:
            continue
        for mode, all_counts in survivor_counts.items():
            counts = np.asarray(all_counts, dtype=np.int64)[columns]
            options.append(
                {
                    "nonlinear_method": method,
                    "margin_bound_mode": mode,
                    "scenario_columns": columns.tolist(),
                    "coarse_certificates": int(np.count_nonzero(counts == 0)),
                    "survivor_p50": float(np.quantile(counts, 0.50)),
                    "survivor_p95": float(np.quantile(counts, 0.95)),
                    "survivor_max": int(np.max(counts, initial=0)),
                    "survivor_sum": int(np.sum(counts, dtype=np.int64)),
                }
            )
    if not options:
        raise SurvivorDirectDError("runtime B5 selection has no scenarios")
    selected = min(
        options,
        key=lambda row: (
            -int(row["coarse_certificates"]),
            float(row["survivor_p50"]),
            float(row["survivor_p95"]),
            int(row["survivor_max"]),
            int(row["survivor_sum"]),
            str(row["nonlinear_method"]),
            str(row["margin_bound_mode"]),
        ),
    )
    return {**selected, "selection_inputs": "runtime_survivor_counts_only", "options": options}


def coefficient_activation_dot(
    coefficient_lower: object,
    coefficient_upper: object,
    activation: Interval,
) -> Interval:
    """Outward batch dot of interval coefficients with interval activations."""

    lower = np.asarray(coefficient_lower, dtype=np.float64)
    upper = np.asarray(coefficient_upper, dtype=np.float64)
    if lower.shape != upper.shape or lower.ndim not in {1, 2}:
        raise ValueError("coefficient interval geometry differs")
    if lower.shape[-1] != activation.lower.size or activation.lower.ndim != 1:
        raise ValueError("coefficient/activation widths differ")
    if np.any(lower > upper):
        raise SurvivorDirectDError("coefficient interval has negative width")
    activation_rows = Interval(
        np.broadcast_to(activation.lower, lower.shape),
        np.broadcast_to(activation.upper, upper.shape),
    )
    products = interval_mul(Interval(lower, upper), activation_rows)
    return interval_sum(products, axis=-1)


@dataclass(frozen=True)
class RouteStageDatabase:
    expert: int
    slot: int
    survivor_ids: np.ndarray
    stage_lower: Mapping[str, np.ndarray]
    stage_upper: Mapping[str, np.ndarray]
    incremental_payload_bytes: Mapping[str, int]
    record_checksum: str
    source_tensor_sha256: str

    def __post_init__(self) -> None:
        ids = np.asarray(self.survivor_ids, dtype=np.int64)
        if ids.ndim != 1 or (ids.size and np.any(ids[:-1] >= ids[1:])):
            raise SurvivorDirectDError("route database survivor IDs differ")
        for stage in STAGES:
            lower = np.asarray(self.stage_lower[stage], dtype=np.float64)
            upper = np.asarray(self.stage_upper[stage], dtype=np.float64)
            if lower.shape != (ids.size, W) or upper.shape != lower.shape:
                raise SurvivorDirectDError("route stage geometry differs")
            if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
                raise SurvivorDirectDError("route stage interval is nonfinite")
            if np.any(lower > upper):
                raise SurvivorDirectDError("route stage interval has negative width")
            if int(self.incremental_payload_bytes[stage]) != stage_payload_per_route(stage):
                raise SurvivorDirectDError("route stage payload contract differs")
        for parent, child in zip(STAGES, STAGES[1:]):
            if (
                np.any(np.asarray(self.stage_lower[child]) < np.asarray(self.stage_lower[parent]))
                or np.any(np.asarray(self.stage_upper[child]) > np.asarray(self.stage_upper[parent]))
            ):
                raise SurvivorDirectDError("later route stage widened")


def build_route_stage_database(
    *,
    survivor_ids: object,
    pair_center: object,
    pair_radius: object,
    candidate: int,
    expert: int,
    slot: int,
    source_tensor_sha256: str,
    pair_record_checksum: str,
    progressive_module: Any,
) -> RouteStageDatabase:
    """Construct nested D4/D6/DEXACT endpoints for survivor rows only."""

    ids = normalized_survivor_ids(survivor_ids, candidate=candidate)
    center = np.asarray(pair_center, dtype=np.float64)
    radius = np.asarray(pair_radius, dtype=np.float64)
    if center.shape != (ids.size, W) or radius.shape != center.shape or np.any(radius < 0.0):
        raise ValueError("candidate-major pair interval geometry differs")
    exact_lower = np.nextafter(center - radius, -np.inf)
    exact_upper = np.nextafter(center + radius, np.inf)
    lowers = {stage: np.empty_like(center) for stage in STAGES}
    uppers = {stage: np.empty_like(center) for stage in STAGES}
    payloads: dict[str, int] = {}
    for row, competitor in enumerate(ids):
        progressive = progressive_module.build_nested_direct_d_row(
            exact_lower[row],
            exact_upper[row],
            deployment_inputs={
                "candidate": int(candidate),
                "competitor": int(competitor),
                "expert": int(expert),
            },
        )
        for stage in progressive.stages:
            lowers[stage.name][row] = stage.lower
            uppers[stage.name][row] = stage.upper
            implemented_payload = stage_payload_per_route(stage.name)
            previous = payloads.setdefault(stage.name, implemented_payload)
            if previous != implemented_payload:
                raise SurvivorDirectDError("progressive payload differs across rows")
    checksum = _canonical_sha(
        {
            "candidate": int(candidate),
            "expert": int(expert),
            "slot": int(slot),
            "survivor_ids_sha256": _array_sha(ids),
            "pair_record_checksum": str(pair_record_checksum),
            "source_tensor_sha256": str(source_tensor_sha256),
            "stage_lower_sha256": {stage: _array_sha(lowers[stage]) for stage in STAGES},
            "stage_upper_sha256": {stage: _array_sha(uppers[stage]) for stage in STAGES},
        }
    )
    return RouteStageDatabase(
        expert=int(expert),
        slot=int(slot),
        survivor_ids=ids,
        stage_lower=lowers,
        stage_upper=uppers,
        incremental_payload_bytes=payloads,
        record_checksum=checksum,
        source_tensor_sha256=str(source_tensor_sha256),
    )


def persist_route_stage_database(
    directory: Path,
    database: RouteStageDatabase,
    *,
    sequence: str,
    token_position: int,
    candidate: int,
    model_sha: str,
    trace_sha: str,
    folded_g_sha: str,
) -> dict[str, Any]:
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    stem = (
        f"{sequence}_position_{int(token_position):02d}_candidate_{int(candidate):06d}_"
        f"slot_{database.slot:02d}_expert_{database.expert:03d}"
    )
    payload = root / f"{stem}.npz"
    temporary = root / f"{stem}.tmp.npz"
    arrays: dict[str, np.ndarray] = {"survivor_ids": np.asarray(database.survivor_ids, dtype="<i4")}
    for stage in STAGES:
        arrays[f"{stage}_lower"] = np.asarray(database.stage_lower[stage], dtype="<f8")
        arrays[f"{stage}_upper"] = np.asarray(database.stage_upper[stage], dtype="<f8")
    np.savez(temporary, **arrays)
    os.replace(temporary, payload)
    manifest = {
        "schema": "rankbounds-final-moe-survivor-direct-D-route-v1",
        "sequence": sequence,
        "token_position": int(token_position),
        "candidate": int(candidate),
        "slot": database.slot,
        "expert": database.expert,
        "model_sha": model_sha,
        "trace_sha": trace_sha,
        "folded_g_sha": folded_g_sha,
        "source_tensor_sha256": database.source_tensor_sha256,
        "survivor_ids_sha256": _array_sha(database.survivor_ids),
        "survivor_count": int(database.survivor_ids.size),
        "progressive_record_checksum": database.record_checksum,
        "incremental_payload_bytes": dict(database.incremental_payload_bytes),
        "payload_file": payload.name,
        "payload_sha256": sha256_file(payload),
        "payload_bytes": int(payload.stat().st_size),
        "array_sha256": {name: _array_sha(value) for name, value in arrays.items()},
        "test_opened": False,
    }
    manifest["record_checksum"] = _canonical_sha(manifest)
    manifest_path = root / f"{stem}.manifest.json"
    manifest_sha = _write_json(manifest_path, manifest)
    return {**manifest, "manifest_file": manifest_path.name, "manifest_sha256": manifest_sha}


def load_route_stage_database(
    directory: Path,
    manifest_name: str,
    *,
    expected_candidate: int,
    expected_expert: int,
    expected_slot: int,
    expected_survivor_ids: object,
    expected_model_sha: str,
    expected_trace_sha: str,
    expected_folded_g_sha: str,
    expected_source_tensor_sha256: str,
) -> tuple[RouteStageDatabase, dict[str, Any]]:
    """Authenticate and reopen a WORK_DIR-local survivor route database."""

    root = Path(directory)
    manifest_path = root / manifest_name
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "rankbounds-final-moe-survivor-direct-D-route-v1":
        raise SurvivorDirectDError("direct-D route manifest schema differs")
    checksum = manifest.pop("record_checksum", None)
    if checksum != _canonical_sha(manifest):
        raise SurvivorDirectDError("direct-D route manifest checksum differs")
    manifest["record_checksum"] = checksum
    expected = {
        "candidate": int(expected_candidate),
        "expert": int(expected_expert),
        "slot": int(expected_slot),
        "model_sha": str(expected_model_sha),
        "trace_sha": str(expected_trace_sha),
        "folded_g_sha": str(expected_folded_g_sha),
        "source_tensor_sha256": str(expected_source_tensor_sha256),
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise SurvivorDirectDError("direct-D route manifest identity differs")
    payload = root / str(manifest["payload_file"])
    if sha256_file(payload) != manifest["payload_sha256"]:
        raise SurvivorDirectDError("direct-D route payload checksum differs")
    with np.load(payload, allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]) for name in archive.files}
    if set(arrays) != {
        "survivor_ids",
        *(f"{stage}_{endpoint}" for stage in STAGES for endpoint in ("lower", "upper")),
    }:
        raise SurvivorDirectDError("direct-D route payload arrays differ")
    declared_hashes = manifest.get("array_sha256")
    if not isinstance(declared_hashes, Mapping) or any(
        declared_hashes.get(name) != _array_sha(value) for name, value in arrays.items()
    ):
        raise SurvivorDirectDError("direct-D route array checksum differs")
    ids = np.asarray(arrays["survivor_ids"], dtype=np.int64)
    expected_ids = np.asarray(expected_survivor_ids, dtype=np.int64)
    if not np.array_equal(ids, expected_ids):
        raise SurvivorDirectDError("direct-D route survivor IDs differ")
    lower = {stage: np.asarray(arrays[f"{stage}_lower"], dtype=np.float64) for stage in STAGES}
    upper = {stage: np.asarray(arrays[f"{stage}_upper"], dtype=np.float64) for stage in STAGES}
    database = RouteStageDatabase(
        expert=int(manifest["expert"]),
        slot=int(manifest["slot"]),
        survivor_ids=ids,
        stage_lower=lower,
        stage_upper=upper,
        incremental_payload_bytes={
            stage: int(manifest["incremental_payload_bytes"][stage]) for stage in STAGES
        },
        record_checksum=str(manifest["progressive_record_checksum"]),
        source_tensor_sha256=str(manifest["source_tensor_sha256"]),
    )
    return database, {
        **manifest,
        "manifest_file": manifest_path.name,
        "manifest_sha256": sha256_file(manifest_path),
    }


@dataclass(frozen=True)
class RefinementOutput:
    status: str
    initial_survivors: tuple[int, ...]
    final_survivors: tuple[int, ...]
    stage_rows: tuple[dict[str, Any], ...]
    endpoint_rows: tuple[dict[str, Any], ...]
    logical_bytes: int
    pages_4k: int
    macs: int
    first_clear_stage: str
    stop_reason: str


def execute_refinement(
    *,
    survivor_ids: object,
    coarse_lower: object,
    coarse_upper: object,
    base_interval: Interval,
    route_databases: Sequence[RouteStageDatabase],
    activation_intervals: Sequence[DerivedActivationInterval],
    routing_weights: object,
    policy: RefinementPolicy = RefinementPolicy(),
) -> RefinementOutput:
    """Execute fail-closed D4 -> D6 -> DEXACT with uncertain inputs."""

    ids = np.asarray(survivor_ids, dtype=np.int64)
    if ids.ndim != 1 or (ids.size and np.any(ids[:-1] >= ids[1:])):
        raise ValueError("survivor IDs differ")
    coarse = Interval(np.asarray(coarse_lower, dtype=np.float64), np.asarray(coarse_upper, dtype=np.float64))
    if coarse.shape != ids.shape or base_interval.shape != ids.shape:
        raise ValueError("coarse/base interval geometry differs")
    initial = tuple(map(int, ids))
    if not initial:
        return RefinementOutput(
            status="CERTIFIED",
            initial_survivors=(),
            final_survivors=(),
            stage_rows=(),
            endpoint_rows=(),
            logical_bytes=0,
            pages_4k=0,
            macs=0,
            first_clear_stage="D0",
            stop_reason="",
        )
    decision = initial_refinement_decision(len(initial), policy)
    if not decision["execute"]:
        projected = tuple(
            {
                "stage": stage,
                "status": "NOT_EXECUTED_PROJECTED",
                "survivors_entering": len(initial),
                "survivors_remaining": "NOT_EXECUTED",
                "incremental_logical_bytes": "NOT_EXECUTED",
                "incremental_pages_4k": "NOT_EXECUTED",
                "incremental_macs": "NOT_EXECUTED",
                "projected_logical_bytes": projected_stage_cost(len(initial), stage, policy)["logical_bytes"],
                "projected_page_bytes": projected_stage_cost(len(initial), stage, policy)["page_bytes"],
                "stop_reason": ";".join(decision["reasons"]),
            }
            for stage in STAGES
        )
        return RefinementOutput(
            status="NOT_EXECUTED_PROJECTED",
            initial_survivors=initial,
            final_survivors=initial,
            stage_rows=projected,
            endpoint_rows=(),
            logical_bytes=0,
            pages_4k=0,
            macs=0,
            first_clear_stage="NOT_EXECUTED",
            stop_reason=";".join(decision["reasons"]),
        )

    routes = tuple(route_databases)
    activation_records = tuple(activation_intervals)
    weights = np.asarray(routing_weights, dtype=np.float64)
    if (
        len(routes) != 8
        or len(activation_records) != 8
        or weights.shape != (8,)
        or any(not isinstance(value, DerivedActivationInterval) for value in activation_records)
    ):
        raise ValueError("final-MoE refinement requires exactly eight routes")
    if tuple(value.slot for value in activation_records) != tuple(range(8)):
        raise SurvivorDirectDError("derived activation slots are not ordered 0..7")
    activations = tuple(value.interval for value in activation_records)
    if tuple(route.slot for route in routes) != tuple(range(8)):
        raise ValueError("route slots are not ordered 0..7")
    if any(not np.array_equal(route.survivor_ids, ids) for route in routes):
        raise SurvivorDirectDError("route database survivor identity differs")

    active = np.arange(ids.size, dtype=np.int64)
    current_lower = np.asarray(coarse.lower, dtype=np.float64).copy()
    current_upper = np.asarray(coarse.upper, dtype=np.float64).copy()
    total_logical = total_pages = total_macs = 0
    stage_rows: list[dict[str, Any]] = []
    endpoint_rows: list[dict[str, Any]] = []
    stop_reason = ""
    for stage_number, stage in enumerate(STAGES):
        cost = projected_stage_cost(active.size, stage, policy)
        if (total_pages + cost["pages_4k"]) * PAGE > policy.page_budget_bytes:
            stop_reason = (
                f"projected_cumulative_{stage}_page_traffic_exceeds_complete_final_MoE_six_bit"
            )
            for omitted in STAGES[stage_number:]:
                projected_cost = projected_stage_cost(active.size, omitted, policy)
                stage_rows.append(
                    {
                        "stage": omitted,
                        "status": "NOT_EXECUTED_PROJECTED",
                        "survivors_entering": int(active.size),
                        "survivors_remaining": "NOT_EXECUTED",
                        "incremental_logical_bytes": "NOT_EXECUTED",
                        "incremental_pages_4k": "NOT_EXECUTED",
                        "incremental_macs": "NOT_EXECUTED",
                        "projected_logical_bytes": projected_cost["logical_bytes"],
                        "projected_page_bytes": projected_cost["page_bytes"],
                        "stop_reason": stop_reason,
                    }
                )
            break

        raw = Interval(base_interval.lower[active], base_interval.upper[active])
        checksums: list[str] = []
        for route, activation, weight in zip(routes, activations, weights, strict=True):
            contribution = coefficient_activation_dot(
                route.stage_lower[stage][active],
                route.stage_upper[stage][active],
                activation,
            )
            raw = interval_add(raw, interval_scale(contribution, float(weight)))
            checksums.append(route.record_checksum)
        prior = Interval(current_lower[active], current_upper[active])
        refined = interval_intersection(prior, raw)
        current_lower[active] = refined.lower
        current_upper[active] = refined.upper
        entering = active.copy()
        keep = refined.lower <= 0.0
        active = entering[keep]
        total_logical += cost["logical_bytes"]
        total_pages += cost["pages_4k"]
        total_macs += cost["macs"]
        stage_rows.append(
            {
                "stage": stage,
                "status": "EXECUTED",
                "survivors_entering": int(entering.size),
                "eliminated": int(entering.size - active.size),
                "survivors_remaining": int(active.size),
                "incremental_logical_bytes": cost["logical_bytes"],
                "incremental_pages_4k": cost["pages_4k"],
                "incremental_macs": cost["macs"],
                "cumulative_logical_bytes": total_logical,
                "cumulative_pages_4k": total_pages,
                "cumulative_macs": total_macs,
                "stage_records_checksum": _canonical_sha(
                    {
                        "stage": stage,
                        "records": checksums,
                        "activation_intervals": [
                            value.record_checksum for value in activation_records
                        ],
                        "entering_ids": ids[entering].tolist(),
                    }
                ),
                "activation_interval_checksums": ";".join(
                    value.record_checksum for value in activation_records
                ),
                "stop_reason": "",
            }
        )
        for index in entering:
            endpoint_rows.append(
                {
                    "competitor": int(ids[index]),
                    "stage": stage,
                    "lower": float(current_lower[index]),
                    "upper": float(current_upper[index]),
                    "cleared": bool(current_lower[index] > 0.0),
                }
            )
        if not active.size:
            break

    final = tuple(map(int, ids[active]))
    if not final:
        executed = [row["stage"] for row in stage_rows if row["status"] == "EXECUTED"]
        first_clear = str(executed[-1]) if executed else "D0"
        status = "CERTIFIED"
    elif stop_reason:
        first_clear = "NOT_CERTIFIED_STOPPED_PROJECTED"
        status = "NOT_EXECUTED_PROJECTED_REMAINDER"
    else:
        first_clear = "UNCERTIFIED_AFTER_EXACT_D"
        status = "UNCERTIFIED_AFTER_EXACT_D"
    return RefinementOutput(
        status=status,
        initial_survivors=initial,
        final_survivors=final,
        stage_rows=tuple(stage_rows),
        endpoint_rows=tuple(endpoint_rows),
        logical_bytes=total_logical,
        pages_4k=total_pages,
        macs=total_macs,
        first_clear_stage=first_clear,
        stop_reason=stop_reason,
    )


def audit_endpoint_rows(
    endpoint_rows: Sequence[Mapping[str, Any]],
    exact_margin_lower: Mapping[int, float],
    exact_margin_upper: Mapping[int, float],
) -> dict[str, Any]:
    """Post-decision audit; exact margins are intentionally accepted only here."""

    failures = 0
    maximum_undercoverage = 0.0
    for row in endpoint_rows:
        competitor = int(row["competitor"])
        exact_lower = float(exact_margin_lower[competitor])
        exact_upper = float(exact_margin_upper[competitor])
        lower = float(row["lower"])
        upper = float(row["upper"])
        bad = lower > exact_lower or upper < exact_upper
        failures += int(bad)
        if bad:
            maximum_undercoverage = max(
                maximum_undercoverage, lower - exact_lower, exact_upper - upper
            )
    return {
        "endpoint_containment_failures": failures,
        "maximum_endpoint_undercoverage": maximum_undercoverage,
        "status": "contained" if failures == 0 else "failure",
    }


__all__ = [
    "DEFAULT_MAX_SURVIVORS",
    "DerivedActivationInterval",
    "FULL_FINAL_MOE_Q8_BYTES",
    "FULL_FINAL_MOE_SIX_BIT_BYTES",
    "RefinementOutput",
    "RefinementPolicy",
    "RouteStageDatabase",
    "STAGES",
    "SurvivorDirectDError",
    "audit_endpoint_rows",
    "authenticate_survivor_set",
    "build_route_stage_database",
    "bind_derived_activation_interval",
    "coefficient_activation_dot",
    "execute_refinement",
    "initial_refinement_decision",
    "load_route_stage_database",
    "persist_route_stage_database",
    "persist_survivor_set",
    "projected_stage_cost",
    "select_runtime_b5_scenario",
    "stage_payload_per_route",
    "stage_pages_per_route",
]
