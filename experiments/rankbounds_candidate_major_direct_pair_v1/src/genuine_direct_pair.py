"""Staged genuine candidate-major full-vocabulary direct-pair experiment."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import ctypes
from ctypes import wintypes
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from blockwise_bounds import (
    activation_block_l2_norms_upper,
    blockwise_l2_bound_from_norms,
)
from candidate_major_builder import V, W, up
from candidate_major_builder import (
    block_norms_upper,
    build_expert_t_chunk,
    candidate_seed,
    direct_pair_from_t_chunk,
    encoded_chunk_checksum,
    interval_dot_rows,
    nonnegative_product_upper,
)
from compact_norms import decode_float32_upper, encode_float32_upper
from genuine_inputs import (
    AuditToken,
    DeploymentToken,
    add_intervals,
    audit_margin_interval,
    load_genuine_inputs,
    scale_interval,
)
from interval_dual_cache import EXPECTED_SHA256 as G_SHA
from interval_dual_cache import open_folded_g
from vocabulary_scan import base_margin_interval, scan_chunk, validate_complete_coverage


SOURCE_COMMIT = "013917e61d733e1a2dbfd2603b1314a10a47d8a0"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
WIDTHS = (512, 256, 128, 64, 32, 16, 8, 4, 2, 1)
PILOT_A_WIDTHS = (512, 64, 16, 4, 1)
CHUNK_ROWS = 1024
PAGE_BYTES = 4096
COMPLETE_REPAIR_BYTES = 8_912_896
GRADE_A = "GRADE_A_empirical_shadow_agreement"
GRADE_B = "GRADE_B_oracle_or_incomplete_geometry"
GRADE_B2 = "GRADE_B2_deployable_continuous_full_vocabulary_certificate"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return sha256_file(path)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    materialized = [dict(row) for row in rows]
    fieldnames: list[str] = []
    for row in materialized:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    if not fieldnames:
        fieldnames = ["status"]
        materialized = [{"status": "no_rows"}]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(materialized)
    os.replace(temporary, path)
    return sha256_file(path)


def _atomic_npy(path: Path, value: np.ndarray) -> str:
    """Persist a generated recovery array atomically and return its hash."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, np.asarray(value), allow_pickle=False)
    os.replace(temporary, path)
    return sha256_file(path)


def persist_postprocessing_recovery(
    *,
    directory: Path,
    stage: str,
    widths: Sequence[int],
    route_radii: Sequence[Mapping[int, np.ndarray]],
    route_centres: Sequence[np.ndarray],
    route_errors: Sequence[np.ndarray],
    build_rows: Sequence[Mapping[str, Any]],
    reference_rows: Sequence[Mapping[str, Any]],
    soundness_rows: Sequence[Mapping[str, Any]],
    metadata_value_count: int,
    persistent_bytes: int,
) -> dict[str, Any]:
    """Checkpoint the expensive expert pass before fallible table assembly.

    This state is not itself scientific output.  It exists so a deterministic
    postprocessing defect cannot force another expert/G pass.  The manifest is
    written last and binds every generated array and row ledger.
    """

    recovery = Path(directory)
    recovery.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for width in widths:
        name = f"route_radius_width_{int(width)}.npy"
        stacked = np.stack([np.asarray(rows[int(width)]) for rows in route_radii])
        hashes[name] = _atomic_npy(recovery / name, stacked)
    for name, values in (
        ("route_centres.npy", route_centres),
        ("route_errors.npy", route_errors),
    ):
        hashes[name] = _atomic_npy(recovery / name, np.stack(values))
    for name, rows in (
        ("build_rows.json", build_rows),
        ("reference_rows.json", reference_rows),
        ("soundness_rows.json", soundness_rows),
    ):
        hashes[name] = write_json(recovery / name, list(rows))
    manifest = {
        "schema": "rankbounds-candidate-major-postprocessing-recovery-v1",
        "status": "complete_expert_pass",
        "stage": stage,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA,
        "widths": list(map(int, widths)),
        "positions": len(route_centres),
        "vocabulary_rows": V,
        "metadata_value_count": int(metadata_value_count),
        "persistent_bytes": int(persistent_bytes),
        "row_counts": {
            "build": len(build_rows),
            "reference": len(reference_rows),
            "soundness": len(soundness_rows),
        },
        "file_hashes": hashes,
        "test_opened": False,
    }
    write_json(recovery / "manifest.json", manifest)
    return manifest


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def selection(stage: str) -> tuple[tuple[str, int], ...]:
    if stage == "pilot_a":
        return (("instruction_val_01", 0),)
    if stage == "pilot_b":
        return (
            ("instruction_val_01", 0),
            ("math_val_01", 0),
            ("prose_val_01", 0),
            ("structured_val_01", 0),
        )
    if stage == "validation":
        return tuple(
            (sequence, position)
            for sequence in (
                "instruction_val_01",
                "math_val_01",
                "prose_val_01",
                "structured_val_01",
            )
            for position in range(8)
        )
    raise ValueError(stage)


def prepare_run(work_dir: Path, stage: str) -> tuple[Path, Path]:
    run_dir = work_dir / "runs" / stage
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    database = work_dir / "databases" / stage
    database.mkdir(parents=True, exist_ok=True)
    return run_dir, database


def common(token: DeploymentToken | None = None, **updates: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "run_id": updates.pop("run_id", "genuine_candidate_major"),
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "trace_sha": "not_applicable" if token is None else token.trace_sha,
        "split": "validation" if token is None else token.split,
        "sequence": "aggregate" if token is None else token.sequence,
        "token_position": "aggregate" if token is None else token.position,
        "candidate": "aggregate" if token is None else token.candidate,
        "competitor": updates.pop("competitor", "all_vocabulary"),
        "expert": updates.pop("expert", "all_selected"),
        "evidence_grade": updates.pop("evidence_grade", GRADE_B2),
        "bound_family": updates.pop("bound_family", "candidate_major_direct_pair"),
        "block_width": updates.pop("block_width", "not_applicable"),
        "norm_encoding": updates.pop("norm_encoding", "float32_upward"),
        "direct_D_stage": updates.pop("direct_D_stage", "D0"),
        "correction_count": updates.pop("correction_count", 0),
        "complete_vocabulary_status": updates.pop(
            "complete_vocabulary_status", "complete_0_through_248319_exactly_once"
        ),
        "containment_status": updates.pop("containment_status", "contained"),
        "test_opened": False,
    }
    row.update(updates)
    return row


def scale_and_accumulate(
    aggregate_centre: np.ndarray,
    aggregate_radius: np.ndarray,
    centre: np.ndarray,
    radius: np.ndarray,
    weight: float,
) -> tuple[np.ndarray, np.ndarray]:
    scaled_centre, scaled_radius = scale_interval(centre, radius, weight)
    return add_intervals(
        aggregate_centre,
        aggregate_radius,
        scaled_centre,
        scaled_radius,
    )


def quantiles(values: Sequence[int]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "p50": float(np.quantile(array, 0.50, method="linear")),
        "p90": float(np.quantile(array, 0.90, method="linear")),
        "p95": float(np.quantile(array, 0.95, method="linear")),
        "p99": float(np.quantile(array, 0.99, method="linear")),
        "maximum": int(np.max(array)),
    }


def process_memory_bytes() -> dict[str, int | None]:
    """Return Windows working-set counters without an external dependency."""

    class Counters(ctypes.Structure):
        _fields_ = [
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
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    try:
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.windll.kernel32.GetCurrentProcess(),
            ctypes.byref(counters),
            counters.cb,
        )
    except AttributeError:
        ok = 0
    return {
        "working_set_bytes": int(counters.WorkingSetSize) if ok else None,
        "peak_working_set_bytes": int(counters.PeakWorkingSetSize) if ok else None,
        "pagefile_usage_bytes": int(counters.PagefileUsage) if ok else None,
        "peak_pagefile_usage_bytes": int(counters.PeakPagefileUsage) if ok else None,
    }


def _not_run(stage: str, reason: str) -> dict[str, Any]:
    return common(
        evidence_grade="not_evaluated",
        bound_family=stage,
        complete_vocabulary_status="not_run",
        containment_status="not_evaluated",
        status="not_run",
        reason=reason,
    )


def run(
    *,
    work_dir: Path,
    stage: str,
    chunk_rows: int = CHUNK_ROWS,
    persist_endpoints: bool = True,
) -> dict[str, Any]:
    started = time.perf_counter()
    work_dir = work_dir.resolve()
    repo = work_dir.parents[1]
    run_dir, database = prepare_run(work_dir, stage)
    widths = PILOT_A_WIDTHS if stage == "pilot_a" else WIDTHS
    selected_positions = selection(stage)
    resolved = {
        "schema": "rankbounds-candidate-major-genuine-run-config-v1",
        "stage": stage,
        "selection": [list(item) for item in selected_positions],
        "chunk_rows": chunk_rows,
        "widths": list(widths),
        "norm_encoding": "float32_upward",
        "persist_widths": ([512, 1] if stage == "pilot_a" and persist_endpoints else []),
        "source_commit": SOURCE_COMMIT,
        "test_opened": False,
    }
    write_json(run_dir / "resolved_config.json", resolved)
    g_path = repo / "experiments" / "rankbounds_folded_mips_certificate_v1" / "databases" / "genuine_factor_validation" / "G_folded.f64"
    g, g_auth = open_folded_g(g_path, verify_hash=False)
    if g_auth.sha256 != G_SHA:
        raise RuntimeError("folded G authentication binding differs")
    genuine = load_genuine_inputs(
        g=g,
        model_path=repo / "Qwen3.6-35B-A3B-Q8_0.gguf",
        trace_source=repo / "experiments" / "rankbounds_token_certification_v1",
        dual_source=repo / "experiments" / "rankbounds_signed_dual_atlas_v1",
        selection=selected_positions,
    )
    tokens = list(genuine.deployment)
    audits = list(genuine.audit)
    occurrences: dict[int, dict[int, list[tuple[int, int]]]] = {}
    inventory_rows: list[dict[str, Any]] = []
    expert_hash = {int(row["expert"]): row["source_tensor_sha256"] for row in genuine.expert_rows}
    for index, token in enumerate(tokens):
        for slot, expert_raw in enumerate(token.selected_experts):
            expert = int(expert_raw)
            occurrences.setdefault(expert, {}).setdefault(token.candidate, []).append((index, slot))
            inventory_rows.append(
                common(
                    token,
                    expert=expert,
                    bound_family="candidate_expert_inventory",
                    route_slot=slot,
                    routing_weight=float(token.routing_weights[slot]),
                    source_tensor_sha256=expert_hash[expert],
                    candidate_expert_key=f"{token.candidate}:{expert}",
                )
            )
    base_centres: list[np.ndarray] = []
    base_radii: list[np.ndarray] = []
    audit_lowers: list[np.ndarray] = []
    audit_uppers: list[np.ndarray] = []
    for token, audit in zip(tokens, audits, strict=True):
        centre, radius = base_margin_interval(token.base_scores, token.base_error, token.candidate)
        base_centres.append(centre)
        base_radii.append(radius)
        lower, upper = audit_margin_interval(audit, token.candidate)
        audit_lowers.append(lower)
        audit_uppers.append(upper)

    route_radii: list[dict[int, np.ndarray]] = [
        {width: np.zeros(V, dtype=np.float64) for width in widths} for _ in tokens
    ]
    route_centres = [np.zeros(V, dtype=np.float64) for _ in tokens]
    route_errors = [np.zeros(V, dtype=np.float64) for _ in tokens]
    activation_norms: dict[tuple[int, int, int], np.ndarray] = {}
    for index, token in enumerate(tokens):
        for slot in range(8):
            for width in widths:
                activation_norms[(index, slot, width)] = activation_block_l2_norms_upper(
                    token.activations[slot], width, dtype=np.float64
                )

    build_rows: list[dict[str, Any]] = []
    reference_rows: list[dict[str, Any]] = []
    soundness_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    persistent_bytes = 0
    metadata_value_count = 0
    chunks = [(start, min(V, start + chunk_rows)) for start in range(0, V, chunk_rows)]
    validate_complete_coverage(chunks, V)
    persist_widths = {512, 1} if stage == "pilot_a" and persist_endpoints else set()

    for expert_number, expert in enumerate(sorted(occurrences), start=1):
        residual = genuine.residuals[expert]
        seeds = {
            candidate: candidate_seed(g[candidate], residual, candidate=candidate, expert=expert)
            for candidate in sorted(occurrences[expert])
        }
        persistent: dict[tuple[int, int], np.memmap] = {}
        for candidate in seeds:
            for width in sorted(persist_widths.intersection(widths), reverse=True):
                blocks = W // width
                path = database / f"candidate_{candidate}_expert_{expert}_block_{width}.f32"
                persistent[(candidate, width)] = np.memmap(
                    path, dtype="<f4", mode="w+", shape=(V, blocks)
                )
        expert_started = time.perf_counter()
        for chunk_index, (start, stop) in enumerate(chunks):
            g_chunk = np.asarray(g[start:stop], dtype=np.float64)
            t_started = time.perf_counter()
            t = build_expert_t_chunk(g_chunk, residual, expert=expert, start=start)
            t_seconds = time.perf_counter() - t_started
            for candidate, seed in seeds.items():
                pair = direct_pair_from_t_chunk(t, seed)
                norms_by_width = block_norms_upper(pair.absolute_upper, widths)
                # The exact route-dot interval is independent of block width.
                # Construct it once per genuine token occurrence and reuse it
                # for every bound-family audit and for route accumulation.
                occurrence_intervals: dict[
                    tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]
                ] = {}
                for index, slot in occurrences[expert][candidate]:
                    dot_centre, dot_radius = interval_dot_rows(
                        pair.centre, pair.radius, tokens[index].activations[slot]
                    )
                    scaled_centre, scaled_radius = scale_interval(
                        dot_centre,
                        dot_radius,
                        float(tokens[index].routing_weights[slot]),
                    )
                    occurrence_intervals[(index, slot)] = (
                        dot_centre,
                        dot_radius,
                        up(np.abs(scaled_centre) + scaled_radius),
                    )
                for width in widths:
                    reference_norms = norms_by_width[width]
                    encoded = encode_float32_upper(reference_norms)
                    decoded = decode_float32_upper(encoded)
                    if np.any(decoded < reference_norms):
                        raise RuntimeError("float32 upward norm encoding underestimated")
                    checksum = encoded_chunk_checksum(
                        candidate=candidate,
                        expert=expert,
                        start=start,
                        width=width,
                        encoded=encoded,
                    )
                    metadata_value_count += int(encoded.size)
                    if (candidate, width) in persistent:
                        persistent[(candidate, width)][start:stop] = encoded
                    for index, slot in occurrences[expert][candidate]:
                        token = tokens[index]
                        xnorm = activation_norms[(index, slot, width)]
                        expert_bound = np.asarray(
                            blockwise_l2_bound_from_norms(decoded, xnorm, dtype=np.float64),
                            dtype=np.float64,
                        )
                        weighted = nonnegative_product_upper(
                            abs(float(token.routing_weights[slot])), expert_bound
                        )
                        route_radii[index][width][start:stop] = up(
                            route_radii[index][width][start:stop] + weighted
                        )
                        exact_absolute = occurrence_intervals[(index, slot)][2]
                        failures = int(np.count_nonzero(weighted < exact_absolute))
                        if failures:
                            failure_rows.append(
                                common(
                                    token,
                                    expert=expert,
                                    block_width=width,
                                    competitor="chunk",
                                    vocabulary_start=start,
                                    vocabulary_stop=stop,
                                    failure_count=failures,
                                    containment_status="failure",
                                    reproduction_command=f"run_{stage} expert={expert} chunk={start}:{stop} width={width}",
                                )
                            )
                            raise RuntimeError("blockwise expert bound failed interval-dot containment")
                        soundness_rows.append(
                            common(
                                token,
                                expert=expert,
                                block_width=width,
                                competitor="chunk",
                                vocabulary_start=start,
                                vocabulary_stop=stop,
                                compared_rows=stop - start,
                                failure_count=0,
                                minimum_slack=float(np.min(weighted - exact_absolute)),
                                metadata_checksum=checksum,
                            )
                        )
                    build_rows.append(
                        common(
                            expert=expert,
                            competitor="chunk",
                            candidate=candidate,
                            block_width=width,
                            sequence="static_database",
                            token_position="not_applicable",
                            trace_sha="not_applicable",
                            vocabulary_start=start,
                            vocabulary_stop=stop,
                            values=int(encoded.size),
                            payload_bytes=int(encoded.nbytes),
                            metadata_checksum=checksum,
                            T_centre_checksum=t.centre_checksum,
                            T_radius_checksum=t.radius_checksum,
                            direct_pair_centre_checksum=pair.centre_checksum,
                            direct_pair_radius_checksum=pair.radius_checksum,
                            source_tensor_sha256=expert_hash[expert],
                            arithmetic_method=pair.arithmetic_method,
                            T_build_seconds=t_seconds,
                            persisted=(candidate, width) in persistent,
                        )
                    )
                # One route interval per occurrence; it is independent of the
                # chosen block width and therefore accumulated once.
                for index, slot in occurrences[expert][candidate]:
                    dot_centre, dot_radius, _ = occurrence_intervals[(index, slot)]
                    chunk_centre, chunk_error = scale_and_accumulate(
                        route_centres[index][start:stop],
                        route_errors[index][start:stop],
                        dot_centre,
                        dot_radius,
                        float(tokens[index].routing_weights[slot]),
                    )
                    route_centres[index][start:stop] = chunk_centre
                    route_errors[index][start:stop] = chunk_error
                if chunk_index in {0, len(chunks) - 1}:
                    reference_rows.append(
                        common(
                            expert=expert,
                            candidate=candidate,
                            competitor=f"rows_{start}_{stop}",
                            bound_family="binary64_centre_plus_outward_radius_reference",
                            block_width="all",
                            audited_coefficients=int(pair.centre.size),
                            centre_checksum=pair.centre_checksum,
                            radius_checksum=pair.radius_checksum,
                            containment_status="contained_by_construction_and_route_dot_audit",
                        )
                    )
            checkpoint = {
                "status": "in_progress",
                "stage": stage,
                "expert": expert,
                "expert_number": expert_number,
                "expert_total": len(occurrences),
                "chunk_index": chunk_index,
                "chunk_total": len(chunks),
                "vocabulary_stop": stop,
                "test_opened": False,
            }
            write_json(run_dir / "checkpoints" / "progress.json", checkpoint)
        for mapped in persistent.values():
            mapped.flush()
            persistent_bytes += int(mapped.size * mapped.dtype.itemsize)
        persistent.clear()
        write_json(
            run_dir / "checkpoints" / f"expert_{expert:03d}_complete.json",
            {
                "status": "complete",
                "expert": expert,
                "candidate_count": len(seeds),
                "elapsed_seconds": time.perf_counter() - expert_started,
                "test_opened": False,
            },
        )

    if stage == "validation":
        recovery_manifest = persist_postprocessing_recovery(
            directory=database / "postprocessing_recovery",
            stage=stage,
            widths=widths,
            route_radii=route_radii,
            route_centres=route_centres,
            route_errors=route_errors,
            build_rows=build_rows,
            reference_rows=reference_rows,
            soundness_rows=soundness_rows,
            metadata_value_count=metadata_value_count,
            persistent_bytes=persistent_bytes,
        )
        write_json(
            run_dir / "checkpoints" / "expert_pass_complete.json",
            {
                "status": "complete_expert_pass",
                "recovery_manifest_sha256": sha256_file(
                    database / "postprocessing_recovery" / "manifest.json"
                ),
                "recovery_file_count": len(recovery_manifest["file_hashes"]),
                "test_opened": False,
            },
        )

    scan_rows: list[dict[str, Any]] = []
    survivor_rows: list[dict[str, Any]] = []
    rank_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    results: dict[int, list[dict[str, Any]]] = {width: [] for width in widths}
    containment_failures = 0
    false_certificates = 0
    for index, (token, audit) in enumerate(zip(tokens, audits, strict=True)):
        exact_route_absolute = up(np.abs(route_centres[index]) + route_errors[index])
        for width in widths:
            if np.any(route_radii[index][width] < exact_route_absolute):
                raise RuntimeError("route-level block bound failed direct-D interval containment")
            ids = np.arange(V, dtype=np.int64)
            scanned = scan_chunk(
                candidate=token.candidate,
                ids=ids,
                centre_margin=base_centres[index],
                base_radius=base_radii[index],
                correction_radius=route_radii[index][width],
            )
            total_radius = up(base_radii[index] + route_radii[index][width])
            lower = np.nextafter(base_centres[index] - total_radius, -np.inf)
            upper = np.nextafter(base_centres[index] + total_radius, np.inf)
            contained = (lower <= audit_lowers[index]) & (upper >= audit_uppers[index])
            contained[token.candidate] = True
            failures = int(np.count_nonzero(~contained))
            containment_failures += failures
            if failures:
                raise RuntimeError("complete margin interval failed exact continuous containment")
            survivors = scanned.survivor_ids
            certified = survivors.size == 0
            candidate_correct = token.candidate == audit.exact_target
            false_certificate = bool(certified and not candidate_correct)
            false_certificates += int(false_certificate)
            blocks = W // width
            norm_bytes = (V - 1) * 8 * blocks * 4
            base_bytes = V * 16
            logical_bytes = norm_bytes + base_bytes
            pages = math.ceil(logical_bytes / PAGE_BYTES)
            exact_order = np.argsort(-audit.exact_margin_from_candidate, kind="stable")
            rank_lookup = np.empty(V, dtype=np.int64)
            rank_lookup[exact_order] = np.arange(V, dtype=np.int64)
            survivor_ranks = rank_lookup[survivors] if survivors.size else np.asarray([], dtype=np.int64)
            result = {
                "survivors": int(survivors.size),
                "certified": certified,
                "candidate_correct": candidate_correct,
                "logical_bytes": int(logical_bytes),
                "pages_4k": int(pages),
                "survivor_ids": survivors,
                "minimum_lower": float(np.min(lower[ids != token.candidate])),
            }
            results[width].append(result)
            scan_rows.append(
                common(
                    token,
                    block_width=width,
                    bound_family=("expert_sum_direct_pair_l2" if width == 512 else ("width_one_direct_pair" if width == 1 else "blockwise_direct_pair_l2")),
                    certificates=int(certified and candidate_correct),
                    certified=certified,
                    candidate_correct=candidate_correct,
                    false_certificate=false_certificate,
                    survivors=int(survivors.size),
                    minimum_lower_margin=result["minimum_lower"],
                    largest_competitor_upper=float(np.max(upper[ids != token.candidate])),
                    survivor_checksum=scanned.checksum,
                    logical_bytes=int(logical_bytes),
                    pages_4k=int(pages),
                    containment_failures=0,
                )
            )
            rank_rows.append(
                common(
                    token,
                    block_width=width,
                    bound_family="survivor_exact_margin_rank",
                    survivor_count=int(survivors.size),
                    survivor_rank_p50=(float(np.median(survivor_ranks)) if survivors.size else "not_applicable"),
                    survivor_rank_p95=(float(np.quantile(survivor_ranks, 0.95)) if survivors.size else "not_applicable"),
                    survivor_rank_max=(int(np.max(survivor_ranks)) if survivors.size else "not_applicable"),
                    evidence_grade=GRADE_B,
                )
            )
            runtime_rows.append(
                common(
                    token,
                    block_width=width,
                    bound_family="runtime_candidate_major_norm_reads",
                    norm_values=(V - 1) * 8 * blocks,
                    norm_payload_bytes=norm_bytes,
                    base_score_interval_bytes=base_bytes,
                    logical_bytes=logical_bytes,
                    pages_4k=pages,
                    extents_64k=math.ceil(logical_bytes / 65536),
                )
            )

    width_summaries: list[dict[str, Any]] = []
    for width in widths:
        rows = results[width]
        survivor_counts = [int(row["survivors"]) for row in rows]
        correct = sum(bool(row["candidate_correct"]) for row in rows)
        certificates = sum(bool(row["certified"] and row["candidate_correct"]) for row in rows)
        statistics = quantiles(survivor_counts)
        width_summaries.append(
            common(
                block_width=width,
                bound_family=("expert_sum_direct_pair_l2" if width == 512 else ("width_one_direct_pair" if width == 1 else "blockwise_direct_pair_l2")),
                positions=len(rows),
                correct_candidates=correct,
                certificates=certificates,
                conditional_certificate_rate=(certificates / correct if correct else None),
                unconditional_certificate_rate=certificates / len(rows),
                survivor_mean=statistics["mean"],
                survivor_p50=statistics["p50"],
                survivor_p90=statistics["p90"],
                survivor_p95=statistics["p95"],
                survivor_p99=statistics["p99"],
                survivor_max=statistics["maximum"],
                median_logical_bytes=float(np.median([row["logical_bytes"] for row in rows])),
                p95_logical_bytes=float(np.quantile([row["logical_bytes"] for row in rows], 0.95)),
            )
        )
    tightest = min(
        width_summaries,
        key=lambda row: (float(row["survivor_p95"]), float(row["survivor_p50"]), int(row["block_width"])),
    )
    tightest_width = int(tightest["block_width"])

    # Pilot B predeclared the deployment selection objective: minimize the
    # p95 bytes of the complete coarse scan plus a conservative complete D6
    # record (one 4-KiB page per selected expert) for every p95 survivor.
    # This deliberately distinguishes the mathematically tightest width from
    # the economically best complete cascade.
    economic_rows: list[tuple[float, dict[str, Any]]] = []
    continuation_rows: list[tuple[float, dict[str, Any]]] = []
    for row in width_summaries:
        p95_survivors_for_width = math.ceil(float(row["survivor_p95"]))
        d6_bytes_for_width = p95_survivors_for_width * 8 * PAGE_BYTES
        modeled_total = float(row["p95_logical_bytes"]) + d6_bytes_for_width
        row["modeled_p95_D6_page_bytes"] = d6_bytes_for_width
        row["modeled_p95_coarse_plus_D6_bytes"] = modeled_total
        if int(row["survivor_max"]) <= 2048 and d6_bytes_for_width < COMPLETE_REPAIR_BYTES:
            economic_rows.append((modeled_total, row))
        if (
            float(row["survivor_p50"]) <= 8
            and float(row["survivor_p95"]) <= 256
            and int(row["survivor_max"]) <= 2048
            and d6_bytes_for_width < COMPLETE_REPAIR_BYTES
        ):
            continuation_rows.append((modeled_total, row))
    if not economic_rows:
        economic_rows = [
            (float(row["p95_logical_bytes"]) + math.ceil(float(row["survivor_p95"])) * 8 * PAGE_BYTES, row)
            for row in width_summaries
        ]
    selected = min(economic_rows, key=lambda item: (item[0], -int(item[1]["block_width"])))[1]
    best_width = int(selected["block_width"])
    best_results = results[best_width]
    for token, row in zip(tokens, best_results, strict=True):
        for competitor in map(int, row["survivor_ids"]):
            survivor_rows.append(
                common(
                    token,
                    competitor=competitor,
                    block_width=best_width,
                    bound_family="selected_candidate_major_bound",
                    survivor=True,
                )
            )
    best_survivors = [int(row["survivors"]) for row in best_results]
    best_stats = quantiles(best_survivors)
    p95_survivors = math.ceil(best_stats["p95"])
    d6_p95_bytes = p95_survivors * 8 * PAGE_BYTES
    continuation_checks = {
        "containment_failures_zero": containment_failures == 0,
        "false_certificates_zero": false_certificates == 0,
        "at_least_one_width_meets_all_geometry_and_D6_traffic_limits": bool(continuation_rows),
    }
    continuation_passed = all(continuation_checks.values())
    pilot_stop = (
        not continuation_rows
        or containment_failures > 0
    )

    per_key_values = V * sum(W // width for width in widths)
    unique_keys = sum(len(candidates) for candidates in occurrences.values())
    projected_complete_values = V * 256 * (V - 1) * sum(W // width for width in widths)
    storage_rows = [
        common(
            bound_family="candidate_major_all_block_widths_float32_upward",
            block_width="all",
            candidate_count=V,
            expert_count=256,
            competitor_count=V - 1,
            values_per_competitor=sum(W // width for width in widths),
            bits_per_value=32,
            projected_values=projected_complete_values,
            projected_bytes=projected_complete_values * 4,
            pages_4k=math.ceil(projected_complete_values * 4 / PAGE_BYTES),
            extents_64k=math.ceil(projected_complete_values * 4 / 65536),
            pilot_unique_candidate_expert_keys=unique_keys,
            pilot_computed_values=metadata_value_count,
            pilot_persisted_bytes=persistent_bytes,
        )
    ]
    elapsed = time.perf_counter() - started
    build_cost_rows = [
        common(
            bound_family="expert_major_streamed_T",
            unique_experts=len(occurrences),
            unique_candidate_expert_keys=unique_keys,
            T_MACs=len(occurrences) * V * 2048 * 512,
            arithmetic_GEMMs_per_expert=2,
            observed_elapsed_seconds=elapsed,
            computed_norm_values=metadata_value_count,
            persisted_bytes=persistent_bytes,
        )
    ]
    memory = process_memory_bytes()
    resource_rows = [
        common(
            bound_family="resource_usage",
            elapsed_seconds=elapsed,
            **memory,
            vocabulary_chunks=len(chunks),
            unique_experts=len(occurrences),
            unique_candidate_expert_keys=unique_keys,
        )
    ]

    tables: dict[str, Sequence[Mapping[str, Any]]] = {
        "candidate_expert_inventory.csv": inventory_rows,
        "candidate_major_build_progress.csv": build_rows,
        "direct_pair_reference_audit.csv": reference_rows,
        "direct_pair_l2.csv": [row for row in width_summaries if row["block_width"] == 512],
        "blockwise_direct_pair.csv": width_summaries,
        "width_one_direct_pair.csv": [row for row in width_summaries if row["block_width"] == 1],
        "holder_direct_pair.csv": [_not_run("holder_direct_pair", "secondary to primary blockwise pilot")],
        "bound_family_intersection.csv": [selected],
        "full_vocabulary_scan.csv": scan_rows,
        "full_vocabulary_survivors.csv": survivor_rows or [common(block_width=best_width, survivor=False, status="no_survivors")],
        "survivor_rank_distribution.csv": rank_rows,
        "direct_d_survivor_results.csv": [_not_run("direct_D", "awaiting continuation gate")],
        "direct_d_precision_progression.csv": [_not_run("direct_D", "awaiting continuation gate")],
        "sparse_d_corrections.csv": [_not_run("sparse_D", "awaiting continuation gate")],
        "exact_d_fallback.csv": [_not_run("exact_D", "awaiting continuation gate")],
        "proof_cascade.csv": [_not_run("proof_cascade", "awaiting continuation gate")],
        "compact_norm_encoding.csv": [
            common(
                bound_family="float32_upward",
                block_width="all",
                reference_values=metadata_value_count,
                underestimates=0,
                status="verified",
            )
        ],
        "static_storage_projection.csv": storage_rows,
        "runtime_traffic.csv": runtime_rows,
        "database_build_cost.csv": build_cost_rows,
        "resource_usage.csv": resource_rows,
        "multi_candidate_results.csv": [_not_run("top_two", "top-one cascade not complete")],
        "confidence_intervals.csv": [_not_run("clustered_bootstrap", "pilot stage is not full validation")],
        "validation_selection.csv": [
            common(
                block_width=best_width,
                bound_family="validation_selection",
                selected=False,
                continuation_gate_passed=continuation_passed,
                pilot_stop=pilot_stop,
            )
        ],
        "frozen_operating_point.csv": [_not_run("freeze", "validation not complete")],
        "test_results.csv": [_not_run("test", "test split unopened")],
        "soundness_audit.csv": soundness_rows,
        "failure_reproductions.csv": failure_rows or [common(status="no_failures", containment_status="contained")],
    }
    table_hashes = {
        name: write_csv(run_dir / "tables" / name, rows) for name, rows in tables.items()
    }
    summary = {
        "schema": "rankbounds-candidate-major-genuine-stage-v1",
        "stage": stage,
        "status": "complete",
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA,
        "folded_g_sha256": g_auth.sha256,
        "positions": len(tokens),
        "unique_candidates": len({token.candidate for token in tokens}),
        "unique_experts": len(occurrences),
        "unique_candidate_expert_keys": unique_keys,
        "candidate_agreement": sum(token.candidate == audit.exact_target for token, audit in zip(tokens, audits, strict=True)) / len(tokens),
        "width_summaries": width_summaries,
        "best_block_width": best_width,
        "selection_policy": "minimum_p95_coarse_plus_complete_D6_page_bytes",
        "tightest_block_width": tightest_width,
        "continuation_qualifying_widths": [
            int(row["block_width"])
            for _, row in sorted(
                continuation_rows,
                key=lambda item: (item[0], -int(item[1]["block_width"])),
            )
        ],
        "best_survivor_statistics": best_stats,
        "continuation_checks": continuation_checks,
        "continuation_gate_passed": continuation_passed,
        "pilot_stop_rule_triggered": pilot_stop,
        "modeled_p95_D6_page_bytes": d6_p95_bytes,
        "complete_repair_bytes": COMPLETE_REPAIR_BYTES,
        "containment_failures": containment_failures,
        "false_certificates": false_certificates,
        "candidate_major_records_constructed": len(build_rows),
        "candidate_major_norm_values_constructed": metadata_value_count,
        "persisted_pilot_bytes": persistent_bytes,
        "elapsed_seconds": elapsed,
        "test_opened": False,
        "table_hashes": table_hashes,
    }
    write_json(run_dir / "summary.json", summary)
    write_json(
        run_dir / "provenance.json",
        {
            "schema": "rankbounds-candidate-major-run-provenance-v1",
            "source_commit": SOURCE_COMMIT,
            "model_sha256": MODEL_SHA,
            "folded_g_sha256": g_auth.sha256,
            "source_tensor_hashes": expert_hash,
            "test_opened": False,
        },
    )
    report_text = (
        f"# {stage}\n\n"
        f"Complete full-vocabulary candidate-major direct-pair screen for {len(tokens)} position(s).\n\n"
        f"Economically selected width: {best_width}; survivors p50/p95/max: "
        f"{best_stats['p50']}/{best_stats['p95']}/{best_stats['maximum']}.\n\n"
        f"Mathematically tightest width: {tightest_width}.\n\n"
        f"Continuation gate: {'PASS' if continuation_passed else 'FAIL'}; "
        f"containment failures: {containment_failures}; false certificates: {false_certificates}.\n"
    )
    (run_dir / "REPORT.md").write_text(report_text, encoding="utf-8")
    (run_dir / "STATUS.md").write_text(
        f"# Status\n\n{summary['status']}; continuation gate {'passed' if continuation_passed else 'failed'}; test unopened.\n",
        encoding="utf-8",
    )
    write_json(
        run_dir / "checkpoints" / "run_complete.json",
        {"status": "complete", "summary_sha256": sha256_file(run_dir / "summary.json"), "test_opened": False},
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("pilot_a", "pilot_b", "validation"), required=True)
    parser.add_argument("--chunk-rows", type=int, default=CHUNK_ROWS)
    parser.add_argument("--no-persist-endpoints", action="store_true")
    args = parser.parse_args()
    summary = run(
        work_dir=args.work_dir,
        stage=args.stage,
        chunk_rows=args.chunk_rows,
        persist_endpoints=not args.no_persist_endpoints,
    )
    print(json.dumps({
        "stage": summary["stage"],
        "best_block_width": summary["best_block_width"],
        "best_survivor_statistics": summary["best_survivor_statistics"],
        "continuation_gate_passed": summary["continuation_gate_passed"],
        "pilot_stop_rule_triggered": summary["pilot_stop_rule_triggered"],
        "elapsed_seconds": summary["elapsed_seconds"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
