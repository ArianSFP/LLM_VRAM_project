"""Observed application-level I/O study for immutable proof records.

This module deliberately distinguishes bytes returned by explicit ``os.read``
calls from physical NVMe traffic.  Windows' cache manager may satisfy any read,
and this experiment does not have a safe, portable cache-flush mechanism.
Consequently, the first timing is only a best-effort first read in this
benchmark process; it is never labelled a physical-device cold read.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from dual_database import (
    PAGE_BYTES,
    read_dual_row,
    write_dual_row,
)


SCHEMA = "rankbounds-nvme-io-study-v1"
MODEL_SHA256 = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)
EXTENT_BYTES = 65_536
DUAL_MAGIC = "RANKBOUNDS_SIGNED_DUAL_ROW"
SCALAR_MAGIC = "RANKBOUNDS_SCALAR_LOOKUP_V1"
FIRST_READ_CAVEAT = (
    "best_effort_first_read_in_this_process; OS cache was not and cannot "
    "safely be forcibly flushed; construction or other processes may have "
    "left pages resident"
)
PHYSICAL_BYTES_STATUS = (
    "unavailable_no_physical_device_counter; application_read_bytes_are_not_"
    "physical_NVMe_bytes"
)


IDENTITY_COLUMNS = (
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
)


@dataclass(frozen=True)
class BenchmarkRequest:
    path: Path
    record_kind: str
    split: str
    sequence: str
    token_position: int
    route_signature: str
    candidate: int
    competitor: int
    expert: int
    trace_sha: str
    representation: str
    precision_stage: str
    block_size: int
    codebook: str
    competitor_rank: int = 0
    expert_slot: int = 0
    linked_dual_path: Path | None = None


@dataclass(frozen=True)
class ValidatedBlob:
    header: Mapping[str, Any]
    logical_payload_bytes: int
    header_bytes: int
    padding_bytes: int
    payload_count: int
    record_checksum: str


def _canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while True:
            block = stream.read(1 << 20)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _parse_header_page(blob: bytes) -> dict[str, Any]:
    if len(blob) < PAGE_BYTES:
        raise ValueError("record is shorter than one 4-KiB header page")
    encoded = blob[:PAGE_BYTES].split(b"\0", 1)[0].rstrip(b"\n")
    try:
        header = json.loads(encoded.decode("ascii"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("record header is not valid canonical ASCII JSON") from exc
    if not isinstance(header, dict):
        raise ValueError("record header must be a JSON object")
    return header


def validate_dual_blob(blob: bytes) -> ValidatedBlob:
    """Validate a complete signed-dual record without performing more I/O."""

    header = _parse_header_page(blob)
    if header.get("magic") != DUAL_MAGIC or header.get("format_version") != 1:
        raise ValueError("unsupported signed-dual record")
    if int(header.get("total_bytes", -1)) != len(blob):
        raise ValueError("signed-dual byte count differs from its header")
    payloads: list[bytes] = []
    for kind in ("center", "radius"):
        offset = int(header[f"{kind}_offset"])
        count = int(header[f"{kind}_bytes"])
        if offset % PAGE_BYTES:
            raise ValueError("signed-dual payload is not 4-KiB aligned")
        payload = blob[offset : offset + count]
        if len(payload) != count:
            raise ValueError("truncated signed-dual payload")
        if _sha256_bytes(payload) != str(header[f"{kind}_sha256"]):
            raise ValueError(f"signed-dual {kind} checksum mismatch")
        payloads.append(payload)
    checksum_header = dict(header)
    recorded = str(checksum_header.pop("record_checksum_sha256", ""))
    expected = _sha256_bytes(
        _canonical_json(checksum_header) + b"".join(payloads)
    )
    if recorded != expected:
        raise ValueError("signed-dual record checksum mismatch")
    logical = sum(len(payload) for payload in payloads)
    padding = len(blob) - PAGE_BYTES - logical
    if padding < 0:
        raise ValueError("negative signed-dual padding")
    identity = header.get("identity")
    provenance = header.get("provenance")
    if not isinstance(identity, dict) or not isinstance(provenance, dict):
        raise ValueError("signed-dual identity/provenance is absent")
    return ValidatedBlob(
        header=header,
        logical_payload_bytes=logical,
        header_bytes=PAGE_BYTES,
        padding_bytes=padding,
        payload_count=2,
        record_checksum=recorded,
    )


def validate_scalar_blob(blob: bytes) -> ValidatedBlob:
    """Validate every payload and the whole-record checksum of a scalar table."""

    header = _parse_header_page(blob)
    if header.get("magic") != SCALAR_MAGIC:
        raise ValueError("unsupported scalar lookup record")
    if int(header.get("total_bytes", -1)) != len(blob):
        raise ValueError("scalar lookup byte count differs from its header")
    stages = header.get("stages")
    if not isinstance(stages, list) or not stages:
        raise ValueError("scalar lookup record has no stages")
    payloads: list[bytes] = []
    occupied = PAGE_BYTES
    prior_end = PAGE_BYTES
    for record in stages:
        if not isinstance(record, dict):
            raise ValueError("invalid scalar stage metadata")
        offset = int(record["offset"])
        count = int(record["bytes"])
        if offset % PAGE_BYTES or offset < prior_end or count <= 0:
            raise ValueError("invalid scalar payload layout")
        payload = blob[offset : offset + count]
        if len(payload) != count:
            raise ValueError("truncated scalar lookup payload")
        if _sha256_bytes(payload) != str(record["sha256"]):
            raise ValueError("scalar lookup payload checksum mismatch")
        payloads.append(payload)
        occupied += count
        prior_end = offset + count
    checksum_header = dict(header)
    recorded = str(checksum_header.pop("record_checksum_sha256", ""))
    expected = _sha256_bytes(
        _canonical_json(checksum_header) + b"".join(payloads)
    )
    if recorded != expected:
        raise ValueError("scalar lookup record checksum mismatch")
    padding = len(blob) - occupied
    if padding < 0:
        raise ValueError("negative scalar lookup padding")
    return ValidatedBlob(
        header=header,
        logical_payload_bytes=sum(len(payload) for payload in payloads),
        header_bytes=PAGE_BYTES,
        padding_bytes=padding,
        payload_count=len(payloads),
        record_checksum=recorded,
    )


def _read_once(path: Path) -> tuple[bytes, int, int, int]:
    """Return bytes, elapsed ns, explicit read-call count, returned bytes."""

    size = path.stat().st_size
    descriptor = -1
    chunks: list[bytes] = []
    calls = 0
    returned = 0
    started = time.perf_counter_ns()
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        remaining = size
        while remaining:
            chunk = os.read(descriptor, remaining)
            calls += 1
            if not chunk:
                break
            chunks.append(chunk)
            returned += len(chunk)
            remaining -= len(chunk)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    elapsed = time.perf_counter_ns() - started
    blob = b"".join(chunks)
    if returned != size or len(blob) != size:
        raise IOError(f"short application read for {path}")
    return blob, elapsed, calls, returned


def benchmark_record(
    request: BenchmarkRequest,
    *,
    run_id: str,
    model_sha: str = MODEL_SHA256,
) -> dict[str, Any]:
    """Measure and authenticate one immutable file, failing closed on mismatch."""

    source = request.path.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    first_blob, first_ns, first_calls, first_bytes = _read_once(source)
    warm_blob, warm_ns, warm_calls, warm_bytes = _read_once(source)
    if first_blob != warm_blob:
        raise RuntimeError("immutable proof record changed between timed reads")
    checksum_started = time.perf_counter_ns()
    if request.record_kind == "dual":
        validated = validate_dual_blob(first_blob)
        checksum_ns = time.perf_counter_ns() - checksum_started
        identity = validated.header["identity"]
        if (
            identity.get("kind") != "D"
            or int(identity.get("expert_id", -1)) != request.expert
            or int(identity.get("candidate_id", -1)) != request.candidate
            or int(identity.get("competitor_id", -1)) != request.competitor
        ):
            raise ValueError("signed-dual file identity differs from request")
        provenance = validated.header["provenance"]
        if str(provenance.get("model_sha256", "")) != model_sha:
            raise ValueError("signed-dual model SHA differs from authoritative model")
        linked_status = "not_applicable_dual_record"
        linked_validation_ns = 0
    elif request.record_kind == "scalar":
        validated = validate_scalar_blob(first_blob)
        checksum_ns = time.perf_counter_ns() - checksum_started
        if str(validated.header.get("model_id", "")) != request.codebook:
            raise ValueError("scalar table codebook/model identity mismatch")
        if request.linked_dual_path is None:
            raise ValueError("scalar table lacks a linked signed-dual record")
        linked_started = time.perf_counter_ns()
        linked = read_dual_row(request.linked_dual_path)
        expected = str(validated.header.get("source_dual_checksum", ""))
        actual = str(linked.header.get("record_checksum_sha256", ""))
        if expected != actual:
            raise ValueError("scalar table source-dual checksum mismatch")
        if (
            linked.identity.expert_id != request.expert
            or linked.identity.candidate_id != request.candidate
            or linked.identity.competitor_id != request.competitor
        ):
            raise ValueError("scalar table linked-dual identity mismatch")
        linked_validation_ns = time.perf_counter_ns() - linked_started
        linked_status = "pass_source_dual_record_checksum_and_identity_match"
    else:
        raise ValueError("record_kind must be dual or scalar")
    static_bytes = len(first_blob)
    pages = math.ceil(static_bytes / PAGE_BYTES)
    extents = math.ceil(static_bytes / EXTENT_BYTES)
    return {
        "run_id": run_id,
        "model_sha": model_sha,
        "trace_sha": request.trace_sha,
        "split": request.split,
        "sequence": request.sequence,
        "token_position": request.token_position,
        "route_signature": request.route_signature,
        "candidate": request.candidate,
        "competitor_or_vocabulary_node": request.competitor,
        "expert": request.expert,
        "expert_slot": request.expert_slot,
        "evidence_grade": (
            "io_measurement_only_no_certificate; source_record_grade_b_"
            "contained_pair_incomplete_vocabulary"
        ),
        "representation": request.representation,
        "precision_stage": request.precision_stage,
        "block_size": request.block_size,
        "codebook": request.codebook,
        "atlas_cell": "",
        "tree_depth": -1,
        "static_database_bytes": static_bytes,
        "runtime_bytes": first_bytes,
        "containment_status": (
            "record_checksum_contained; no_margin_certificate_evaluated"
        ),
        "test_opened": False,
        "benchmark_status": "pass_authenticated_application_read",
        "record_path": str(source),
        "record_kind": request.record_kind,
        "competitor_rank": request.competitor_rank,
        "record_checksum_sha256": validated.record_checksum,
        "linked_source_dual_status": linked_status,
        "logical_payload_bytes": validated.logical_payload_bytes,
        "header_index_bytes": validated.header_bytes,
        "alignment_padding_bytes": validated.padding_bytes,
        "filesystem_or_directory_index_bytes": "",
        "filesystem_index_status": "unavailable_not_measured",
        "record_alignment_bytes": int(
            validated.header.get("alignment_bytes", PAGE_BYTES)
        ),
        "record_is_4k_aligned_size": static_bytes % PAGE_BYTES == 0,
        "payload_count": validated.payload_count,
        "logical_4k_pages_touched": pages,
        "logical_64k_extents_touched": extents,
        "page_extent_status": (
            "derived_from_complete_file_span; not physical device telemetry"
        ),
        "first_read_elapsed_ns": first_ns,
        "first_read_elapsed_us": first_ns / 1_000.0,
        "first_read_calls": first_calls,
        "first_read_call_bytes": first_bytes,
        "first_read_cache_status": FIRST_READ_CAVEAT,
        "immediate_warm_read_elapsed_ns": warm_ns,
        "immediate_warm_read_elapsed_us": warm_ns / 1_000.0,
        "immediate_warm_read_calls": warm_calls,
        "immediate_warm_read_call_bytes": warm_bytes,
        "warm_read_status": "immediate_second_identical_application_read",
        "checksum_validation_elapsed_ns": checksum_ns,
        "checksum_validation_elapsed_us": checksum_ns / 1_000.0,
        "checksum_validation_status": (
            "pass_all_payload_hashes_and_whole_record_checksum"
        ),
        "linked_source_dual_validation_elapsed_ns": linked_validation_ns,
        "linked_source_dual_validation_elapsed_us": (
            linked_validation_ns / 1_000.0
        ),
        "observed_application_read_bytes": first_bytes,
        "observed_physical_device_bytes": "",
        "physical_device_bytes_status": PHYSICAL_BYTES_STATUS,
        "system_quiescence_status": (
            "no_exclusive_device_access; unrelated OS and repository I/O may "
            "still occur"
        ),
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_validation_pairs(
    table_path: Path, *, token_limit: int
) -> list[dict[str, str]]:
    """Select both top-two pairs for deterministic validation tokens only."""

    if token_limit <= 0:
        raise ValueError("token_limit must be positive")
    rows = _read_csv(table_path)
    if not rows:
        raise ValueError("scalar lookup result table is empty")
    splits = {str(row.get("split", "")) for row in rows}
    if splits != {"validation"}:
        raise ValueError(
            "scalar lookup table contains a non-validation split; refusing I/O "
            "selection to keep test data closed"
        )
    depth_one = [
        row for row in rows if int(row.get("precision_stage", "0")) == 1
    ]
    all_keys = {
        (str(row["sequence"]), int(row["token_position"])) for row in depth_one
    }
    positions_by_sequence: dict[str, list[int]] = {}
    for sequence, position in sorted(all_keys):
        positions_by_sequence.setdefault(sequence, []).append(position)
    token_keys: list[tuple[str, int]] = []
    depth = 0
    while len(token_keys) < min(token_limit, len(all_keys)):
        added = False
        for sequence in sorted(positions_by_sequence):
            positions = positions_by_sequence[sequence]
            if depth < len(positions):
                token_keys.append((sequence, positions[depth]))
                added = True
                if len(token_keys) == min(token_limit, len(all_keys)):
                    break
        if not added:
            break
        depth += 1
    selected_keys = set(token_keys)
    selected = [
        row
        for row in depth_one
        if (str(row["sequence"]), int(row["token_position"])) in selected_keys
    ]
    selected.sort(
        key=lambda row: (
            str(row["sequence"]),
            int(row["token_position"]),
            str(row["codebook"]),
            int(row["competitor_rank"]),
        )
    )
    expected = len(token_keys) * 2 * len({row["codebook"] for row in depth_one})
    if len(selected) != expected:
        raise ValueError("selected scalar lookup token groups are incomplete")
    return selected


def build_requests(
    work: Path,
    *,
    token_limit: int,
) -> tuple[list[BenchmarkRequest], list[BenchmarkRequest]]:
    """Construct deterministic K=8 dual and scalar request streams."""

    scalar_table = work / "runs" / "scalar_lookup" / "tables" / (
        "scalar_lookup_results.csv"
    )
    rows = load_validation_pairs(scalar_table, token_limit=token_limit)
    dual_root = work / "databases" / "dual_pilot_k8"
    scalar_root = work / "databases" / "scalar_lookup"
    route_table = (
        work
        / "runs"
        / "route_query_identity"
        / "tables"
        / "route_signatures.csv"
    )
    route_rows = _read_csv(route_table)
    if any(row.get("split") == "test" for row in route_rows):
        raise ValueError("route-signature table unexpectedly contains test rows")
    validation_routes: dict[tuple[str, int], tuple[int, ...]] = {}
    validation_route_signatures: dict[tuple[str, int], str] = {}
    validation_route_candidates: dict[tuple[str, int], int] = {}
    validation_route_trace_sha: dict[tuple[str, int], str] = {}
    for route_row in route_rows:
        if route_row.get("split") != "validation":
            continue
        key = (
            str(route_row["sequence"]),
            int(route_row["token_position"]),
        )
        experts = tuple(
            int(value)
            for value in json.loads(
                str(route_row["expert_ids_in_captured_order"])
            )
        )
        if len(experts) != 8 or len(set(experts)) != 8:
            raise ValueError("route signature does not contain 8 unique experts")
        validation_routes[key] = experts
        validation_route_signatures[key] = str(route_row["route_signature"])
        validation_route_candidates[key] = int(route_row["candidate"])
        validation_route_trace_sha[key] = str(route_row["trace_sha"])
    dual_requests: list[BenchmarkRequest] = []
    scalar_requests: list[BenchmarkRequest] = []
    dual_seen: set[tuple[str, int, int, int, int]] = set()
    for row in rows:
        sequence = str(row["sequence"])
        position = int(row["token_position"])
        candidate = int(row["candidate"])
        competitor = int(row["competitor_or_node"])
        competitor_rank = int(row["competitor_rank"])
        codebook = str(row["codebook"])
        route_key = (sequence, position)
        if route_key not in validation_routes:
            raise ValueError(
                f"missing authenticated route signature for {sequence}/{position}"
            )
        if str(row["route_signature"]) != validation_route_signatures[route_key]:
            raise ValueError("scalar and route tables disagree on route signature")
        if candidate != validation_route_candidates[route_key]:
            raise ValueError("scalar and route tables disagree on shadow candidate")
        if str(row["trace_sha"]) != validation_route_trace_sha[route_key]:
            raise ValueError("scalar and route tables disagree on trace SHA")
        for expert_slot, expert in enumerate(validation_routes[route_key]):
            scalar_path = (
                scalar_root
                / codebook
                / f"expert_{expert:03d}"
                / (
                    f"candidate_{candidate:06d}_"
                    f"competitor_{competitor:06d}.scalar"
                )
            )
            if not scalar_path.is_file():
                raise FileNotFoundError(scalar_path)
            dual_path = (
                dual_root
                / f"expert_{expert:03d}"
                / "D"
                / (
                    f"candidate_{candidate:06d}_"
                    f"competitor_{competitor:06d}.dual"
                )
            )
            common = {
                "split": "validation",
                "sequence": sequence,
                "token_position": position,
                "route_signature": str(row["route_signature"]),
                "candidate": candidate,
                "competitor": competitor,
                "expert": expert,
                "trace_sha": str(row["trace_sha"]),
                "competitor_rank": competitor_rank,
                "expert_slot": expert_slot,
            }
            dual_key = (sequence, position, candidate, competitor, expert)
            if dual_key not in dual_seen:
                dual_seen.add(dual_key)
                dual_requests.append(
                    BenchmarkRequest(
                        path=dual_path,
                        record_kind="dual",
                        representation="direct_D_binary64_interval_full_record",
                        precision_stage="exact_interval_complete",
                        block_size=512,
                        codebook="not_applicable",
                        linked_dual_path=None,
                        **common,
                    )
                )
            scalar_requests.append(
                BenchmarkRequest(
                    path=scalar_path,
                    record_kind="scalar",
                    representation="scalar_lookup_all_stages_full_record",
                    precision_stage="all_persisted_stages",
                    block_size=int(row["block_size"]),
                    codebook=codebook,
                    linked_dual_path=dual_path,
                    **common,
                )
            )
    dual_requests.sort(
        key=lambda item: (
            item.sequence,
            item.token_position,
            item.candidate,
            item.competitor_rank,
            item.expert_slot,
        )
    )
    scalar_requests.sort(
        key=lambda item: (
            item.sequence,
            item.token_position,
            item.codebook,
            item.candidate,
            item.competitor_rank,
            item.expert_slot,
        )
    )
    return dual_requests, scalar_requests


def _snapshot_tree(root: Path, pattern: str) -> tuple[int, int]:
    files = sorted(root.rglob(pattern)) if root.exists() else []
    return len(files), sum(path.stat().st_size for path in files)


def _competing_processes() -> tuple[list[dict[str, Any]], str]:
    patterns = (
        "scalar_study.py",
        "signed_block_study.py",
        "dual_pilot_k128_validation1",
    )
    try:
        import psutil  # type: ignore
    except ImportError:
        return [], "unavailable_psutil_not_installed"
    matches: list[dict[str, Any]] = []
    for process in psutil.process_iter(("pid", "cmdline")):
        try:
            command = " ".join(process.info.get("cmdline") or [])
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue
        if any(pattern in command for pattern in patterns):
            matches.append({"pid": int(process.info["pid"]), "command": command})
    return matches, "available"


def verify_writers_complete(work: Path) -> dict[str, Any]:
    """Fail closed if a required/started database lacks its terminal summary."""

    required = ("dual_pilot_k8", "scalar_lookup")
    optional_started = ("dual_pilot_k128_validation1",)
    competing_readers = ("signed_block_refinement",)
    checked: list[str] = []
    summaries: dict[str, Mapping[str, Any]] = {}
    for run_id in required:
        summary_path = work / "runs" / run_id / "summary.json"
        if not summary_path.is_file():
            raise RuntimeError(f"{run_id} has no terminal summary; writer may be active")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("status") != "pass":
            raise RuntimeError(f"{run_id} terminal status is not pass")
        checked.append(run_id)
        summaries[run_id] = summary
    for run_id in optional_started:
        database = work / "databases" / run_id
        summary_path = work / "runs" / run_id / "summary.json"
        if database.exists() and any(database.rglob("*.dual")):
            if not summary_path.is_file():
                raise RuntimeError(
                    f"{run_id} database exists without terminal summary; "
                    "refusing latency timing while its writer may be active"
                )
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary.get("status") != "pass":
                raise RuntimeError(f"{run_id} terminal status is not pass")
            checked.append(run_id)
            summaries[run_id] = summary
    for run_id in competing_readers:
        run_directory = work / "runs" / run_id
        if not run_directory.exists():
            continue
        summary_path = run_directory / "summary.json"
        if not summary_path.is_file():
            raise RuntimeError(
                f"{run_id} has started without a terminal summary; refusing "
                "latency timing while a competing proof-database reader may "
                "be active"
            )
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("status") != "pass":
            raise RuntimeError(f"{run_id} terminal status is not pass")
        checked.append(run_id)
        summaries[run_id] = summary
    partials = sorted((work / "databases").rglob("*.partial"))
    if partials:
        raise RuntimeError(f"database contains {len(partials)} partial files")
    active_processes, process_check_status = _competing_processes()
    if active_processes:
        process_ids = ",".join(str(row["pid"]) for row in active_processes)
        raise RuntimeError(
            "competing database writer/reader process is still active "
            f"(PIDs {process_ids})"
        )
    roots = (
        (work / "databases" / "dual_pilot_k8", "*.dual"),
        (work / "databases" / "scalar_lookup", "*.scalar"),
    )
    before = tuple(_snapshot_tree(root, pattern) for root, pattern in roots)
    time.sleep(0.25)
    after = tuple(_snapshot_tree(root, pattern) for root, pattern in roots)
    if before != after:
        raise RuntimeError("database count/size changed during readiness check")
    dual_summary = summaries["dual_pilot_k8"].get("database")
    if not isinstance(dual_summary, dict):
        raise RuntimeError("dual_pilot_k8 summary lacks database accounting")
    if (
        int(dual_summary.get("files", -1)) != after[0][0]
        or int(dual_summary.get("static_bytes", -1)) != after[0][1]
    ):
        raise RuntimeError("dual_pilot_k8 files differ from terminal summary")
    scalar_summary = summaries["scalar_lookup"]
    if (
        int(scalar_summary.get("scalar_database_files", -1)) != after[1][0]
        or int(scalar_summary.get("scalar_database_static_bytes", -1))
        != after[1][1]
    ):
        raise RuntimeError("scalar lookup files differ from terminal summary")
    if "dual_pilot_k128_validation1" in summaries:
        optional_snapshot = _snapshot_tree(
            work / "databases" / "dual_pilot_k128_validation1", "*.dual"
        )
        optional_database = summaries["dual_pilot_k128_validation1"].get(
            "database"
        )
        if not isinstance(optional_database, dict) or (
            int(optional_database.get("files", -1)) != optional_snapshot[0]
            or int(optional_database.get("static_bytes", -1))
            != optional_snapshot[1]
        ):
            raise RuntimeError(
                "dual_pilot_k128_validation1 files differ from terminal summary"
            )
    else:
        optional_snapshot = (0, 0)
    return {
        "status": "pass_terminal_summaries_no_partials_stable_snapshot",
        "competing_process_check_status": process_check_status,
        "competing_processes": [],
        "runs_checked": checked,
        "dual_k8_snapshot": {"files": after[0][0], "bytes": after[0][1]},
        "scalar_snapshot": {"files": after[1][0], "bytes": after[1][1]},
        "dual_k128_validation1_snapshot": {
            "files": optional_snapshot[0],
            "bytes": optional_snapshot[1],
        },
    }


def validate_resume_without_mutation(path: Path) -> dict[str, Any]:
    """Exercise immutable dual-row resume validation without writing bytes."""

    before_stat = path.stat()
    before_hash = _sha256_file(path)
    record = read_dual_row(path)
    resumed, created = write_dual_row(
        path,
        record.identity,
        record.provenance,
        record.interval,
        extra=record.header.get("extra"),
        resume=True,
    )
    after_stat = path.stat()
    after_hash = _sha256_file(path)
    passed = (
        not created
        and resumed.header == record.header
        and before_hash == after_hash
        and before_stat.st_size == after_stat.st_size
        and before_stat.st_mtime_ns == after_stat.st_mtime_ns
    )
    if not passed:
        raise RuntimeError("immutable checkpoint resume validation failed")
    return {
        "status": "pass_existing_identical_checkpoint_reused",
        "record_path": str(path.resolve()),
        "created": created,
        "size_unchanged": before_stat.st_size == after_stat.st_size,
        "mtime_ns_unchanged": before_stat.st_mtime_ns == after_stat.st_mtime_ns,
        "sha256_unchanged": before_hash == after_hash,
        "record_checksum_sha256": record.header["record_checksum_sha256"],
    }


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        raise ValueError("cannot summarize an empty measurement")
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


def _common_aggregate(
    *,
    run_id: str,
    representation: str,
    static_bytes: int,
    runtime_bytes: int,
    codebook: str = "multiple_or_not_applicable",
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "model_sha": MODEL_SHA256,
        "trace_sha": "multiple_authenticated_validation_trace_payloads",
        "split": "validation_aggregate",
        "sequence": "multiple_validation_sequences",
        "token_position": -1,
        "route_signature": "multiple_order_preserved_route_signatures",
        "candidate": -1,
        "competitor_or_vocabulary_node": "top2_validation_pairs",
        "expert": "selected_8",
        "evidence_grade": "io_measurement_only_no_certificate",
        "representation": representation,
        "precision_stage": "aggregate",
        "block_size": -1,
        "codebook": codebook,
        "atlas_cell": "",
        "tree_depth": -1,
        "static_database_bytes": static_bytes,
        "runtime_bytes": runtime_bytes,
        "containment_status": "record_checksums_passed_no_margin_evaluated",
    }


def _resource_rows(
    observations: Sequence[Mapping[str, Any]],
    *,
    run_id: str,
    wall_seconds: float,
    cpu_seconds: float,
    process_io_before: Mapping[str, int] | None,
    process_io_after: Mapping[str, int] | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    representations = sorted(
        {
            (str(row["representation"]), str(row["codebook"]))
            for row in observations
        }
    )
    for representation, codebook in representations:
        subset = [
            row
            for row in observations
            if row["representation"] == representation
            and row["codebook"] == codebook
        ]
        common = _common_aggregate(
            run_id=run_id,
            representation=representation,
            static_bytes=sum(int(row["static_database_bytes"]) for row in subset),
            runtime_bytes=sum(int(row["runtime_bytes"]) for row in subset),
            codebook=codebook,
        )
        first = [float(row["first_read_elapsed_us"]) for row in subset]
        warm = [float(row["immediate_warm_read_elapsed_us"]) for row in subset]
        token_groups: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
        for row in subset:
            token_groups.setdefault(
                (str(row["sequence"]), int(row["token_position"])), []
            ).append(row)
        token_bytes = [
            sum(int(row["runtime_bytes"]) for row in group)
            for group in token_groups.values()
        ]
        token_pages = [
            sum(int(row["logical_4k_pages_touched"]) for row in group)
            for group in token_groups.values()
        ]
        token_extents = [
            sum(int(row["logical_64k_extents_touched"]) for row in group)
            for group in token_groups.values()
        ]
        rows.append(
            {
                **common,
                "test_opened": False,
                "status": "pass_application_level_measurement",
                "records_measured": len(subset),
                "application_first_read_bytes": sum(
                    int(row["first_read_call_bytes"]) for row in subset
                ),
                "application_warm_read_bytes": sum(
                    int(row["immediate_warm_read_call_bytes"]) for row in subset
                ),
                "logical_payload_bytes": sum(
                    int(row["logical_payload_bytes"]) for row in subset
                ),
                "logical_4k_pages": sum(
                    int(row["logical_4k_pages_touched"]) for row in subset
                ),
                "logical_64k_extents": sum(
                    int(row["logical_64k_extents_touched"]) for row in subset
                ),
                "tokens_measured": len(token_groups),
                "median_application_bytes_per_token": statistics.median(
                    token_bytes
                ),
                "p95_application_bytes_per_token": _percentile(
                    token_bytes, 95.0
                ),
                "median_logical_4k_pages_per_token": statistics.median(
                    token_pages
                ),
                "p95_logical_4k_pages_per_token": _percentile(
                    token_pages, 95.0
                ),
                "median_logical_64k_extents_per_token": statistics.median(
                    token_extents
                ),
                "p95_logical_64k_extents_per_token": _percentile(
                    token_extents, 95.0
                ),
                "median_first_read_us": statistics.median(first),
                "p95_first_read_us": _percentile(first, 95.0),
                "median_immediate_warm_read_us": statistics.median(warm),
                "p95_immediate_warm_read_us": _percentile(warm, 95.0),
                "benchmark_total_wall_seconds": wall_seconds,
                "benchmark_process_cpu_seconds": cpu_seconds,
                "process_io_counter_read_bytes_delta": (
                    ""
                    if process_io_before is None or process_io_after is None
                    else int(process_io_after["read_bytes"])
                    - int(process_io_before["read_bytes"])
                ),
                "process_io_counter_status": (
                    "unavailable"
                    if process_io_before is None or process_io_after is None
                    else "available_process_counter_not_physical_device_bytes"
                ),
                "observed_physical_device_bytes": "",
                "physical_device_bytes_status": PHYSICAL_BYTES_STATUS,
                "cache_cold_status": FIRST_READ_CAVEAT,
            }
        )
    return rows


def _load_process_io() -> Mapping[str, int] | None:
    try:
        import psutil  # type: ignore

        counters = psutil.Process().io_counters()
        return {
            "read_count": int(counters.read_count),
            "write_count": int(counters.write_count),
            "read_bytes": int(counters.read_bytes),
            "write_bytes": int(counters.write_bytes),
        }
    except (ImportError, AttributeError, OSError):
        return None


def _build_cost_rows(work: Path, *, run_id: str) -> list[dict[str, Any]]:
    source_runs = (
        "dual_pilot_k8",
        "dual_pilot_k128_validation1",
        "scalar_lookup",
        "activation_codebooks",
    )
    rows: list[dict[str, Any]] = []
    for source_run in source_runs:
        summary_path = work / "runs" / source_run / "summary.json"
        if not summary_path.is_file():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        elapsed = summary.get("construction_elapsed_seconds")
        if elapsed is None:
            elapsed = summary.get("elapsed_seconds")
        database = summary.get("database", {})
        if not isinstance(database, dict):
            database = {}
        files = database.get("files")
        static = database.get("static_bytes")
        if source_run == "scalar_lookup":
            files = summary.get("scalar_database_files", files)
            static = summary.get("scalar_database_static_bytes", static)
            elapsed = summary.get("elapsed_seconds", elapsed)
        if source_run == "activation_codebooks":
            files = summary.get("models", files)
            static = summary.get("database_static_bytes", static)
            elapsed = summary.get("database_build_seconds", elapsed)
        numeric_elapsed = (
            float(elapsed)
            if elapsed is not None and str(elapsed) not in {"", "None"}
            else None
        )
        numeric_files = (
            int(files) if files is not None and str(files) not in {"", "None"} else None
        )
        numeric_static = (
            int(static)
            if static is not None and str(static) not in {"", "None"}
            else None
        )
        counted_macs: int | str = ""
        counted_flops: int | str = ""
        mac_status = "unavailable_source_summary_did_not_supply_operations"
        if source_run.startswith("dual_pilot") and numeric_files is not None:
            # For every T/D coefficient the construction executes a nominal
            # dot, an absolute-product error dot, and a propagated-radius dot.
            # This excludes GGUF decode, row subtraction, audit, hashing, and
            # checkpoint I/O, so it is deliberately labelled a counted core.
            counted_macs = numeric_files * 512 * 2048 * 3
            counted_flops = counted_macs * 2
            mac_status = (
                "counted_interval_matvec_core_three_dot_equivalents_per_"
                "coefficient; excludes_decode_subtraction_audit_hash_and_io"
            )
        elif source_run == "scalar_lookup":
            counted = 0
            scalar_root = work / "databases" / "scalar_lookup"
            for model_directory in sorted(
                path for path in scalar_root.iterdir() if path.is_dir()
            ):
                metadata_path = (
                    work / "codebooks" / model_directory.name / "model.json"
                )
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                codebook_size = int(metadata["codebook_size"])
                stage_count = int(metadata["stage_count"])
                file_count = sum(1 for _ in model_directory.rglob("*.scalar"))
                counted += file_count * 512 * codebook_size * stage_count * 3
            counted_macs = counted
            counted_flops = counted * 2
            mac_status = (
                "counted_interval_lookup_dot_core_three_dot_equivalents_per_"
                "coefficient_codeword; excludes_norms_encoding_hash_and_io"
            )
        common = _common_aggregate(
            run_id=run_id,
            representation=f"observed_build_summary_{source_run}",
            static_bytes=numeric_static or 0,
            runtime_bytes=0,
        )
        rows.append(
            {
                **common,
                "test_opened": False,
                "status": "observed_summary_supplement",
                "source_run_id": source_run,
                "source_summary_path": str(summary_path.resolve()),
                "construction_elapsed_seconds": (
                    "" if numeric_elapsed is None else numeric_elapsed
                ),
                "record_or_model_count": (
                    "" if numeric_files is None else numeric_files
                ),
                "observed_static_bytes": (
                    "" if numeric_static is None else numeric_static
                ),
                "records_per_second": (
                    ""
                    if numeric_elapsed in (None, 0.0) or numeric_files is None
                    else numeric_files / numeric_elapsed
                ),
                "static_MiB_per_second": (
                    ""
                    if numeric_elapsed in (None, 0.0) or numeric_static is None
                    else numeric_static / (1 << 20) / numeric_elapsed
                ),
                "build_macs": counted_macs,
                "build_flops": counted_flops,
                "build_operation_status": (
                    "wall_and_bytes_from_authenticated_terminal_summary; "
                    + mac_status
                ),
                "construction_resumability": (
                    "immutable_per_record_checkpoint; valid existing dual rows "
                    "are reused; partial files fail readiness"
                    if source_run.startswith("dual_pilot")
                    else "source implementation checkpoint semantics reported "
                    "separately; no resumability claim inferred"
                ),
            }
        )
    return rows


def _csv_bytes(rows: Iterable[Mapping[str, Any]]) -> bytes:
    materialized = [dict(row) for row in rows]
    if not materialized:
        raise ValueError("refusing to write an empty CSV")
    fields: list[str] = []
    for name in IDENTITY_COLUMNS:
        if any(name in row for row in materialized):
            fields.append(name)
    for row in materialized:
        for name in row:
            if name not in fields:
                fields.append(name)
    from io import StringIO

    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(materialized)
    return stream.getvalue().encode("utf-8")


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _write_atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(content)
    os.replace(temporary, path)


def _hash_outputs(run_dir: Path, relatives: Sequence[str]) -> dict[str, str]:
    return {
        relative: _sha256_file(run_dir / relative) for relative in relatives
    }


def run_nvme_io_study(
    *,
    work_dir: Path,
    run_id: str = "nvme_io",
    token_limit: int = 8,
) -> dict[str, Any]:
    work = Path(work_dir).resolve()
    if not work.is_dir():
        raise FileNotFoundError(work)
    if not run_id or Path(run_id).name != run_id:
        raise ValueError("run_id must be one path-safe name")
    readiness = verify_writers_complete(work)
    dual_requests, scalar_requests = build_requests(
        work, token_limit=token_limit
    )
    if not dual_requests or not scalar_requests:
        raise RuntimeError("deterministic validation benchmark selection is empty")
    run_dir = work / "runs" / run_id
    for directory in (
        run_dir,
        run_dir / "tables",
        run_dir / "plots",
        run_dir / "checkpoints",
        run_dir / "logs",
        run_dir / "failures",
    ):
        directory.mkdir(parents=True, exist_ok=True)

    started_wall = time.perf_counter()
    started_cpu = time.process_time()
    process_io_before = _load_process_io()
    observations: list[dict[str, Any]] = []
    # Benchmark dual rows first. Scalar-source linkage can then read already
    # measured dual metadata without contaminating dual first-read timings.
    for request in (*dual_requests, *scalar_requests):
        observations.append(benchmark_record(request, run_id=run_id))
    process_io_after = _load_process_io()
    wall_seconds = time.perf_counter() - started_wall
    cpu_seconds = time.process_time() - started_cpu

    resume = validate_resume_without_mutation(dual_requests[0].path)
    resources = _resource_rows(
        observations,
        run_id=run_id,
        wall_seconds=wall_seconds,
        cpu_seconds=cpu_seconds,
        process_io_before=process_io_before,
        process_io_after=process_io_after,
    )
    build_cost = _build_cost_rows(work, run_id=run_id)
    if not build_cost:
        raise RuntimeError("no terminal build summaries were found")

    resolved = {
        "schema": SCHEMA,
        "run_id": run_id,
        "model_sha256": MODEL_SHA256,
        "split": "validation_only",
        "new_method_test_opened": False,
        "token_limit": token_limit,
        "selected_validation_tokens": sorted(
            {
                (row["sequence"], int(row["token_position"]))
                for row in observations
            }
        ),
        "record_order": "dual_first_then_scalar; lexicographic_identity",
        "read_method": (
            "os.open plus explicit os.read loop; full immutable record per "
            "timed sample; application bytes/calls counted"
        ),
        "first_read_cache_status": FIRST_READ_CAVEAT,
        "physical_device_bytes_status": PHYSICAL_BYTES_STATUS,
        "system_quiescence_status": (
            "no exclusive NVMe/device access; unrelated OS I/O was not blocked"
        ),
        "page_bytes": PAGE_BYTES,
        "extent_bytes": EXTENT_BYTES,
        "readiness": readiness,
    }
    provenance = {
        "schema": SCHEMA,
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_sha256": MODEL_SHA256,
        "test_opened": False,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "implementation_sha256": _sha256_file(Path(__file__).resolve()),
        "input_summary_sha256": {
            run: _sha256_file(work / "runs" / run / "summary.json")
            for run in readiness["runs_checked"]
        },
        "scalar_result_table_sha256": _sha256_file(
            work
            / "runs"
            / "scalar_lookup"
            / "tables"
            / "scalar_lookup_results.csv"
        ),
        "route_signature_table_sha256": _sha256_file(
            work
            / "runs"
            / "route_query_identity"
            / "tables"
            / "route_signatures.csv"
        ),
        "physical_device_counter": "not_available",
    }
    _write_atomic(run_dir / "resolved_config.json", _json_bytes(resolved))
    _write_atomic(run_dir / "provenance.json", _json_bytes(provenance))
    _write_atomic(
        run_dir / "tables" / "nvme_io.csv", _csv_bytes(observations)
    )
    _write_atomic(
        run_dir / "tables" / "resource_usage.csv", _csv_bytes(resources)
    )
    _write_atomic(
        run_dir / "tables" / "database_build_cost.csv", _csv_bytes(build_cost)
    )
    _write_atomic(
        run_dir / "checkpoints" / "resume_validation.json",
        _json_bytes(resume),
    )
    for child, note in (
        (
            "plots",
            "No plot is emitted by this microbenchmark; tabular latency "
            "observations are retained without a misleading cache-cold plot.",
        ),
        (
            "logs",
            "The runner writes its machine-readable result to standard output; "
            "no separate log was required.",
        ),
        (
            "failures",
            "No checksum, linkage, readiness, or resume failure occurred.",
        ),
    ):
        _write_atomic(
            run_dir / child / "README.md",
            f"# {child.title()}\n\n{note}\n".encode("utf-8"),
        )

    representations: dict[str, dict[str, Any]] = {}
    for resource in resources:
        representation_key = (
            f"{resource['representation']}::{resource['codebook']}"
        )
        representations[representation_key] = {
            "records": resource["records_measured"],
            "application_first_read_bytes": resource[
                "application_first_read_bytes"
            ],
            "logical_payload_bytes": resource["logical_payload_bytes"],
            "logical_4k_pages": resource["logical_4k_pages"],
            "logical_64k_extents": resource["logical_64k_extents"],
            "median_first_read_us": resource["median_first_read_us"],
            "p95_first_read_us": resource["p95_first_read_us"],
            "median_immediate_warm_read_us": resource[
                "median_immediate_warm_read_us"
            ],
            "p95_immediate_warm_read_us": resource[
                "p95_immediate_warm_read_us"
            ],
            "median_application_bytes_per_token": resource[
                "median_application_bytes_per_token"
            ],
            "p95_application_bytes_per_token": resource[
                "p95_application_bytes_per_token"
            ],
            "median_logical_4k_pages_per_token": resource[
                "median_logical_4k_pages_per_token"
            ],
            "p95_logical_4k_pages_per_token": resource[
                "p95_logical_4k_pages_per_token"
            ],
        }
    status_text = f"""# NVMe I/O study status

Status: PASS — {len(observations)} authenticated application-level record reads.

- Validation tokens sampled: {token_limit}
- Dual record requests: {len(dual_requests)}
- Scalar record requests: {len(scalar_requests)}
- Record checksum failures: 0
- Test opened: no
- Physical NVMe bytes: unavailable
- Cache-cold claim: none; the first read is best effort only
- Immutable checkpoint resume validation: PASS
"""
    report_text = f"""# Observed proof-record I/O microbenchmark

This run measured complete immutable proof-record reads selected from
{token_limit} deterministic validation tokens. Every measured dual row passed
its payload and whole-record checksums. Every scalar table additionally matched
the checksum and identity of its source direct-D row.

The byte counts are exact bytes returned to this Python process by explicit
`os.read` calls. They are not physical NVMe bytes. Windows may have satisfied
either timing from its cache, and no cache was forcibly flushed. Therefore the
first-read column is a best-effort process-local observation, while the second
column is an immediate warm reread.

Logical 4-KiB page and 64-KiB extent counts are derived from each complete file
span. They are layout traffic, not device telemetry. Filesystem/directory-index
bytes and physical device reads were unavailable and are left blank rather than
estimated.

Construction rates in `database_build_cost.csv` are supplements derived only
from terminal run summaries. The dual checkpoint resume test re-submitted one
identical row, observed `created=false`, and verified unchanged size, mtime, and
SHA-256.
"""
    _write_atomic(run_dir / "STATUS.md", status_text.encode("utf-8"))
    _write_atomic(run_dir / "REPORT.md", report_text.encode("utf-8"))
    outputs_to_hash = (
        "resolved_config.json",
        "provenance.json",
        "STATUS.md",
        "REPORT.md",
        "tables/nvme_io.csv",
        "tables/resource_usage.csv",
        "tables/database_build_cost.csv",
        "checkpoints/resume_validation.json",
        "plots/README.md",
        "logs/README.md",
        "failures/README.md",
    )
    output_hashes = _hash_outputs(run_dir, outputs_to_hash)
    summary = {
        "schema": SCHEMA,
        "run_id": run_id,
        "status": "pass",
        "model_sha256": MODEL_SHA256,
        "split": "validation_only",
        "test_opened": False,
        "validation_tokens_sampled": token_limit,
        "observations": len(observations),
        "dual_observations": len(dual_requests),
        "scalar_observations": len(scalar_requests),
        "checksum_failures": 0,
        "containment_failures": 0,
        "false_certificates": 0,
        "certificate_scope": "none_io_measurement_only",
        "physical_device_bytes": None,
        "physical_device_bytes_status": PHYSICAL_BYTES_STATUS,
        "first_read_cache_status": FIRST_READ_CAVEAT,
        "wall_seconds": wall_seconds,
        "process_cpu_seconds": cpu_seconds,
        "readiness": readiness,
        "resume_validation": resume,
        "representations": representations,
        "outputs": output_hashes,
    }
    _write_atomic(run_dir / "summary.json", _json_bytes(summary))
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--run-id", default="nvme_io")
    parser.add_argument("--token-limit", type=int, default=8)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        summary = run_nvme_io_study(
            work_dir=arguments.work_dir,
            run_id=arguments.run_id,
            token_limit=arguments.token_limit,
        )
    except Exception as exc:
        print(f"NVMe I/O study failed closed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
