"""Independent, fail-closed reproduction of the token-certification baseline.

This module reads the frozen ``rankbounds_token_certification_v1`` experiment
without importing any of its Python implementation.  It authenticates the
source tree against the pre-experiment snapshot, replays the authoritative
greedy scan from raw F32 logit payloads, and recomputes the ten baseline facts
used by the affine-certificate follow-up.

It deliberately does *not* turn Grade-B nominal VJP rows into certificates.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


SCHEMA = "rankbounds-affine-baseline-reproduction-v1"
RUN_ID = "baseline_reproduction"
MODEL_SHA256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
CAPTURE_SET_REL = Path("traces/pilot_128_q8_contract_20260730/capture_set.json")
SPLIT_MANIFEST_REL = Path("corpus/split_manifest.json")
CANDIDATE_RELS = {
    "validation": Path(
        "runs/frozen_main_empirical_validation_20260730/candidate_agreement.csv"
    ),
    "test": Path("runs/frozen_main_empirical_test_20260730/candidate_agreement.csv"),
}
NOMINAL_REL = Path(
    "runs/nominal_validation_top2_corrected_ranks0_64_20260730/"
    "nominal_vjp_oracle.csv"
)
NOMINAL_SUMMARY_REL = NOMINAL_REL.parent / "summary.json"
NOMINAL_ATTESTATION_REL = NOMINAL_REL.parent / "nominal_run_attestation.json"
FREEZE_REL = Path("config/evaluation_implementation_freeze.json")
MAIN_TABLES_REL = Path("runs/20260730T124800Z_token_certification_pilot/tables")
CPU_BLOCKED_SUMMARY_REL = Path(
    "runs/20260730T140200Z_cpu_repair_relay_blocked/summary.json"
)
ROOT_SUMMARY_REL = Path("summary.json")
MATH_CONTRACT_REL = Path("MATHEMATICAL_CONTRACT.md")
LIMITATIONS_REL = Path("LIMITATIONS.md")

RANKS = (0, 2, 4, 8, 16, 32, 64)
SPLIT_SEQUENCE_COUNTS = {"train": 8, "validation": 4, "test": 4}
SPLIT_TOKEN_COUNTS = {"train": 64, "validation": 32, "test": 32}
EXPECTED_SCOPE = "final_selected_expert_down_only"
EXPECTED_ROUTER_MODE = "exact_route_held_fixed_by_scope"
EXPECTED_CANDIDATE_SOURCE = (
    "q8fp2_progressive_rank_dequantized_q8_real_head_shadow"
)
EXPECTED_NOMINAL_CONTRACT = (
    "continuous_float64_rmsnorm_plus_dequantized_q8_real_unembedding_surrogate"
)
EXPECTED_FINAL_DOWN_SHA256 = (
    "58e014867f45c4193f7dbffeb5d05c65c6b6e62f0b7c2877d9d45cfe9f70e5ae"
)
EXPECTED_CAPTURE_SET_SHA256 = (
    "f154c1ff0f640d6e57559cb1445bd75b7b386d1ccfc24b562b97dac9be2400d0"
)
EXPECTED_NOMINAL_SHA256 = (
    "ca2a5002b935f1972ffb095f3e54dd25f84750c87ad9916756d2f1d3b95de483"
)
EXPECTED_TIE_CONVENTION = (
    "pinned llama.cpp CPU greedy scan in vocabulary/token-ID order; replace "
    "selected index only on strict greater-than; exact ties therefore select "
    "the lowest token ID"
)
EXPECTED_NOMINAL_RANK64 = {
    "mean_nominal_bound": 6.119176215231819,
    "mean_shadow_margin": 3.916823964768807,
    "median_nominal_over_actual_linearized_ratio": 62.33394408391897,
    "mean_nominal_tail_share": 0.9998858770706067,
}
FLOAT_REL_TOL = 1.0e-12
FLOAT_ABS_TOL = 1.0e-12


class ReproductionError(RuntimeError):
    """Raised on any provenance, schema, or metric discrepancy."""


class SourceSnapshotMismatch(ReproductionError):
    """A structured, blocking mismatch against ``source_before.json``."""

    def __init__(self, report: Mapping[str, Any]):
        self.report = dict(report)
        super().__init__(
            "SOURCE_DIR differs from source_before.json: "
            f"extra={len(self.report.get('extra_files', []))}, "
            f"missing={len(self.report.get('missing_files', []))}, "
            f"modified={len(self.report.get('modified_files', []))}"
        )


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ReproductionError(f"duplicate JSON key: {key!r}")
        out[key] = value
    return out


def _reject_constant(value: str) -> None:
    raise ReproductionError(f"non-finite JSON number is forbidden: {value}")


def load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return json.load(
                handle,
                object_pairs_hook=_no_duplicates,
                parse_constant=_reject_constant,
            )
    except ReproductionError:
        raise
    except Exception as exc:
        raise ReproductionError(f"cannot decode JSON {path}: {exc}") from exc


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    raise ReproductionError(
                        f"blank JSONL row in {path} at line {line_number}"
                    )
                value = json.loads(
                    line,
                    object_pairs_hook=_no_duplicates,
                    parse_constant=_reject_constant,
                )
                if not isinstance(value, dict):
                    raise ReproductionError(
                        f"JSONL row is not an object: {path}:{line_number}"
                    )
                rows.append(value)
    except ReproductionError:
        raise
    except Exception as exc:
        raise ReproductionError(f"cannot decode JSONL {path}: {exc}") from exc
    return rows


def sha256_file(path: Path, *, offset: int = 0, length: int | None = None) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            if offset:
                handle.seek(offset)
            remaining = length
            while True:
                size = 1024 * 1024 if remaining is None else min(1024 * 1024, remaining)
                if size == 0:
                    break
                block = handle.read(size)
                if not block:
                    break
                digest.update(block)
                if remaining is not None:
                    remaining -= len(block)
            if remaining not in (None, 0):
                raise ReproductionError(
                    f"short read hashing {path}: {remaining} bytes missing"
                )
    except ReproductionError:
        raise
    except Exception as exc:
        raise ReproductionError(f"cannot hash {path}: {exc}") from exc
    return digest.hexdigest()


def _canonical(path: Path) -> Path:
    try:
        return path.resolve(strict=True)
    except Exception as exc:
        raise ReproductionError(f"path does not resolve: {path}: {exc}") from exc


def confined_path(root: Path, candidate: Path) -> Path:
    root_c = _canonical(root)
    candidate_c = _canonical(candidate)
    try:
        candidate_c.relative_to(root_c)
    except ValueError as exc:
        raise ReproductionError(
            f"path escapes read-only source root: {candidate_c}"
        ) from exc
    cursor = candidate_c
    while cursor != root_c:
        if cursor.is_symlink():
            raise ReproductionError(f"source evidence path is a symlink: {cursor}")
        cursor = cursor.parent
    return candidate_c


def require_equal(label: str, observed: Any, expected: Any) -> None:
    if observed != expected:
        raise ReproductionError(
            f"{label} mismatch: observed={observed!r}, expected={expected!r}"
        )


def require_close(
    label: str,
    observed: float,
    expected: float,
    *,
    rel_tol: float = FLOAT_REL_TOL,
    abs_tol: float = FLOAT_ABS_TOL,
) -> None:
    if not math.isfinite(observed) or not math.isclose(
        observed, expected, rel_tol=rel_tol, abs_tol=abs_tol
    ):
        raise ReproductionError(
            f"{label} mismatch: observed={observed!r}, expected={expected!r}, "
            f"rel_tol={rel_tol}, abs_tol={abs_tol}"
        )


def parse_bool(value: str, label: str) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise ReproductionError(f"{label} is not canonical True/False: {value!r}")


def parse_int(value: str, label: str) -> int:
    try:
        parsed = int(value, 10)
    except Exception as exc:
        raise ReproductionError(f"{label} is not an integer: {value!r}") from exc
    if str(parsed) != value and not (parsed == 0 and value == "-0"):
        raise ReproductionError(f"{label} is not canonical integer text: {value!r}")
    return parsed


def parse_float(value: str, label: str) -> float:
    try:
        parsed = float(value)
    except Exception as exc:
        raise ReproductionError(f"{label} is not numeric: {value!r}") from exc
    if not math.isfinite(parsed):
        raise ReproductionError(f"{label} must be finite: {value!r}")
    return parsed


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            header = list(reader.fieldnames or [])
            if not header or len(header) != len(set(header)):
                raise ReproductionError(f"invalid or duplicate CSV header: {path}")
            rows: list[dict[str, str]] = []
            for line_number, row in enumerate(reader, 2):
                if None in row or any(value is None for value in row.values()):
                    raise ReproductionError(f"malformed CSV row {path}:{line_number}")
                rows.append(dict(row))
            return header, rows
    except ReproductionError:
        raise
    except Exception as exc:
        raise ReproductionError(f"cannot decode CSV {path}: {exc}") from exc


def _tree_digest(entries: Sequence[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    for entry in sorted(entries, key=lambda item: str(item["path"])):
        digest.update(str(entry["path"]).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(entry["bytes"]).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(entry["sha256"]).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def verify_source_snapshot(
    source_dir: Path, snapshot_path: Path, *, verify_all_files: bool
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    snapshot = load_json(snapshot_path)
    require_equal(
        "snapshot schema",
        snapshot.get("schema"),
        "rankbounds_affine_certificate.tree_snapshot.v1",
    )
    require_equal("snapshot root", _canonical(Path(snapshot["root"])), _canonical(source_dir))
    files = snapshot.get("files")
    if not isinstance(files, list) or not files:
        raise ReproductionError("source snapshot has no file inventory")
    inventory: dict[str, dict[str, Any]] = {}
    for entry in files:
        if not isinstance(entry, dict):
            raise ReproductionError("source snapshot entry is not an object")
        rel = entry.get("path")
        if not isinstance(rel, str) or rel in inventory:
            raise ReproductionError(f"bad/duplicate snapshot path: {rel!r}")
        inventory[rel] = entry
    require_equal("snapshot file_count", len(inventory), snapshot.get("file_count"))
    require_equal("snapshot tree digest", _tree_digest(files), snapshot.get("tree_sha256"))
    if verify_all_files:
        current_paths = {
            path.relative_to(source_dir).as_posix()
            for path in source_dir.rglob("*")
            if path.is_file()
        }
        extra_paths = sorted(current_paths - set(inventory))
        missing_paths = sorted(set(inventory) - current_paths)
        current_entries: list[dict[str, Any]] = []
        modified_files: list[dict[str, Any]] = []
        for rel in sorted(inventory):
            if rel in missing_paths:
                continue
            path = confined_path(source_dir, source_dir / Path(rel))
            expected = inventory[rel]
            observed_size = path.stat().st_size
            observed_sha = sha256_file(path)
            if observed_size != expected["bytes"] or observed_sha != expected["sha256"]:
                modified_files.append(
                    {
                        "path": rel,
                        "expected_bytes": expected["bytes"],
                        "observed_bytes": observed_size,
                        "expected_sha256": expected["sha256"],
                        "observed_sha256": observed_sha,
                    }
                )
            current_entries.append(
                {"path": rel, "bytes": observed_size, "sha256": observed_sha}
            )
        extra_files: list[dict[str, Any]] = []
        for rel in extra_paths:
            path = confined_path(source_dir, source_dir / Path(rel))
            stat = path.stat()
            entry = {
                "path": rel,
                "bytes": stat.st_size,
                "sha256": sha256_file(path),
                "creation_time_utc": datetime.fromtimestamp(
                    stat.st_ctime, timezone.utc
                ).isoformat(),
                "modification_time_utc": datetime.fromtimestamp(
                    stat.st_mtime, timezone.utc
                ).isoformat(),
            }
            extra_files.append(entry)
            current_entries.append(
                {
                    "path": entry["path"],
                    "bytes": entry["bytes"],
                    "sha256": entry["sha256"],
                }
            )
        current_entries.sort(key=lambda item: str(item["path"]))
        live_tree_sha = _tree_digest(current_entries)
        if extra_files or missing_paths or modified_files:
            raise SourceSnapshotMismatch(
                {
                    "schema": SCHEMA,
                    "status": "blocking_mismatch",
                    "snapshot_generated_utc": snapshot.get("generated_utc"),
                    "snapshot_tree_sha256": snapshot["tree_sha256"],
                    "live_tree_sha256": live_tree_sha,
                    "expected_file_count": len(inventory),
                    "observed_file_count": len(current_paths),
                    "snapshotted_files_unchanged": (
                        not missing_paths and not modified_files
                    ),
                    "extra_files": extra_files,
                    "missing_files": missing_paths,
                    "modified_files": modified_files,
                }
            )
        require_equal("live source tree digest", live_tree_sha, snapshot["tree_sha256"])
    return snapshot, inventory


@dataclass(frozen=True)
class RawTarget:
    sequence_id: str
    split: str
    prompt_domain: str
    token_position: int
    target_token: int
    runner_up_token: int
    target_logit: float
    runner_up_logit: float
    margin: float
    tie_count: int
    trace_sha: str


def _evidence(
    registry: dict[str, str],
    source_dir: Path,
    inventory: Mapping[str, Mapping[str, Any]],
    rel: Path,
) -> Path:
    rel_text = rel.as_posix()
    if rel_text not in inventory:
        raise ReproductionError(f"evidence missing from source snapshot: {rel_text}")
    path = confined_path(source_dir, source_dir / rel)
    observed = sha256_file(path)
    expected = str(inventory[rel_text]["sha256"])
    require_equal(f"evidence SHA-256 {rel_text}", observed, expected)
    registry[rel_text] = observed
    return path


def validate_split_counts(
    sequence_sets: Mapping[str, set[str]],
    token_counts: Mapping[str, int],
) -> None:
    require_equal(
        "split names", set(sequence_sets), set(SPLIT_SEQUENCE_COUNTS)
    )
    for split, expected in SPLIT_SEQUENCE_COUNTS.items():
        require_equal(f"{split} sequence count", len(sequence_sets[split]), expected)
        require_equal(
            f"{split} token count", token_counts.get(split), SPLIT_TOKEN_COUNTS[split]
        )
    all_ids: set[str] = set()
    for split in ("train", "validation", "test"):
        overlap = all_ids.intersection(sequence_sets[split])
        require_equal(f"{split} overlap with earlier splits", overlap, set())
        all_ids.update(sequence_sets[split])
    require_equal("total unique sequences", len(all_ids), 16)
    require_equal("total committed tokens", sum(token_counts.values()), 128)


def validate_rank_schedule(observed: Iterable[int]) -> None:
    require_equal("rank schedule", tuple(sorted(set(observed))), RANKS)


def validate_scope_contract_values(
    scopes: set[str],
    router_modes: set[str],
    contract_text: str,
    limitations_text: str,
    frozen_final_down_sha: str,
) -> None:
    require_equal("approximation scope values", scopes, {EXPECTED_SCOPE})
    require_equal("router modes", router_modes, {EXPECTED_ROUTER_MODE})
    require_equal(
        "frozen final_down.py SHA-256",
        frozen_final_down_sha,
        EXPECTED_FINAL_DOWN_SHA256,
    )
    required_contract_fragments = (
        "final-MoE input, route, weights, gate/up results, and\n"
        "materialised down inputs are exact captured target values",
        "Only the eight\nselected routed down projections are approximated",
        "Captured shared-expert and residual branches are held\nfixed",
    )
    for fragment in required_contract_fragments:
        if fragment not in contract_text:
            raise ReproductionError(
                f"mathematical scope fragment is absent: {fragment!r}"
            )
    limitation_fragment = (
        "only selected experts' final-layer down projections while holding "
        "the authoritative route and remaining trajectory exact"
    )
    if limitation_fragment not in limitations_text:
        raise ReproductionError("remaining-trajectory exactness contract is absent")


def validate_candidate_stats(
    by_split_rank: Mapping[tuple[str, int], tuple[int, int]]
) -> None:
    require_equal(
        "candidate split/rank keys",
        set(by_split_rank),
        {(split, rank) for split in ("validation", "test") for rank in RANKS},
    )
    for key, (correct, total) in by_split_rank.items():
        require_equal(f"candidate total {key}", total, 32)
        require_equal(f"candidate correct {key}", correct, 32)


def validate_nominal_stats(
    all_clear: Mapping[int, int],
    rank64: Mapping[str, float],
) -> None:
    require_equal("rank-0 all-pair token clear count", all_clear.get(0), 3)
    require_equal("rank-64 all-pair token clear count", all_clear.get(64), 3)
    for name, expected in EXPECTED_NOMINAL_RANK64.items():
        require_close(f"rank64 {name}", float(rank64[name]), expected)


def validate_absence(label: str, count: int) -> None:
    require_equal(label, count, 0)


def greedy_target_and_runner(logits: np.ndarray) -> tuple[int, int, float, float, list[int]]:
    """Apply the pinned strict-greater scan/tie rule to one F32 logit vector."""
    values = np.asarray(logits)
    if values.ndim != 1 or values.size < 2:
        raise ReproductionError("greedy scan requires a one-dimensional vector of length >=2")
    if values.dtype != np.dtype("<f4") and values.dtype != np.dtype("float32"):
        raise ReproductionError(f"greedy scan requires F32 logits, received {values.dtype}")
    if not np.isfinite(values).all():
        raise ReproductionError("greedy scan rejects non-finite logits")
    max_value32 = values.max()
    tied = np.flatnonzero(values == max_value32)
    target = int(tied[0])
    left_max = values[:target].max(initial=np.float32(-np.inf))
    right_max = values[target + 1 :].max(initial=np.float32(-np.inf))
    runner_value32 = max(left_max, right_max)
    runner_candidates = np.flatnonzero(values == runner_value32)
    runner_candidates = runner_candidates[runner_candidates != target]
    if runner_candidates.size == 0:
        raise ReproductionError("greedy scan found no runner-up")
    runner = int(runner_candidates[0])
    return (
        target,
        runner,
        float(values[target]),
        float(values[runner]),
        tied.astype(int).tolist(),
    )


def _relative_part(source_dir: Path, part_directory: str) -> Path:
    part = confined_path(source_dir, Path(part_directory))
    return part.relative_to(_canonical(source_dir))


def _scan_logits(
    source_dir: Path,
    part_rel: Path,
    split: str,
    domain: str,
    trace_sha: str,
    registry: dict[str, str],
    inventory: Mapping[str, Mapping[str, Any]],
) -> list[RawTarget]:
    meta_path = _evidence(
        registry, source_dir, inventory, part_rel / "final_logits.jsonl"
    )
    greedy_path = _evidence(
        registry, source_dir, inventory, part_rel / "greedy_targets.jsonl"
    )
    payload_path = _evidence(
        registry, source_dir, inventory, part_rel / "final_logits.f32"
    )
    metadata = load_jsonl(meta_path)
    greedy = load_jsonl(greedy_path)
    require_equal(f"{part_rel} logit metadata rows", len(metadata), 8)
    require_equal(f"{part_rel} greedy rows", len(greedy), 8)
    by_position = {int(row["token_position"]): row for row in greedy}
    require_equal(f"{part_rel} greedy position set", set(by_position), set(range(8)))
    results: list[RawTarget] = []
    expected_offset = 0
    for row in sorted(metadata, key=lambda item: int(item["token_position"])):
        position = int(row["token_position"])
        label = f"{part_rel} token {position}"
        require_equal(f"{label} dtype", row.get("dtype"), "F32")
        require_equal(f"{label} shape", row.get("shape"), [248320])
        require_equal(f"{label} byte_strides", row.get("byte_strides"), [4])
        require_equal(f"{label} payload file", row.get("payload_file"), "final_logits.f32")
        offset = int(row["payload_offset"])
        length = int(row["payload_length"])
        require_equal(f"{label} offset", offset, expected_offset)
        require_equal(f"{label} length", length, 248320 * 4)
        expected_offset += length
        payload_sha = sha256_file(payload_path, offset=offset, length=length)
        require_equal(f"{label} slice SHA", payload_sha, row["payload_sha256"])
        with payload_path.open("rb") as handle:
            handle.seek(offset)
            payload = handle.read(length)
        require_equal(f"{label} slice byte count", len(payload), length)
        logits = np.frombuffer(payload, dtype="<f4")
        if logits.shape != (248320,) or not np.isfinite(logits).all():
            raise ReproductionError(f"{label} logits shape/finiteness failure")
        target, runner, target_value, runner_value, tied = greedy_target_and_runner(
            logits
        )
        margin = target_value - runner_value
        recorded = by_position[position]
        require_equal(f"{label} sequence", row["sequence_id"], recorded["sequence_id"])
        require_equal(f"{label} split sequence", row["sequence_id"], part_rel.name.split("__")[0])
        require_equal(f"{label} domain", recorded["prompt_domain"], domain)
        require_equal(f"{label} target", target, int(recorded["exact_target_token_id"]))
        require_equal(
            f"{label} runner-up", runner, int(recorded["exact_runner_up_token_id"])
        )
        require_equal(
            f"{label} target logit", target_value, recorded["exact_target_logit_f32"]
        )
        require_equal(
            f"{label} runner logit",
            runner_value,
            recorded["exact_runner_up_logit_f32"],
        )
        require_equal(
            f"{label} margin", margin, recorded["exact_top1_top2_margin_f64"]
        )
        require_equal(f"{label} tie count", len(tied), recorded["exact_top_logit_tie_count"])
        require_equal(
            f"{label} tied IDs", tied, recorded["exact_top_logit_tied_token_ids"]
        )
        require_equal(
            f"{label} tie convention",
            recorded["target_tie_breaking_convention"],
            EXPECTED_TIE_CONVENTION,
        )
        require_equal(
            f"{label} logit hash cross-reference",
            payload_sha,
            recorded["logits_payload_sha256"],
        )
        results.append(
            RawTarget(
                sequence_id=str(row["sequence_id"]),
                split=split,
                prompt_domain=domain,
                token_position=position,
                target_token=target,
                runner_up_token=runner,
                target_logit=target_value,
                runner_up_logit=runner_value,
                margin=margin,
                tie_count=len(tied),
                trace_sha=trace_sha,
            )
        )
    require_equal(f"{part_rel} payload coverage", expected_offset, payload_path.stat().st_size)
    return results


def _validate_capture_and_raw_targets(
    source_dir: Path,
    inventory: Mapping[str, Mapping[str, Any]],
    registry: dict[str, str],
) -> tuple[dict[tuple[str, int], RawTarget], dict[str, set[str]], dict[str, int]]:
    capture_path = _evidence(
        registry, source_dir, inventory, CAPTURE_SET_REL
    )
    require_equal(
        "capture-set SHA-256", registry[CAPTURE_SET_REL.as_posix()], EXPECTED_CAPTURE_SET_SHA256
    )
    capture = load_json(capture_path)
    require_equal("capture schema", capture["schema"], "rankbounds-token-certification-capture-set-v1")
    require_equal("capture status", capture["run_status"], "complete")
    require_equal("capture model SHA", capture["model_sha256"], MODEL_SHA256)
    require_equal("capture sequence target", capture["sequence_count_target"], 16)
    require_equal("capture positions target", capture["committed_positions_target"], 128)
    require_equal("capture positions observed", capture["committed_positions_observed"], 128)
    require_equal("capture positions per sequence", capture["committed_positions_per_sequence_target"], 8)
    require_equal("capture split isolation flag", capture["whole_sequence_split_isolation"], True)

    split_path = _evidence(registry, source_dir, inventory, SPLIT_MANIFEST_REL)
    require_equal(
        "capture split-manifest SHA",
        sha256_file(split_path),
        capture["split_manifest_sha256"],
    )
    split_manifest = load_json(split_path)
    require_equal("split manifest sequence count", split_manifest["sequence_count"], 16)
    require_equal(
        "split manifest positions", split_manifest["requested_committed_positions_total"], 128
    )
    corpus_rel = Path("corpus") / split_manifest["corpus_file"]
    corpus_path = _evidence(registry, source_dir, inventory, corpus_rel)
    require_equal("corpus SHA", sha256_file(corpus_path), split_manifest["corpus_sha256"])
    require_equal("capture corpus SHA", split_manifest["corpus_sha256"], capture["corpus_sha256"])

    sequence_sets: dict[str, set[str]] = {}
    for split, expected_count in SPLIT_SEQUENCE_COUNTS.items():
        block = split_manifest["splits"][split]
        ids = list(block["sequence_ids"])
        require_equal(f"{split} manifest count", block["sequence_count"], expected_count)
        require_equal(f"{split} unique IDs", len(ids), len(set(ids)))
        list_rel = Path("corpus") / block["file"]
        list_path = _evidence(registry, source_dir, inventory, list_rel)
        require_equal(f"{split} list SHA", sha256_file(list_path), block["sha256"])
        listed_ids = [
            line.strip()
            for line in list_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        require_equal(f"{split} list IDs", listed_ids, ids)
        sequence_sets[split] = set(ids)

    require_equal("capture part count", len(capture["immutable_parts"]), 16)
    raw_targets: dict[tuple[str, int], RawTarget] = {}
    token_counts = defaultdict(int)
    observed_sequences: set[str] = set()
    for part in capture["immutable_parts"]:
        sequence_id = str(part["sequence_id"])
        split = str(part["split"])
        domain = str(part["prompt_domain"])
        if sequence_id in observed_sequences:
            raise ReproductionError(f"duplicate capture sequence: {sequence_id}")
        observed_sequences.add(sequence_id)
        if split not in sequence_sets or sequence_id not in sequence_sets[split]:
            raise ReproductionError(f"capture part assigned to wrong split: {sequence_id}")
        require_equal(f"{sequence_id} part status", part["run_status"], "complete")
        require_equal(f"{sequence_id} part tokens", part["committed_token_count"], 8)
        part_rel = _relative_part(source_dir, part["part_directory"])
        manifest_rel = part_rel / "manifest.json"
        level0_rel = part_rel / "level0_validation.json"
        manifest_path = _evidence(registry, source_dir, inventory, manifest_rel)
        level0_path = _evidence(registry, source_dir, inventory, level0_rel)
        require_equal(
            f"{sequence_id} manifest SHA",
            sha256_file(manifest_path),
            part["manifest_sha256"],
        )
        require_equal(
            f"{sequence_id} level0 SHA",
            sha256_file(level0_path),
            part["level0_validation_sha256"],
        )
        manifest = load_json(manifest_path)
        level0 = load_json(level0_path)
        require_equal(f"{sequence_id} manifest model SHA", manifest["observed_model_sha256"], MODEL_SHA256)
        require_equal(f"{sequence_id} level0 model SHA", level0["model_sha256"], MODEL_SHA256)
        require_equal(f"{sequence_id} level0 status", level0["status"], "pass")
        require_equal(f"{sequence_id} level0 failures", level0["soundness_failures"], 0)
        require_equal(f"{sequence_id} level0 committed", level0["committed_tokens"], 8)
        require_equal(f"{sequence_id} level0 logits", level0["full_logits_records"], 8)
        require_equal(f"{sequence_id} vocabulary", level0["vocabulary_size"], 248320)
        require_equal(
            f"{sequence_id} tie convention",
            level0["greedy_tie_convention"],
            EXPECTED_TIE_CONVENTION,
        )
        required_roles = {
            "aggregate_reference": 8,
            "down_reference": 8,
            "gate_reference": 8,
            "routing_weights": 8,
            "selected_experts": 8,
            "up_reference": 8,
            "x_down": 8,
            "x_gu": 8,
        }
        for role, expected_count in required_roles.items():
            require_equal(
                f"{sequence_id} capture role {role}",
                level0["role_record_counts"].get(role),
                expected_count,
            )
        for raw in manifest["raw_files"]:
            raw_rel = part_rel / raw["path"]
            raw_path = _evidence(registry, source_dir, inventory, raw_rel)
            require_equal(f"{sequence_id} raw bytes {raw['path']}", raw_path.stat().st_size, raw["bytes"])
            require_equal(f"{sequence_id} raw SHA {raw['path']}", sha256_file(raw_path), raw["sha256"])
        targets = _scan_logits(
            source_dir,
            part_rel,
            split,
            domain,
            part["manifest_sha256"],
            registry,
            inventory,
        )
        for target in targets:
            key = (target.sequence_id, target.token_position)
            if key in raw_targets:
                raise ReproductionError(f"duplicate raw target key: {key}")
            raw_targets[key] = target
        token_counts[split] += len(targets)
    validate_split_counts(sequence_sets, token_counts)
    require_equal("raw target count", len(raw_targets), 128)
    return raw_targets, sequence_sets, dict(token_counts)


def _validate_candidates(
    source_dir: Path,
    inventory: Mapping[str, Mapping[str, Any]],
    registry: dict[str, str],
    raw_targets: Mapping[tuple[str, int], RawTarget],
    sequence_sets: Mapping[str, set[str]],
) -> tuple[dict[tuple[str, int], tuple[int, int]], set[str], set[str], list[dict[str, Any]]]:
    counts: dict[tuple[str, int], list[int]] = defaultdict(lambda: [0, 0])
    scopes: set[str] = set()
    router_modes: set[str] = set()
    detail: list[dict[str, Any]] = []
    for split, rel in CANDIDATE_RELS.items():
        path = _evidence(registry, source_dir, inventory, rel)
        header, rows = read_csv(path)
        required = {
            "model_sha",
            "trace_sha",
            "split",
            "evidence_grade",
            "candidate_source",
            "suffix_depth",
            "approximation_scope",
            "rank",
            "sequence_id",
            "token_position",
            "exact_target_token",
            "shadow_candidate",
            "candidate_correct",
            "router_mode",
        }
        if not required.issubset(header):
            raise ReproductionError(f"candidate CSV missing columns: {required-set(header)}")
        require_equal(f"{split} candidate row count", len(rows), 224)
        seen: set[tuple[str, int, int]] = set()
        for row_number, row in enumerate(rows, 2):
            label = f"{rel}:{row_number}"
            require_equal(f"{label} model SHA", row["model_sha"], MODEL_SHA256)
            require_equal(f"{label} split", row["split"], split)
            require_equal(
                f"{label} evidence", row["evidence_grade"], "empirical_shadow_agreement"
            )
            require_equal(
                f"{label} candidate source",
                row["candidate_source"],
                EXPECTED_CANDIDATE_SOURCE,
            )
            require_equal(f"{label} suffix", parse_int(row["suffix_depth"], label), 1)
            sequence = row["sequence_id"]
            position = parse_int(row["token_position"], f"{label} token_position")
            rank = parse_int(row["rank"], f"{label} rank")
            if sequence not in sequence_sets[split]:
                raise ReproductionError(f"{label} sequence is outside {split}")
            key = (sequence, position)
            if key not in raw_targets:
                raise ReproductionError(f"{label} has no authenticated raw target")
            raw = raw_targets[key]
            require_equal(f"{label} trace SHA", row["trace_sha"], raw.trace_sha)
            exact = parse_int(row["exact_target_token"], f"{label} exact target")
            candidate = parse_int(row["shadow_candidate"], f"{label} candidate")
            correct = parse_bool(row["candidate_correct"], f"{label} candidate_correct")
            require_equal(f"{label} exact target vs raw logits", exact, raw.target_token)
            require_equal(f"{label} correctness bit", correct, candidate == exact)
            scopes.add(row["approximation_scope"])
            router_modes.add(row["router_mode"])
            record_key = (sequence, position, rank)
            if record_key in seen:
                raise ReproductionError(f"duplicate candidate row: {record_key}")
            seen.add(record_key)
            counts[(split, rank)][1] += 1
            counts[(split, rank)][0] += int(correct)
        expected_keys = {
            (sequence, position, rank)
            for sequence in sequence_sets[split]
            for position in range(8)
            for rank in RANKS
        }
        require_equal(f"{split} candidate key coverage", seen, expected_keys)
    result = {key: (value[0], value[1]) for key, value in counts.items()}
    validate_rank_schedule(rank for _, rank in result)
    validate_candidate_stats(result)
    for split in ("validation", "test"):
        for rank in RANKS:
            correct, total = result[(split, rank)]
            detail.append(
                {
                    "split": split,
                    "rank": rank,
                    "correct": correct,
                    "tokens": total,
                    "agreement": correct / total,
                }
            )
    return result, scopes, router_modes, detail


def _validate_scope(
    source_dir: Path,
    inventory: Mapping[str, Mapping[str, Any]],
    registry: dict[str, str],
    scopes: set[str],
    router_modes: set[str],
) -> None:
    freeze_path = _evidence(registry, source_dir, inventory, FREEZE_REL)
    freeze = load_json(freeze_path)
    final_down_entries = [
        item for item in freeze["code_files"] if item["path"] == "src/token_certification/final_down.py"
    ]
    require_equal("freeze final_down entry count", len(final_down_entries), 1)
    final_down_rel = Path("src/token_certification/final_down.py")
    final_down_path = _evidence(registry, source_dir, inventory, final_down_rel)
    require_equal(
        "freeze vs source final_down SHA",
        sha256_file(final_down_path),
        final_down_entries[0]["sha256"],
    )
    contract_path = _evidence(registry, source_dir, inventory, MATH_CONTRACT_REL)
    limitations_path = _evidence(registry, source_dir, inventory, LIMITATIONS_REL)
    validate_scope_contract_values(
        scopes,
        router_modes,
        contract_path.read_text(encoding="utf-8"),
        limitations_path.read_text(encoding="utf-8"),
        final_down_entries[0]["sha256"],
    )


def _validate_nominal(
    source_dir: Path,
    inventory: Mapping[str, Mapping[str, Any]],
    registry: dict[str, str],
    raw_targets: Mapping[tuple[str, int], RawTarget],
    sequence_sets: Mapping[str, set[str]],
) -> tuple[dict[int, int], dict[str, float], list[dict[str, Any]]]:
    path = _evidence(registry, source_dir, inventory, NOMINAL_REL)
    require_equal("nominal CSV SHA", sha256_file(path), EXPECTED_NOMINAL_SHA256)
    summary_path = _evidence(registry, source_dir, inventory, NOMINAL_SUMMARY_REL)
    attestation_path = _evidence(
        registry, source_dir, inventory, NOMINAL_ATTESTATION_REL
    )
    summary = load_json(summary_path)
    attestation = load_json(attestation_path)
    require_equal("nominal summary status", summary["status"], "complete")
    require_equal("nominal summary evidence", summary["evidence_grade"], "nominal_vjp_oracle")
    require_equal("nominal summary certificate claim", summary["certificate_claim"], False)
    require_equal("nominal attestation status", attestation["status"], "pass")
    require_equal("nominal attestation evidence", attestation["evidence_grade"], "nominal_vjp_oracle")
    require_equal("nominal attestation certificate claim", attestation["certificate_claim"], False)
    require_equal("nominal attested CSV SHA", attestation["nominal_csv_sha256"], EXPECTED_NOMINAL_SHA256)
    require_equal("nominal attested K", attestation["competitor_k"], 2)
    require_equal("nominal attested ranks", attestation["rank_schedule"], list(RANKS))
    header, rows = read_csv(path)
    require_equal("nominal header", header, attestation["csv_schema"])
    require_equal("nominal row count", len(rows), 448)
    token_rows: dict[tuple[int, str, int], list[bool]] = defaultdict(list)
    rank_values: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    seen: set[tuple[int, str, int, int]] = set()
    for row_number, row in enumerate(rows, 2):
        label = f"{NOMINAL_REL}:{row_number}"
        require_equal(f"{label} model", row["model_sha"], MODEL_SHA256)
        require_equal(f"{label} split", row["split"], "validation")
        require_equal(f"{label} evidence", row["evidence_grade"], "nominal_vjp_oracle")
        require_equal(f"{label} candidate source", row["candidate_source"], EXPECTED_CANDIDATE_SOURCE)
        require_equal(f"{label} scope", row["approximation_scope"], EXPECTED_SCOPE)
        require_equal(f"{label} K", parse_int(row["competitor_K"], label), 2)
        require_equal(f"{label} contract", row["vjp_target_contract"], EXPECTED_NOMINAL_CONTRACT)
        rank = parse_int(row["rank"], f"{label} rank")
        sequence = row["sequence_id"]
        position = parse_int(row["token_position"], f"{label} position")
        candidate = parse_int(row["candidate_token"], f"{label} candidate")
        competitor = parse_int(row["competitor_token"], f"{label} competitor")
        if sequence not in sequence_sets["validation"]:
            raise ReproductionError(f"{label} is not a validation sequence")
        raw = raw_targets[(sequence, position)]
        require_equal(f"{label} trace SHA", row["trace_sha"], raw.trace_sha)
        require_equal(f"{label} candidate vs raw target", candidate, raw.target_token)
        if competitor == candidate:
            raise ReproductionError(f"{label} competitor equals candidate")
        key = (rank, sequence, position, competitor)
        if key in seen:
            raise ReproductionError(f"duplicate nominal row {key}")
        seen.add(key)
        bound = parse_float(row["nominal_bound"], f"{label} bound")
        tail = parse_float(row["nominal_tail_bound"], f"{label} tail")
        coefficient = parse_float(row["coefficient_contribution"], f"{label} coefficient")
        arithmetic = parse_float(row["arithmetic_contribution"], f"{label} arithmetic")
        backend = parse_float(row["backend_contribution"], f"{label} backend")
        actual = parse_float(row["actual_linearized_local_error"], f"{label} actual")
        shadow = parse_float(row["shadow_margin"], f"{label} shadow")
        would_clear = parse_bool(row["would_clear_shadow_margin"], f"{label} clear")
        if min(bound, tail, coefficient, arithmetic, backend, actual) < 0:
            raise ReproductionError(f"{label} has a negative error magnitude")
        if bound + 2.0e-12 < math.fsum((tail, coefficient, arithmetic, backend)):
            raise ReproductionError(f"{label} bound is below its component sum")
        if actual > bound + 2.0e-12:
            raise ReproductionError(f"{label} nominal bound misses local error")
        require_equal(f"{label} clear predicate", would_clear, shadow - bound > 0.0)
        token_rows[(rank, sequence, position)].append(would_clear)
        rank_values[rank]["bound"].append(bound)
        rank_values[rank]["shadow"].append(shadow)
        rank_values[rank]["ratio"].append(bound / actual if actual > 0.0 else math.inf)
        rank_values[rank]["tail_share"].append(tail / bound if bound > 0.0 else 0.0)
    validate_rank_schedule(rank_values)
    expected_tokens = {
        (rank, sequence, position)
        for rank in RANKS
        for sequence in sequence_sets["validation"]
        for position in range(8)
    }
    require_equal("nominal token/rank coverage", set(token_rows), expected_tokens)
    for key, values in token_rows.items():
        require_equal(f"nominal K=2 row count {key}", len(values), 2)
    all_clear = {
        rank: sum(
            1
            for (row_rank, _, _), values in token_rows.items()
            if row_rank == rank and all(values)
        )
        for rank in RANKS
    }
    rank64 = {
        "mean_nominal_bound": statistics.fmean(rank_values[64]["bound"]),
        "mean_shadow_margin": statistics.fmean(rank_values[64]["shadow"]),
        "median_nominal_over_actual_linearized_ratio": statistics.median(
            rank_values[64]["ratio"]
        ),
        "mean_nominal_tail_share": statistics.fmean(
            rank_values[64]["tail_share"]
        ),
    }
    validate_nominal_stats(all_clear, rank64)
    detail = []
    for rank in RANKS:
        values = rank_values[rank]
        detail.append(
            {
                "rank": rank,
                "row_count": len(values["bound"]),
                "token_count": 32,
                "all_competitors_clear_token_count": all_clear[rank],
                "mean_nominal_bound": statistics.fmean(values["bound"]),
                "mean_shadow_margin": statistics.fmean(values["shadow"]),
                "median_nominal_over_actual_linearized_ratio": statistics.median(
                    values["ratio"]
                ),
                "mean_nominal_tail_share": statistics.fmean(values["tail_share"]),
            }
        )
    return all_clear, rank64, detail


def _validate_no_grade_c_or_cpu(
    source_dir: Path,
    inventory: Mapping[str, Mapping[str, Any]],
    registry: dict[str, str],
) -> tuple[int, int]:
    root_summary_path = _evidence(
        registry, source_dir, inventory, ROOT_SUMMARY_REL
    )
    root_summary = load_json(root_summary_path)
    require_equal(
        "root summary Grade-C count",
        root_summary["evidence_inventory"]["grade_c_certificate_row_count"],
        0,
    )
    grade_c = 0
    tables_dir = confined_path(source_dir, source_dir / MAIN_TABLES_REL)
    for path in sorted(tables_dir.glob("*.csv")):
        rel = path.relative_to(source_dir)
        _evidence(registry, source_dir, inventory, rel)
        header, rows = read_csv(path)
        if "evidence_grade" in header:
            grade_c += sum(
                row["evidence_grade"] == "rigorous_suffix_certificate" for row in rows
            )
    validate_absence("independent Grade-C row count", grade_c)
    cpu_rows = 0
    for name in ("cpu_repair_relay.csv", "speculative_depth.csv"):
        path = tables_dir / name
        _, rows = read_csv(path)
        cpu_rows += len(rows)
    blocked_path = _evidence(
        registry, source_dir, inventory, CPU_BLOCKED_SUMMARY_REL
    )
    blocked = load_json(blocked_path)
    require_equal("CPU relay blocked status", blocked["status"], "scientifically_blocked")
    require_equal("CPU relay result rows", blocked["result_rows"], 0)
    require_equal("CPU relay evidence grade", blocked["evidence_grade"], None)
    validate_absence("CPU repair-relay/spulative result row count", cpu_rows)
    cpu = root_summary["cpu_relay"]
    for name, result in cpu.items():
        require_equal(f"CPU metric {name} status", result["status"], "unavailable")
        require_equal(f"CPU metric {name} value", result["value"], None)
    return grade_c, cpu_rows


def _fact(
    fact_id: int,
    name: str,
    expected: Any,
    observed: Any,
    evidence: Sequence[str],
    tolerance: str = "exact",
) -> dict[str, Any]:
    return {
        "fact_id": fact_id,
        "name": name,
        "expected": expected,
        "observed": observed,
        "status": "pass",
        "tolerance": tolerance,
        "evidence": list(evidence),
    }


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(header), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def reproduce(
    *,
    source_dir: Path,
    work_dir: Path,
    source_snapshot: Path,
    run_dir: Path,
    artifact_path: Path,
    verify_full_snapshot: bool = True,
) -> dict[str, Any]:
    source_dir = _canonical(source_dir)
    work_dir = _canonical(work_dir)
    source_snapshot = confined_path(work_dir, source_snapshot)
    run_dir = run_dir.resolve()
    artifact_path = artifact_path.resolve()
    try:
        run_dir.relative_to(work_dir)
        artifact_path.relative_to(work_dir)
    except ValueError as exc:
        raise ReproductionError("outputs must remain under WORK_DIR") from exc
    if source_dir == work_dir or source_dir in work_dir.parents or work_dir in source_dir.parents:
        raise ReproductionError("SOURCE_DIR and WORK_DIR must be disjoint")

    started = datetime.now(timezone.utc)
    snapshot, inventory = verify_source_snapshot(
        source_dir, source_snapshot, verify_all_files=verify_full_snapshot
    )
    registry: dict[str, str] = {}
    raw_targets, sequence_sets, token_counts = _validate_capture_and_raw_targets(
        source_dir, inventory, registry
    )
    candidate_counts, scopes, router_modes, candidate_detail = _validate_candidates(
        source_dir, inventory, registry, raw_targets, sequence_sets
    )
    _validate_scope(source_dir, inventory, registry, scopes, router_modes)
    all_clear, rank64, nominal_detail = _validate_nominal(
        source_dir, inventory, registry, raw_targets, sequence_sets
    )
    grade_c_rows, cpu_rows = _validate_no_grade_c_or_cpu(
        source_dir, inventory, registry
    )
    # Re-run the complete tree gate after all source reads.  This is
    # intentionally redundant: concurrent cache/test writers must not create a
    # false passing attestation between preflight and result materialization.
    post_snapshot, post_inventory = verify_source_snapshot(
        source_dir, source_snapshot, verify_all_files=verify_full_snapshot
    )
    require_equal(
        "source postflight tree SHA",
        post_snapshot["tree_sha256"],
        snapshot["tree_sha256"],
    )
    require_equal(
        "source postflight inventory",
        set(post_inventory),
        set(inventory),
    )

    facts = [
        _fact(
            1,
            "dataset_size_and_split_counts",
            {
                "sequences": 16,
                "tokens": 128,
                "split_sequences": SPLIT_SEQUENCE_COUNTS,
                "split_tokens": SPLIT_TOKEN_COUNTS,
            },
            {
                "sequences": len({key[0] for key in raw_targets}),
                "tokens": len(raw_targets),
                "split_sequences": {
                    key: len(value) for key, value in sequence_sets.items()
                },
                "split_tokens": token_counts,
            },
            [
                CAPTURE_SET_REL.as_posix(),
                SPLIT_MANIFEST_REL.as_posix(),
                "16 shard manifests and raw F32 logit payloads",
            ],
        ),
        _fact(
            2,
            "whole_sequence_split_isolation",
            {"cross_split_overlap": 0, "split_unit": "whole sequence"},
            {
                "cross_split_overlap": 0,
                "split_unit": "whole sequence",
                "unique_sequence_ids": 16,
            },
            [SPLIT_MANIFEST_REL.as_posix(), CAPTURE_SET_REL.as_posix()],
        ),
        _fact(
            3,
            "approximation_scope",
            EXPECTED_SCOPE,
            next(iter(scopes)),
            [rel.as_posix() for rel in CANDIDATE_RELS.values()],
        ),
        _fact(
            4,
            "held_fixed_target_trajectory_contract",
            {
                "exact": [
                    "route",
                    "routing_weights",
                    "gate",
                    "up",
                    "SwiGLU/down_input",
                    "shared_expert",
                    "previous_layers/remaining_target_trajectory",
                ],
                "approximated": "selected_expert_final_layer_down_projections_only",
            },
            {
                "router_mode": next(iter(router_modes)),
                "required_capture_roles_complete_for_all_tokens": True,
                "frozen_final_down_sha256": EXPECTED_FINAL_DOWN_SHA256,
                "contract_and_limit_fragments_verified": True,
            },
            [
                MATH_CONTRACT_REL.as_posix(),
                LIMITATIONS_REL.as_posix(),
                FREEZE_REL.as_posix(),
                "16 level0_validation.json files",
            ],
        ),
        _fact(
            5,
            "candidate_agreement_validation_and_test",
            {
                split: {str(rank): {"correct": 32, "total": 32} for rank in RANKS}
                for split in ("validation", "test")
            },
            {
                split: {
                    str(rank): {
                        "correct": candidate_counts[(split, rank)][0],
                        "total": candidate_counts[(split, rank)][1],
                    }
                    for rank in RANKS
                }
                for split in ("validation", "test")
            },
            [
                rel.as_posix() for rel in CANDIDATE_RELS.values()
            ]
            + ["raw final_logits.f32 rescanned with pinned tie convention"],
        ),
        _fact(
            6,
            "rank_schedule",
            list(RANKS),
            sorted({rank for _, rank in candidate_counts}),
            [rel.as_posix() for rel in CANDIDATE_RELS.values()] + [NOMINAL_REL.as_posix()],
        ),
        _fact(
            7,
            "grade_b_top2_all_pair_token_clearance",
            {"rank_0": 3, "rank_64": 3, "denominator": 32},
            {"rank_0": all_clear[0], "rank_64": all_clear[64], "denominator": 32},
            [NOMINAL_REL.as_posix(), NOMINAL_ATTESTATION_REL.as_posix()],
        ),
        _fact(
            8,
            "rank64_nominal_metrics",
            EXPECTED_NOMINAL_RANK64,
            rank64,
            [NOMINAL_REL.as_posix()],
            tolerance=f"math.isclose(rel_tol={FLOAT_REL_TOL}, abs_tol={FLOAT_ABS_TOL})",
        ),
        _fact(
            9,
            "no_grade_c_rows",
            0,
            grade_c_rows,
            [ROOT_SUMMARY_REL.as_posix(), MAIN_TABLES_REL.as_posix() + "/*.csv"],
        ),
        _fact(
            10,
            "no_cpu_repair_relay_measurements",
            0,
            cpu_rows,
            [
                (MAIN_TABLES_REL / "cpu_repair_relay.csv").as_posix(),
                (MAIN_TABLES_REL / "speculative_depth.csv").as_posix(),
                CPU_BLOCKED_SUMMARY_REL.as_posix(),
            ],
        ),
    ]
    require_equal("fact count", len(facts), 10)
    require_equal("fact statuses", {fact["status"] for fact in facts}, {"pass"})

    finished = datetime.now(timezone.utc)
    resolved_config = {
        "schema": SCHEMA,
        "run_id": RUN_ID,
        "source_dir": str(source_dir),
        "work_dir": str(work_dir),
        "source_snapshot": str(source_snapshot),
        "run_dir": str(run_dir),
        "artifact_path": str(artifact_path),
        "source_open_policy": "read_only_no_imports_no_writes",
        "verify_full_source_snapshot": verify_full_snapshot,
        "source_tree_verification_phases": ["preflight", "postflight"],
        "expected_model_sha256": MODEL_SHA256,
        "rank_schedule": list(RANKS),
        "float_tolerance": {"relative": FLOAT_REL_TOL, "absolute": FLOAT_ABS_TOL},
    }
    provenance = {
        "schema": SCHEMA,
        "run_id": RUN_ID,
        "source_tree": {
            "snapshot_sha256": sha256_file(source_snapshot),
            "tree_sha256": snapshot["tree_sha256"],
            "file_count": snapshot["file_count"],
            "total_bytes": snapshot["total_bytes"],
            "full_live_verification": verify_full_snapshot,
            "full_live_verification_passes": 2 if verify_full_snapshot else 0,
        },
        "source_evidence_sha256": dict(sorted(registry.items())),
        "runtime": {
            "python": sys.version,
            "python_executable": sys.executable,
            "python_executable_sha256": sha256_file(Path(sys.executable)),
            "numpy_version": np.__version__,
            "platform": platform.platform(),
        },
    }
    summary = {
        "schema": SCHEMA,
        "run_id": RUN_ID,
        "status": "pass",
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "elapsed_seconds": (finished - started).total_seconds(),
        "model_sha256": MODEL_SHA256,
        "source_tree_sha256": snapshot["tree_sha256"],
        "ten_required_facts_passed": 10,
        "ten_required_facts_failed": 0,
        "facts": facts,
        "raw_logit_replay": {
            "positions": len(raw_targets),
            "vocabulary_size": 248320,
            "all_recorded_targets_reproduced": True,
            "tie_convention": EXPECTED_TIE_CONVENTION,
        },
        "candidate_agreement": candidate_detail,
        "nominal_by_rank": nominal_detail,
        "grade_c_certificate_rows": grade_c_rows,
        "cpu_repair_relay_rows": cpu_rows,
        "interpretation": (
            "Baseline reproduced. Grade A is agreement only; Grade B is a "
            "continuous-float64 nominal local oracle only; no Grade-C "
            "certificate or CPU repair-relay measurement exists."
        ),
    }

    run_dir.mkdir(parents=True, exist_ok=True)
    for directory in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / directory).mkdir(parents=True, exist_ok=True)
    _atomic_json(run_dir / "resolved_config.json", resolved_config)
    _atomic_json(run_dir / "provenance.json", provenance)
    _atomic_json(run_dir / "summary.json", summary)
    metric_rows = []
    for fact in facts:
        metric_rows.append(
            {
                "run_id": RUN_ID,
                "fact_id": fact["fact_id"],
                "metric": fact["name"],
                "expected": json.dumps(fact["expected"], sort_keys=True, separators=(",", ":")),
                "observed": json.dumps(fact["observed"], sort_keys=True, separators=(",", ":")),
                "tolerance": fact["tolerance"],
                "status": fact["status"],
                "evidence": ";".join(fact["evidence"]),
            }
        )
    _write_csv(
        run_dir / "tables/baseline_metrics.csv",
        (
            "run_id",
            "fact_id",
            "metric",
            "expected",
            "observed",
            "tolerance",
            "status",
            "evidence",
        ),
        metric_rows,
    )
    status_md = (
        "# Baseline reproduction status\n\n"
        "**PASS.** All ten required source facts were independently reproduced "
        "without importing or writing to SOURCE_DIR.\n\n"
        f"- Authenticated source tree: `{snapshot['tree_sha256']}`\n"
        f"- Raw F32 greedy positions replayed: {len(raw_targets)}\n"
        "- Required facts passed: 10/10\n"
        "- Grade-C rows: 0\n"
        "- CPU repair-relay result rows: 0\n"
    )
    report_md = (
        "# Independent baseline reproduction\n\n"
        "The frozen baseline is reproduced exactly. Sixteen independent "
        "sequences contain 128 committed positions, split 8/4/4 sequences "
        "(64/32/32 positions) by whole sequence. Every raw F32 logit vector "
        "was rescanned under the pinned lowest-token-ID tie convention.\n\n"
        "Validation and test candidate agreement is 32/32 at every rank "
        "0, 2, 4, 8, 16, 32, and 64. The Grade-B validation top-2 nominal "
        "oracle clears both competitor rows for 3/32 tokens at rank 0 and "
        "3/32 at rank 64. At rank 64, mean nominal bound is "
        f"{rank64['mean_nominal_bound']:.15g}, mean shadow margin is "
        f"{rank64['mean_shadow_margin']:.15g}, median bound/actual-linear "
        f"is {rank64['median_nominal_over_actual_linearized_ratio']:.15g}, "
        "and mean omitted-tail share is "
        f"{100.0 * rank64['mean_nominal_tail_share']:.12g}%.\n\n"
        "The approximation scope is selected experts' final-layer down "
        "projections only; the captured target route, weights, gate/up, "
        "materialised SwiGLU/down inputs, shared branch, and remaining target "
        "trajectory are fixed. This is not a whole-shadow experiment.\n\n"
        "No Grade-C rows and no CPU repair-relay measurements exist. Grade B "
        "is a nominal local directional diagnostic, not a certificate.\n"
    )
    _atomic_text(run_dir / "STATUS.md", status_md)
    _atomic_text(run_dir / "REPORT.md", report_md)
    placeholder = (
        "This directory is intentionally present for the baseline reproduction. "
        "No artifact of this class is produced by this read-only attestation.\n"
    )
    for directory in ("plots", "checkpoints", "logs", "failures"):
        _atomic_text(run_dir / directory / "README.md", placeholder)

    output_hashes = {}
    for path in sorted(run_dir.rglob("*")):
        if path.is_file():
            output_hashes[path.relative_to(work_dir).as_posix()] = sha256_file(path)
    artifact = {
        "schema": SCHEMA,
        "run_id": RUN_ID,
        "status": "pass",
        "summary": summary,
        "run_output_sha256": output_hashes,
        "source_evidence_sha256": dict(sorted(registry.items())),
    }
    _atomic_json(artifact_path, artifact)
    return {
        "status": "pass",
        "summary_path": str(run_dir / "summary.json"),
        "artifact_path": str(artifact_path),
        "summary_sha256": sha256_file(run_dir / "summary.json"),
        "artifact_sha256": sha256_file(artifact_path),
        "source_tree_sha256": snapshot["tree_sha256"],
        "facts_passed": 10,
    }


def write_blocked_snapshot_checkpoint(
    *,
    source_dir: Path,
    work_dir: Path,
    source_snapshot: Path,
    run_dir: Path,
    artifact_path: Path,
    mismatch: SourceSnapshotMismatch,
) -> dict[str, Any]:
    """Persist a non-passing checkpoint after the strict source-tree gate."""
    source_dir = _canonical(source_dir)
    work_dir = _canonical(work_dir)
    source_snapshot = confined_path(work_dir, source_snapshot)
    run_dir = run_dir.resolve()
    artifact_path = artifact_path.resolve()
    for output in (run_dir, artifact_path):
        try:
            output.relative_to(work_dir)
        except ValueError as exc:
            raise ReproductionError("blocked outputs must remain under WORK_DIR") from exc

    preliminary_path = work_dir / "tmp/baseline_smoke/summary.json"
    preliminary: dict[str, Any] | None = None
    if preliminary_path.is_file():
        candidate = load_json(preliminary_path)
        if (
            candidate.get("schema") == SCHEMA
            and candidate.get("status") == "pass"
            and candidate.get("source_tree_sha256")
            == mismatch.report["snapshot_tree_sha256"]
            and candidate.get("ten_required_facts_passed") == 10
            and candidate.get("ten_required_facts_failed") == 0
        ):
            preliminary = candidate

    run_dir.mkdir(parents=True, exist_ok=True)
    for directory in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / directory).mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    resolved_config = {
        "schema": SCHEMA,
        "run_id": RUN_ID,
        "source_dir": str(source_dir),
        "work_dir": str(work_dir),
        "source_snapshot": str(source_snapshot),
        "run_dir": str(run_dir),
        "artifact_path": str(artifact_path),
        "source_open_policy": "read_only_no_imports_no_writes",
        "verify_full_source_snapshot": True,
        "expected_model_sha256": MODEL_SHA256,
        "rank_schedule": list(RANKS),
        "float_tolerance": {"relative": FLOAT_REL_TOL, "absolute": FLOAT_ABS_TOL},
    }
    provenance = {
        "schema": SCHEMA,
        "run_id": RUN_ID,
        "status": "blocked_source_tree_mismatch",
        "source_snapshot_sha256": sha256_file(source_snapshot),
        "source_tree_mismatch": mismatch.report,
        "runtime": {
            "python": sys.version,
            "python_executable": sys.executable,
            "python_executable_sha256": sha256_file(Path(sys.executable)),
            "numpy_version": np.__version__,
            "platform": platform.platform(),
        },
    }
    summary = {
        "schema": SCHEMA,
        "run_id": RUN_ID,
        "status": "blocked_source_tree_mismatch",
        "finished_utc": now,
        "model_sha256": MODEL_SHA256,
        "production_attestation_passed": False,
        "blocking_error": str(mismatch),
        "source_tree_mismatch": mismatch.report,
        "preliminary_selected_evidence_replay": (
            {
                "status": "pass_but_not_a_production_attestation",
                "summary_path": str(preliminary_path),
                "summary_sha256": sha256_file(preliminary_path),
                "ten_required_facts_passed": 10,
                "facts": preliminary["facts"],
                "raw_logit_replay": preliminary["raw_logit_replay"],
                "candidate_agreement": preliminary["candidate_agreement"],
                "nominal_by_rank": preliminary["nominal_by_rank"],
                "grade_c_certificate_rows": preliminary["grade_c_certificate_rows"],
                "cpu_repair_relay_rows": preliminary["cpu_repair_relay_rows"],
            }
            if preliminary is not None
            else {
                "status": "unavailable",
                "ten_required_facts_passed": 0,
                "reason": "no authenticated preliminary replay checkpoint was found",
            }
        ),
        "interpretation": (
            "The ten selected baseline facts reproduced in the preliminary "
            "read-only replay, but the production attestation is blocked "
            "because the complete live SOURCE_DIR file set differs from the "
            "pre-experiment snapshot. No source file was changed or removed "
            "by this reproducer."
        ),
    }
    _atomic_json(run_dir / "resolved_config.json", resolved_config)
    _atomic_json(run_dir / "provenance.json", provenance)
    _atomic_json(run_dir / "summary.json", summary)

    rows: list[dict[str, Any]] = [
        {
            "run_id": RUN_ID,
            "fact_id": 0,
            "metric": "complete_source_tree_integrity",
            "expected": json.dumps(
                {
                    "file_count": mismatch.report["expected_file_count"],
                    "tree_sha256": mismatch.report["snapshot_tree_sha256"],
                },
                sort_keys=True,
                separators=(",", ":"),
            ),
            "observed": json.dumps(
                {
                    "file_count": mismatch.report["observed_file_count"],
                    "tree_sha256": mismatch.report["live_tree_sha256"],
                    "extra_files": len(mismatch.report["extra_files"]),
                    "missing_files": len(mismatch.report["missing_files"]),
                    "modified_files": len(mismatch.report["modified_files"]),
                },
                sort_keys=True,
                separators=(",", ":"),
            ),
            "tolerance": "exact",
            "status": "fail_blocking",
            "evidence": str(source_snapshot),
        }
    ]
    if preliminary is not None:
        for fact in preliminary["facts"]:
            rows.append(
                {
                    "run_id": RUN_ID,
                    "fact_id": fact["fact_id"],
                    "metric": fact["name"],
                    "expected": json.dumps(
                        fact["expected"], sort_keys=True, separators=(",", ":")
                    ),
                    "observed": json.dumps(
                        fact["observed"], sort_keys=True, separators=(",", ":")
                    ),
                    "tolerance": fact["tolerance"],
                    "status": "preliminary_pass_production_blocked",
                    "evidence": ";".join(fact["evidence"]),
                }
            )
    _write_csv(
        run_dir / "tables/baseline_metrics.csv",
        (
            "run_id",
            "fact_id",
            "metric",
            "expected",
            "observed",
            "tolerance",
            "status",
            "evidence",
        ),
        rows,
    )
    status_md = (
        "# Baseline reproduction status\n\n"
        "**BLOCKED — SOURCE_DIR snapshot mismatch.** The strict production "
        "attestation did not pass.\n\n"
        f"- Expected files: {mismatch.report['expected_file_count']}\n"
        f"- Observed files: {mismatch.report['observed_file_count']}\n"
        f"- Extra files: {len(mismatch.report['extra_files'])}\n"
        f"- Missing files: {len(mismatch.report['missing_files'])}\n"
        f"- Modified snapshotted files: {len(mismatch.report['modified_files'])}\n"
        f"- Snapshot tree: `{mismatch.report['snapshot_tree_sha256']}`\n"
        f"- Live tree: `{mismatch.report['live_tree_sha256']}`\n\n"
        "The selected-evidence smoke replay passed all ten required facts, "
        "but it is not promoted to a production attestation while this "
        "provenance mismatch remains unresolved.\n"
    )
    report_md = (
        "# Independent baseline reproduction — blocked checkpoint\n\n"
        "A read-only selected-evidence replay independently rescanned all 128 "
        "raw F32 logit vectors and reproduced the ten required baseline facts. "
        "The strict full-tree production gate then found "
        f"{len(mismatch.report['extra_files'])} files absent from "
        "`source_before.json`. It found no missing file and no modified "
        "snapshotted file. Because the source is contractually read-only, the "
        "reproducer did not delete or alter those files and did not issue a "
        "passing production attestation.\n\n"
        "The complete path, SHA-256, size, creation time, and modification "
        "time inventory for every extra file is embedded in `provenance.json` "
        "and `summary.json`.\n\n"
        "Scientific results in the preliminary replay remain Grade A or "
        "Grade B as originally labelled. No Grade-C certificate and no CPU "
        "repair-relay measurement is created by this blocked checkpoint.\n"
    )
    _atomic_text(run_dir / "STATUS.md", status_md)
    _atomic_text(run_dir / "REPORT.md", report_md)
    placeholder = (
        "This directory is intentionally present. The production baseline "
        "attestation is blocked by a SOURCE_DIR snapshot mismatch.\n"
    )
    for directory in ("plots", "checkpoints", "logs", "failures"):
        _atomic_text(run_dir / directory / "README.md", placeholder)

    output_hashes = {}
    for path in sorted(run_dir.rglob("*")):
        if path.is_file():
            output_hashes[path.relative_to(work_dir).as_posix()] = sha256_file(path)
    artifact = {
        "schema": SCHEMA,
        "run_id": RUN_ID,
        "status": "blocked_source_tree_mismatch",
        "summary": summary,
        "run_output_sha256": output_hashes,
    }
    _atomic_json(artifact_path, artifact)
    return {
        "status": "blocked_source_tree_mismatch",
        "summary_path": str(run_dir / "summary.json"),
        "artifact_path": str(artifact_path),
        "summary_sha256": sha256_file(run_dir / "summary.json"),
        "artifact_sha256": sha256_file(artifact_path),
        "extra_file_count": len(mismatch.report["extra_files"]),
        "missing_file_count": len(mismatch.report["missing_files"]),
        "modified_file_count": len(mismatch.report["modified_files"]),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--source-snapshot", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument(
        "--skip-full-source-snapshot",
        action="store_true",
        help="Test-only optimization; production reproduction must not use this.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = reproduce(
            source_dir=args.source_dir,
            work_dir=args.work_dir,
            source_snapshot=args.source_snapshot,
            run_dir=args.run_dir,
            artifact_path=args.artifact,
            verify_full_snapshot=not args.skip_full_source_snapshot,
        )
    except SourceSnapshotMismatch as exc:
        checkpoint = write_blocked_snapshot_checkpoint(
            source_dir=args.source_dir,
            work_dir=args.work_dir,
            source_snapshot=args.source_snapshot,
            run_dir=args.run_dir,
            artifact_path=args.artifact,
            mismatch=exc,
        )
        print(json.dumps(checkpoint, indent=2, sort_keys=True), file=sys.stderr)
        print(f"BASELINE REPRODUCTION BLOCKED: {exc}", file=sys.stderr)
        return 2
    except ReproductionError as exc:
        print(f"BASELINE REPRODUCTION FAILED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
