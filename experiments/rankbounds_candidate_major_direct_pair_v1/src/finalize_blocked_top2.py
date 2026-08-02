"""Finalize a deliberately stopped top-two run without inventing results.

This utility is only for the fail-closed resource stop observed after the
rank-two complete-vocabulary screen.  It authenticates the final scan
checkpoint and one fully materialized expert directory, then records a lower
bound on the survivor-specific D4 traffic.  It never issues a certificate and
never reads target/audit data.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence


SOURCE_COMMIT = "013917e61d733e1a2dbfd2603b1314a10a47d8a0"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
V = 248_320
PAGE_BYTES = 4096
ROUTES = 8
COMPLETE_REPAIR_BYTES = 8_912_896
GRADE_B_BLOCKED = "GRADE_B_incomplete_geometry_blocked_before_containment_audit"


class BlockedTopTwoError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise BlockedTopTwoError(f"JSON root is not an object: {path}")
    return value


def write_json(path: Path, value: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(value), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return sha256_file(path)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    values = [dict(row) for row in rows]
    fields: list[str] = []
    for row in values:
        for field in row:
            if field not in fields:
                fields.append(field)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(values)
    os.replace(temporary, path)
    return sha256_file(path)


def iter_files(root: Path):
    for directory, _, names in os.walk(root):
        base = Path(directory)
        for name in names:
            yield base / name


def run(
    work_dir: Path,
    *,
    sequence: str,
    position: int,
    expert: int,
    candidate: int,
) -> dict[str, Any]:
    work = Path(work_dir).resolve()
    run_dir = work / "runs" / "multi_candidate"
    if (run_dir / "checkpoints" / "run_complete.json").exists():
        raise BlockedTopTwoError("refusing to replace a completed top-two run")
    resolved_path = run_dir / "resolved_config.json"
    scan_path = run_dir / "checkpoints" / "rank2_scan_progress.json"
    resolved = load_json(resolved_path)
    scan = load_json(scan_path)
    if (
        resolved.get("schema") != "rankbounds-candidate-major-top-two-config-v1"
        or resolved.get("source_commit") != SOURCE_COMMIT
        or resolved.get("model_sha256") != MODEL_SHA
        or resolved.get("test_opened") is not False
    ):
        raise BlockedTopTwoError("rank-two resolved config identity differs")
    if (
        scan.get("stage") != "rank2_width512_complete_vocabulary_scan"
        or int(scan.get("chunk_index", -1)) != int(scan.get("chunk_total", 0)) - 1
        or int(scan.get("vocabulary_start", -1)) != 245_760
        or int(scan.get("vocabulary_stop", -1)) != V
        or scan.get("test_opened") is not False
    ):
        raise BlockedTopTwoError("rank-two final scan checkpoint is incomplete")

    token_dir = (
        work
        / "databases"
        / "multi_candidate"
        / "direct_D"
        / f"{sequence}_position_{position:02d}"
    )
    expert_dir = token_dir / f"expert_{expert:03d}" / "D"
    if not expert_dir.is_dir():
        raise BlockedTopTwoError("completed expert directory is missing")
    sibling_experts = sorted(path.name for path in token_dir.glob("expert_*") if path.is_dir())
    if len(sibling_experts) < 2:
        raise BlockedTopTwoError(
            "cannot prove the selected expert directory completed before the interrupted next expert"
        )
    pattern = re.compile(
        rf"candidate_{candidate:06d}_competitor_([0-9]{{6}})\.dual\Z"
    )
    competitors: list[int] = []
    byte_count = 0
    for path in expert_dir.iterdir():
        if not path.is_file():
            continue
        match = pattern.fullmatch(path.name)
        if match is None:
            raise BlockedTopTwoError(f"unexpected file in completed expert directory: {path.name}")
        competitor = int(match.group(1))
        if competitor == candidate or not 0 <= competitor < V:
            raise BlockedTopTwoError("invalid competitor identity in direct-D record")
        competitors.append(competitor)
        byte_count += path.stat().st_size
    competitors.sort()
    if not competitors or len(competitors) != len(set(competitors)):
        raise BlockedTopTwoError("completed expert survivor identities are empty or duplicate")

    survivors = len(competitors)
    minimum_d4_pages = survivors * ROUTES
    minimum_d4_page_bytes = minimum_d4_pages * PAGE_BYTES
    partial_files = 0
    partial_bytes = 0
    for path in iter_files(work / "databases" / "multi_candidate" / "direct_D"):
        partial_files += 1
        partial_bytes += path.stat().st_size
    competitor_manifest = canonical_sha(competitors)
    common = {
        "run_id": "multi_candidate",
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "trace_sha": "not_available_without_reopening_deployment_loader",
        "split": "validation",
        "sequence": sequence,
        "token_position": position,
        "candidate": candidate,
        "competitor": "all_rank2_survivors",
        "expert": expert,
        # This scan used only deployable inputs, but the survivor cascade and
        # post-hoc containment audit did not finish.  It is therefore a
        # measured blocked diagnostic, not Grade-B2 certificate evidence.
        "evidence_grade": GRADE_B_BLOCKED,
        "bound_family": "rank2_width512_complete_screen_resource_stop",
        "block_width": 512,
        "norm_encoding": "float32_upward",
        "direct_D_stage": "D0_only_no_rank2_certificate",
        "correction_count": 0,
        "complete_vocabulary_status": "complete_0_through_248319_exactly_once",
        "containment_status": "not_available_posthoc_audit_not_reached",
        "test_opened": False,
    }
    multi_rows = [
        {
            **common,
            "status": "blocked_before_rank2_cascade_completion",
            "rank2_scan_complete": True,
            "rank2_survivors": survivors,
            "candidate_proof_attempted": True,
            "candidate_certified": False,
            "certificate_issued": False,
            "false_certificate": "not_applicable_no_certificate_issued",
            "top_two_recovery": "not_available",
        }
    ]
    traffic_rows = [
        {
            **common,
            "status": "lower_bound_from_one_exact_completed_survivor_set",
            "survivors": survivors,
            "minimum_D4_pages_4k": minimum_d4_pages,
            "minimum_D4_page_bytes": minimum_d4_page_bytes,
            "complete_repair_bytes": COMPLETE_REPAIR_BYTES,
            "minimum_D4_to_complete_repair_ratio": minimum_d4_page_bytes / COMPLETE_REPAIR_BYTES,
            "observed_partial_database_files": partial_files,
            "observed_partial_database_bytes": partial_bytes,
        }
    ]
    failure_rows = [
        {
            **common,
            "status": "resource_and_economic_stop",
            "reason": (
                "One runtime runner-up retained 152,220 full-vocabulary survivors. "
                "Completing 8-expert in-memory proof-row materialization was not bounded "
                "within 32 GiB RAM and minimum D4 traffic already exceeded repair."
            ),
            "survivors": survivors,
            "minimum_D4_page_bytes": minimum_d4_page_bytes,
            "certificate_issued": False,
            "reproduction_command": (
                "powershell.exe -NoProfile -ExecutionPolicy Bypass -File "
                ".\\scripts\\run_multi_candidate.ps1"
            ),
        }
    ]
    table_hashes = {
        "multi_candidate_results.csv": write_csv(
            run_dir / "tables" / "multi_candidate_results.csv", multi_rows
        ),
        "runtime_traffic.csv": write_csv(
            run_dir / "tables" / "runtime_traffic.csv", traffic_rows
        ),
        "failure_reproductions.csv": write_csv(
            run_dir / "tables" / "failure_reproductions.csv", failure_rows
        ),
    }
    summary = {
        "schema": "rankbounds-candidate-major-top-two-blocked-v1",
        "status": "blocked",
        "reason": "rank2_survivor_refinement_exceeds_memory_and_repair_traffic",
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA,
        "rank2_scan_complete": True,
        "rank2_scan_covered_ids": [0, V - 1],
        "rank2_cascade_complete": False,
        "positions_requested": 32,
        "positions_with_final_rank2_certificate": 0,
        "top_two_recovery": "not_available",
        "blocked_token": [sequence, position],
        "blocked_candidate": candidate,
        "authenticated_completed_expert": expert,
        "exact_survivor_count_from_completed_expert": survivors,
        "competitor_manifest_sha256": competitor_manifest,
        "completed_expert_payload_bytes": byte_count,
        "minimum_D4_page_bytes": minimum_d4_page_bytes,
        "minimum_D4_to_complete_repair_ratio": minimum_d4_page_bytes
        / COMPLETE_REPAIR_BYTES,
        "observed_partial_database_files": partial_files,
        "observed_partial_database_bytes": partial_bytes,
        "containment_failures": "not_available_rank2_posthoc_audit_not_reached",
        "false_certificates": "not_applicable_no_rank2_certificate_issued",
        "test_opened": False,
        "table_hashes": table_hashes,
    }
    summary_sha = write_json(run_dir / "summary.json", summary)
    provenance = {
        "schema": "rankbounds-candidate-major-top-two-blocked-provenance-v1",
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA,
        "resolved_config_sha256": sha256_file(resolved_path),
        "rank2_scan_checkpoint_sha256": sha256_file(scan_path),
        "completed_expert_survivor_manifest_sha256": competitor_manifest,
        "summary_sha256": summary_sha,
        "test_opened": False,
    }
    provenance_sha = write_json(run_dir / "provenance.json", provenance)
    write_json(
        run_dir / "failures" / "rank2_resource_stop.json",
        {
            **summary,
            "summary_sha256": summary_sha,
            "provenance_sha256": provenance_sha,
        },
    )
    write_json(
        run_dir / "checkpoints" / "run_blocked.json",
        {
            "status": "blocked",
            "summary_sha256": summary_sha,
            "provenance_sha256": provenance_sha,
            "test_opened": False,
        },
    )
    (run_dir / "STATUS.md").write_text(
        "# Status\n\nBLOCKED after complete rank-two vocabulary scan; no rank-two certificate issued; test unopened.\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "# Top-two validation diagnostic\n\n"
        f"The complete rank-two width-512 scan retained **{survivors:,}** survivors "
        f"for `{sequence}` position {position}, candidate {candidate}.\n\n"
        f"Minimum D4 page traffic for this one hypothesis is {minimum_d4_page_bytes:,} bytes "
        f"({minimum_d4_page_bytes / (1 << 30):.3f} GiB), "
        f"{minimum_d4_page_bytes / COMPLETE_REPAIR_BYTES:.1f}x complete repair.\n\n"
        "The rank-two cascade was stopped before memory exhaustion. No certificate or "
        "post-hoc containment claim is issued. Test remains unopened.\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--position", required=True, type=int)
    parser.add_argument("--expert", required=True, type=int)
    parser.add_argument("--candidate", required=True, type=int)
    args = parser.parse_args()
    summary = run(
        args.work_dir,
        sequence=args.sequence,
        position=args.position,
        expert=args.expert,
        candidate=args.candidate,
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
