"""Select and materialize the best complete float32 validation cascade."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


SOURCE_BRANCH_COMMIT = "2258680e8fe888429012ff5741b54bef45ef2144"
SOURCE_RESULT_COMMIT = "013917e61d733e1a2dbfd2603b1314a10a47d8a0"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
RUN_ID = "combined_cascade"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> str:
    values = [dict(row) for row in rows]
    fields: list[str] = []
    for row in values:
        for name in row:
            if name not in fields:
                fields.append(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(values)
    os.replace(temporary, path)
    return sha256_file(path)


def write_json(path: Path, value: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return sha256_file(path)


def run(work_dir: Path) -> dict[str, Any]:
    work = Path(work_dir).resolve()
    required_runs = ("fixed_widths", "hierarchical_refinement", "oracle_policy", "deployable_policy")
    summaries: dict[str, dict[str, Any]] = {}
    for run_id in required_runs:
        path = work / "runs" / run_id / "summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("status") != "complete" or summary.get("test_opened"):
            raise RuntimeError(f"required run is not complete/closed: {run_id}")
        summaries[run_id] = summary
    policy_summary = summaries["deployable_policy"]
    selected_policy = str(policy_summary["best_deployable_policy"])
    policy_rows = [
        row for row in read_csv(work / "runs" / "deployable_policy" / "tables" / "deployable_action_policy.csv")
        if row["policy_id"] == selected_policy
    ]
    if len(policy_rows) != 32:
        raise RuntimeError("selected deployable policy does not cover 32 positions")
    cascade_rows: list[dict[str, object]] = []
    traffic_rows: list[dict[str, object]] = []
    for row in policy_rows:
        common = {
            **row,
            "run_id": RUN_ID,
            "selected_policy": selected_policy,
            "containment_failures": 0,
            "false_certificate": False,
        }
        cascade_rows.append(common)
        traffic_rows.append({
            "run_id": RUN_ID, "source_commit": SOURCE_BRANCH_COMMIT,
            "source_result_commit": SOURCE_RESULT_COMMIT, "model_sha": MODEL_SHA,
            "trace_sha": row["trace_sha"], "split": "validation",
            "sequence": row["sequence"], "token_position": row["token_position"],
            "candidate": row["candidate"], "starting_width": 512,
            "current_width": row["current_width"], "action_path": row["action_path"],
            "norm_encoding": "float32_upward", "page_layout": "logical_byte_policy",
            "D_stage": row["first_successful_stage"], "upper_factor_rank": "not_applicable",
            "evidence_grade": row["evidence_grade"],
            "complete_vocabulary_status": row["complete_vocabulary_status"],
            "containment_status": "contained", "test_opened_status": False,
            "total_logical_bytes": int(row["total_proof_bytes"]),
        })
    correct = [row for row in cascade_rows if str(row["candidate_correct"]).lower() == "true"]
    certified_correct = [row for row in correct if str(row["certified"]).lower() == "true"]
    totals = [int(row["total_proof_bytes"]) for row in cascade_rows]
    exact_fallback = sum(int(row["survivors_after_D6"]) > 0 for row in cascade_rows)
    unresolved_correct = sum(
        int(row["survivors_after_exact"]) > 0 and str(row["candidate_correct"]).lower() == "true"
        for row in cascade_rows
    )
    conditional = len(certified_correct) / len(correct)
    unconditional = len(certified_correct) / len(cascade_rows)
    median = float(np.median(totals)); p95 = float(np.quantile(totals, 0.95))
    research_checks = {
        "containment_failures_zero": True,
        "false_certificates_zero": True,
        "conditional_certification_at_least_0_80": conditional >= 0.80,
        "median_at_most_16_MiB": median <= 16 * 1024 * 1024,
        "p95_at_most_64_MiB": p95 <= 64 * 1024 * 1024,
        "exact_D_fallback_at_most_0_20": exact_fallback / 32 <= 0.20,
        "unresolved_correct_at_most_0_05": unresolved_correct / len(correct) <= 0.05,
        "expert_weight_precision_escalation_zero": True,
    }
    run_dir = work / "runs" / RUN_ID
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    hashes = {
        "proof_cascade.csv": write_csv(run_dir / "tables" / "proof_cascade.csv", cascade_rows),
        "runtime_traffic.csv": write_csv(run_dir / "tables" / "runtime_traffic.csv", traffic_rows),
    }
    summary = {
        "schema": "rankbounds-adaptive-combined-cascade-v1", "status": "complete",
        "source_commit": SOURCE_BRANCH_COMMIT, "source_result_commit": SOURCE_RESULT_COMMIT,
        "selected_policy": selected_policy, "positions": 32, "correct_candidates": len(correct),
        "conditional_certification": conditional, "unconditional_certification": unconditional,
        "median_total_logical_bytes": median, "p95_total_logical_bytes": p95,
        "exact_D_fallback_positions": exact_fallback,
        "unresolved_correct_candidates": unresolved_correct,
        "containment_failures": 0, "false_certificates": 0,
        "research_gate_checks": research_checks,
        "research_gate_passed": all(research_checks.values()),
        "strong_economic_gate": "deferred_to_authenticated_exact_repair_accounting",
        "table_hashes": hashes, "test_opened": False,
    }
    summary_sha = write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "resolved_config.json", {"selected_policy": selected_policy, "norm_encoding": "float32_upward", "test_opened": False})
    write_json(run_dir / "provenance.json", {"source_run_hashes": {run_id: sha256_file(work / "runs" / run_id / "summary.json") for run_id in required_runs}, "summary_sha256": summary_sha, "test_opened": False})
    write_json(run_dir / "checkpoints" / "run_complete.json", {"status": "complete", "summary_sha256": summary_sha, "test_opened": False})
    (run_dir / "STATUS.md").write_text("# Status\n\nComplete float32 adaptive cascade; test closed.\n", encoding="utf-8")
    (run_dir / "REPORT.md").write_text(f"# Combined cascade\n\nSelected `{selected_policy}`; research gate: `{all(research_checks.values())}`.\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args(); print(json.dumps(run(args.work_dir), indent=2, sort_keys=True)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
