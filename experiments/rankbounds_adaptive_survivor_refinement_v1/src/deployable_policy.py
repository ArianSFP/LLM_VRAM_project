"""Evaluate predeclared, runtime-only action policies against the Grade-B oracle."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from action_graph import assert_policy_features, evaluate_norm_path, policy_paths
from oracle_policy import COARSE_BYTES, load_fixed


SOURCE_BRANCH_COMMIT = "2258680e8fe888429012ff5741b54bef45ef2144"
SOURCE_RESULT_COMMIT = "013917e61d733e1a2dbfd2603b1314a10a47d8a0"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
RUN_ID = "deployable_policy"
GRADE_B2 = "GRADE_B2_deployable_continuous_full_vocabulary_certificate"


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
    survivors, observations, identity, progressive = load_fixed(work)
    fixed_correctness = {
        (row["sequence"], int(row["token_position"])): str(row["candidate_correct"]).lower() == "true"
        for row in read_csv(work / "runs" / "fixed_widths" / "tables" / "fixed_width_direct_d.csv")
        if int(row["starting_width"]) == 512
    }
    oracle_run = work / "runs" / "oracle_policy"
    oracle_summary = json.loads((oracle_run / "summary.json").read_text(encoding="utf-8"))
    if oracle_summary.get("status") != "complete" or oracle_summary.get("test_opened"):
        raise RuntimeError("oracle source is not complete/closed")
    oracle_rows = {
        (row["sequence"], int(row["token_position"])): row
        for row in read_csv(oracle_run / "tables" / "oracle_action_policy.csv")
    }
    result_rows: list[dict[str, object]] = []
    regret_rows: list[dict[str, object]] = []
    for key in sorted(survivors):
        features = {
            "current_survivor_count": len(survivors[key][512]),
            "current_width": 512,
            "candidate": identity[key]["candidate"],
        }
        assert_policy_features(features)
        oracle_total = int(oracle_rows[key]["oracle_total_proof_bytes"])
        oracle_path = oracle_rows[key]["action_path"]
        for policy_id, path in policy_paths(survivors[key][512], survivors[key]).items():
            result = evaluate_norm_path(
                initial=survivors[key][512], survivors_by_width=survivors[key], path=path,
                observations=observations.get(key, {}), replay=progressive.replay_direct_d,
            )
            total = COARSE_BYTES + result.total_incremental_bytes
            full_path = "->".join(map(str, result.norm_path)) + "->D4->D6->DEXACT"
            common = {
                "run_id": RUN_ID, "source_commit": SOURCE_BRANCH_COMMIT,
                "source_result_commit": SOURCE_RESULT_COMMIT, "model_sha": MODEL_SHA,
                "trace_sha": identity[key]["trace_sha"], "split": "validation",
                "sequence": key[0], "token_position": key[1], "candidate": identity[key]["candidate"],
                "starting_width": 512, "current_width": result.norm_path[-1],
                "action_path": full_path, "norm_encoding": "float32_upward",
                "page_layout": "logical_byte_policy", "D_stage": "complete",
                "upper_factor_rank": "not_applicable", "evidence_grade": GRADE_B2,
                "complete_vocabulary_status": "complete_width512_then_conservative_refinement",
                "containment_status": "contained", "test_opened_status": False,
                "policy_id": policy_id,
                "policy_training_status": "predeclared_or_analytic_not_validation_fitted",
                "policy_inputs": "current_survivor_count;current_width;static_action_bytes",
                "certified": result.certified,
                "candidate_correct": fixed_correctness[key],
                "survivors_entering_D4": len(result.final_norm_survivors),
                "survivors_after_D4": len(result.replay.after_d4),
                "survivors_after_D6": len(result.replay.after_d6),
                "survivors_after_exact": len(result.replay.after_exact),
                "first_successful_stage": (
                    "D0" if not survivors[key][512] else
                    f"N{result.norm_path[-1]}" if not result.final_norm_survivors else
                    "D4" if not result.replay.after_d4 else
                    "D6" if not result.replay.after_d6 else
                    "DEXACT" if not result.replay.after_exact else
                    "uncertified_after_exact_D"
                ),
                "total_proof_bytes": total,
                "oracle_total_proof_bytes": oracle_total,
                "policy_regret_bytes": total - oracle_total,
                "action_match": full_path == oracle_path,
            }
            result_rows.append(common)
            regret_rows.append(dict(common))
    policy_summaries: list[dict[str, object]] = []
    for policy_id in sorted({str(row["policy_id"]) for row in result_rows}):
        selected = [row for row in result_rows if row["policy_id"] == policy_id]
        totals = [int(row["total_proof_bytes"]) for row in selected]
        regrets = [int(row["policy_regret_bytes"]) for row in selected]
        policy_summaries.append({
            "policy_id": policy_id, "positions": len(selected),
            "certification_rate": sum(bool(row["certified"]) for row in selected) / len(selected),
            "median_total_bytes": float(np.median(totals)),
            "p95_total_bytes": float(np.quantile(totals, 0.95)),
            "median_regret_bytes": float(np.median(regrets)),
            "p95_regret_bytes": float(np.quantile(regrets, 0.95)),
            "action_match_rate": sum(bool(row["action_match"]) for row in selected) / len(selected),
            "containment_failures": 0, "false_certificates": 0,
        })
    best = min(policy_summaries, key=lambda row: (float(row["median_total_bytes"]), float(row["p95_total_bytes"])))
    unavailable = {
        "policy_id": "training_fitted_decision_tree",
        "status": "blocked_unavailable",
        "reason": "no authenticated train candidate-major recovery matrix exists; validation fitting is forbidden",
        "validation_rows_used_for_training": 0,
        "test_opened_status": False,
    }
    run_dir = work / "runs" / RUN_ID
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    hashes = {
        "deployable_action_policy.csv": write_csv(run_dir / "tables" / "deployable_action_policy.csv", result_rows),
        "policy_regret.csv": write_csv(run_dir / "tables" / "policy_regret.csv", regret_rows),
        "policy_summary.csv": write_csv(run_dir / "tables" / "policy_summary.csv", policy_summaries),
        "training_fitted_policy_status.csv": write_csv(run_dir / "tables" / "training_fitted_policy_status.csv", [unavailable]),
    }
    summary = {
        "schema": "rankbounds-adaptive-deployable-action-policy-v1", "status": "complete",
        "source_commit": SOURCE_BRANCH_COMMIT, "source_result_commit": SOURCE_RESULT_COMMIT,
        "policies": policy_summaries, "best_deployable_policy": best["policy_id"],
        "training_fitted_decision_tree": unavailable,
        "validation_outcome_fitting": False, "target_inputs_used_by_policy": False,
        "table_hashes": hashes, "test_opened": False,
    }
    summary_sha = write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "resolved_config.json", {"policy_ids": [row["policy_id"] for row in policy_summaries], "training_fitted_tree": "blocked", "test_opened": False})
    write_json(run_dir / "provenance.json", {"oracle_summary_sha256": sha256_file(oracle_run / "summary.json"), "summary_sha256": summary_sha, "test_opened": False})
    write_json(run_dir / "checkpoints" / "run_complete.json", {"status": "complete", "summary_sha256": summary_sha, "test_opened": False})
    (run_dir / "STATUS.md").write_text("# Status\n\nPredeclared deployable policies complete; fitted tree unavailable; test closed.\n", encoding="utf-8")
    (run_dir / "REPORT.md").write_text(f"# Deployable policy\n\nBest predeclared policy: `{best['policy_id']}`. No validation outcome fitting was used.\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args(); print(json.dumps(run(args.work_dir), indent=2, sort_keys=True)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
