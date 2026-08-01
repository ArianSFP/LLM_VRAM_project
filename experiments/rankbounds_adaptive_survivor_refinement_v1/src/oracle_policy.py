"""Offline Grade-B minimum-byte action-path evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

from action_graph import oracle_minimum


SOURCE_BRANCH_COMMIT = "2258680e8fe888429012ff5741b54bef45ef2144"
SOURCE_RESULT_COMMIT = "013917e61d733e1a2dbfd2603b1314a10a47d8a0"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
COARSE_BYTES = (248_320 - 1) * 8 * 4
RUN_ID = "oracle_policy"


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
        writer.writeheader()
        writer.writerows(values)
    os.replace(temporary, path)
    return sha256_file(path)


def write_json(path: Path, value: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return sha256_file(path)


def parse_ids(value: str) -> tuple[int, ...]:
    return () if not value else tuple(sorted(map(int, value.split(";"))))


def _load_progressive(work: Path) -> Any:
    path = work / "src" / "progressive_direct_d.py"
    spec = importlib.util.spec_from_file_location("oracle_progressive", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_fixed(work: Path) -> tuple[dict[tuple[str, int], dict[int, tuple[int, ...]]], dict[tuple[str, int], dict[tuple[int, str], Any]], dict[tuple[str, int], dict[str, object]], Any]:
    source = work / "runs" / "fixed_widths"
    summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    if summary.get("status") != "complete" or summary.get("test_opened"):
        raise RuntimeError("fixed-width run is not complete/closed")
    progressive = _load_progressive(work)
    survivors: dict[tuple[str, int], dict[int, tuple[int, ...]]] = {}
    identity: dict[tuple[str, int], dict[str, object]] = {}
    for row in read_csv(source / "tables" / "fixed_width_survivors.csv"):
        key = (row["sequence"], int(row["token_position"]))
        survivors.setdefault(key, {})[int(row["starting_width"])] = parse_ids(row["survivor_ids"])
        identity[key] = {"trace_sha": row["trace_sha"], "candidate": int(row["candidate"])}
    observations: dict[tuple[str, int], dict[tuple[int, str], Any]] = {}
    for row in read_csv(source / "tables" / "pair_stage_cache.csv"):
        key = (row["sequence"], int(row["token_position"]))
        item = progressive.StageInterval(
            int(row["competitor"]), row["D_stage"], float(row["lower"]), float(row["upper"]),
            int(row["incremental_logical_bytes"]), int(row["incremental_pages_4k"]),
            int(row["incremental_macs"]), row["database_checksum"],
        )
        observations.setdefault(key, {})[(item.competitor, item.stage)] = item
    return survivors, observations, identity, progressive


def run(work_dir: Path) -> dict[str, Any]:
    work = Path(work_dir).resolve()
    survivors, observations, identity, progressive = load_fixed(work)
    selected_rows: list[dict[str, object]] = []
    all_rows: list[dict[str, object]] = []
    for key in sorted(survivors):
        best, evaluated = oracle_minimum(
            initial=survivors[key][512], survivors_by_width=survivors[key],
            observations=observations.get(key, {}), replay=progressive.replay_direct_d,
        )
        for result in evaluated:
            all_rows.append({
                "run_id": RUN_ID, "source_commit": SOURCE_BRANCH_COMMIT,
                "source_result_commit": SOURCE_RESULT_COMMIT, "model_sha": MODEL_SHA,
                "trace_sha": identity[key]["trace_sha"], "split": "validation",
                "sequence": key[0], "token_position": key[1], "candidate": identity[key]["candidate"],
                "starting_width": 512, "current_width": result.norm_path[-1],
                "action_path": "->".join(map(str, result.norm_path)) + "->D4->D6->DEXACT",
                "norm_encoding": "float32_upward", "page_layout": "logical_byte_oracle",
                "D_stage": "complete", "upper_factor_rank": "not_applicable",
                "evidence_grade": "GRADE_B_oracle_or_incomplete_geometry",
                "complete_vocabulary_status": "complete_width512_then_conservative_refinement",
                "containment_status": "contained", "test_opened_status": False,
                "final_norm_survivors": len(result.final_norm_survivors),
                "norm_refinement_bytes": result.norm_logical_bytes,
                "direct_D_bytes": result.replay.logical_bytes,
                "incremental_total_bytes": result.total_incremental_bytes,
                "total_proof_bytes": COARSE_BYTES + result.total_incremental_bytes,
                "certified": result.certified,
                "oracle_selected": result.norm_path == best.norm_path,
            })
        selected_rows.append({
            "run_id": RUN_ID, "source_commit": SOURCE_BRANCH_COMMIT,
            "source_result_commit": SOURCE_RESULT_COMMIT, "model_sha": MODEL_SHA,
            "trace_sha": identity[key]["trace_sha"], "split": "validation",
            "sequence": key[0], "token_position": key[1], "candidate": identity[key]["candidate"],
            "starting_width": 512, "current_width": best.norm_path[-1],
            "action_path": "->".join(map(str, best.norm_path)) + "->D4->D6->DEXACT",
            "norm_encoding": "float32_upward", "page_layout": "logical_byte_oracle",
            "D_stage": "complete", "upper_factor_rank": "not_applicable",
            "evidence_grade": "GRADE_B_oracle_or_incomplete_geometry",
            "complete_vocabulary_status": "complete_width512_then_conservative_refinement",
            "containment_status": "contained", "test_opened_status": False,
            "oracle_incremental_bytes": best.total_incremental_bytes,
            "oracle_total_proof_bytes": COARSE_BYTES + best.total_incremental_bytes,
            "oracle_certified": best.certified,
        })
    totals = [int(row["oracle_total_proof_bytes"]) for row in selected_rows]
    run_dir = work / "runs" / RUN_ID
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    hashes = {
        "oracle_action_policy.csv": write_csv(run_dir / "tables" / "oracle_action_policy.csv", selected_rows),
        "action_paths.csv": write_csv(run_dir / "tables" / "action_paths.csv", all_rows),
    }
    summary = {
        "schema": "rankbounds-adaptive-oracle-action-policy-v1", "status": "complete",
        "source_commit": SOURCE_BRANCH_COMMIT, "source_result_commit": SOURCE_RESULT_COMMIT,
        "positions": len(selected_rows), "paths_per_position": len(all_rows) // len(selected_rows),
        "median_oracle_total_bytes": float(np.median(totals)),
        "p95_oracle_total_bytes": float(np.quantile(totals, 0.95)),
        "oracle_evidence_grade": "GRADE_B_oracle_or_incomplete_geometry",
        "table_hashes": hashes, "test_opened": False,
    }
    summary_sha = write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "resolved_config.json", {"future_outcomes_used": True, "deployment_role": "diagnostic_only", "test_opened": False})
    write_json(run_dir / "provenance.json", {"summary_sha256": summary_sha, "test_opened": False})
    write_json(run_dir / "checkpoints" / "run_complete.json", {"status": "complete", "summary_sha256": summary_sha, "test_opened": False})
    (run_dir / "STATUS.md").write_text("# Status\n\nComplete Grade-B oracle; test closed.\n", encoding="utf-8")
    (run_dir / "REPORT.md").write_text("# Oracle action policy\n\nDiagnostic only; future action outcomes choose the path.\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args(); print(json.dumps(run(args.work_dir), indent=2, sort_keys=True)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
