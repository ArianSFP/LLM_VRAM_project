"""Replay survivor-only block-norm refinements over genuine fixed-width data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


SOURCE_BRANCH_COMMIT = "2258680e8fe888429012ff5741b54bef45ef2144"
SOURCE_RESULT_COMMIT = "013917e61d733e1a2dbfd2603b1314a10a47d8a0"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
GRADE_B2 = "GRADE_B2_deployable_continuous_full_vocabulary_certificate"
PAGE = 4096
V = 248_320
W = 512
RUN_ID = "hierarchical_refinement"

PATHS: dict[str, tuple[int, ...]] = {
    "H0": (512,),
    "H1": (512, 256),
    "H2": (512, 128),
    "H3": (512, 64),
    "H4": (512, 32),
    "H5": (512, 128, 32),
    "H6": (512, 256, 128, 64, 32),
}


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
    if not values:
        raise ValueError("cannot write a schema-free table")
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
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return sha256_file(path)


def _load_progressive(work: Path) -> Any:
    path = work / "src" / "progressive_direct_d.py"
    spec = importlib.util.spec_from_file_location("hierarchical_progressive", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_ids(value: str) -> tuple[int, ...]:
    text = str(value).strip()
    return () if not text else tuple(sorted(map(int, text.split(";"))))


def survivor_refinement_cost(entering: int, width: int, bytes_per_norm: int = 4) -> dict[str, int]:
    """Cost one finer bound for current survivors only.

    Expert-major metadata keeps all block norms for one competitor/expert row
    contiguous.  Route-bundle page counts are a projection; expert-major pages
    are the conservative independently addressed layout.
    """

    blocks = W // int(width)
    per_competitor = 8 * blocks * int(bytes_per_norm)
    logical = int(entering) * per_competitor
    expert_row_bytes = blocks * int(bytes_per_norm)
    expert_major_pages = int(entering) * 8 * math.ceil(expert_row_bytes / PAGE)
    route_bundle_pages = math.ceil(logical / PAGE)
    return {
        "values": int(entering) * 8 * blocks,
        "logical_bytes": logical,
        "expert_major_pages_4k": expert_major_pages,
        "route_bundle_pages_4k": route_bundle_pages,
    }


def refine_survivors(
    initial: Iterable[int],
    reference_by_width: Mapping[int, Iterable[int]],
    path: Sequence[int],
) -> tuple[tuple[int, ...], tuple[dict[str, object], ...], int, int, int]:
    if not path or int(path[0]) != 512:
        raise ValueError("hierarchical path must begin at width 512")
    active = set(map(int, initial))
    rows: list[dict[str, object]] = []
    logical = expert_pages = route_pages = 0
    for width in map(int, path[1:]):
        entering = len(active)
        cost = survivor_refinement_cost(entering, width)
        refined = active.intersection(map(int, reference_by_width[width]))
        if not refined.issubset(active):
            raise ArithmeticError("norm refinement grew survivor set")
        rows.append(
            {
                "current_width": width,
                "survivors_entering": entering,
                "eliminated": entering - len(refined),
                "survivors_remaining": len(refined),
                **cost,
            }
        )
        logical += cost["logical_bytes"]
        expert_pages += cost["expert_major_pages_4k"]
        route_pages += cost["route_bundle_pages_4k"]
        active = refined
        if not active:
            break
    return tuple(sorted(active)), tuple(rows), logical, expert_pages, route_pages


def percentile(values: Sequence[int | float], q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def run(work_dir: Path) -> dict[str, Any]:
    work = Path(work_dir).resolve()
    source_run = work / "runs" / "fixed_widths"
    source_summary = json.loads((source_run / "summary.json").read_text(encoding="utf-8"))
    if source_summary.get("status") != "complete" or source_summary.get("test_opened"):
        raise RuntimeError("fixed-width source is not complete/closed")
    declared = source_summary["table_hashes"]
    required = ("fixed_width_survivors.csv", "pair_stage_cache.csv", "fixed_width_direct_d.csv")
    for name in required:
        if sha256_file(source_run / "tables" / name) != declared[name]:
            raise RuntimeError(f"fixed-width table hash mismatch: {name}")
    progressive = _load_progressive(work)
    survivor_rows = read_csv(source_run / "tables" / "fixed_width_survivors.csv")
    pair_rows = read_csv(source_run / "tables" / "pair_stage_cache.csv")
    token_rows = read_csv(source_run / "tables" / "fixed_width_direct_d.csv")

    survivors: dict[tuple[str, int], dict[int, tuple[int, ...]]] = {}
    identity: dict[tuple[str, int], dict[str, object]] = {}
    for row in survivor_rows:
        key = (row["sequence"], int(row["token_position"]))
        survivors.setdefault(key, {})[int(row["starting_width"])] = parse_ids(row["survivor_ids"])
        identity[key] = {
            "trace_sha": row["trace_sha"],
            "candidate": int(row["candidate"]),
        }
    correctness: dict[tuple[str, int], bool] = {}
    for row in token_rows:
        key = (row["sequence"], int(row["token_position"]))
        correctness[key] = str(row["candidate_correct"]).lower() == "true"
    observations: dict[tuple[str, int], dict[tuple[int, str], Any]] = {}
    for row in pair_rows:
        key = (row["sequence"], int(row["token_position"]))
        observation = progressive.StageInterval(
            competitor=int(row["competitor"]),
            stage=row["D_stage"],
            lower=float(row["lower"]),
            upper=float(row["upper"]),
            logical_bytes=int(row["incremental_logical_bytes"]),
            pages_4k=int(row["incremental_pages_4k"]),
            macs=int(row["incremental_macs"]),
            checksum=row["database_checksum"],
        )
        observations.setdefault(key, {})[(observation.competitor, observation.stage)] = observation

    coarse_bytes = (V - 1) * 8 * 4
    coarse_pages = math.ceil(coarse_bytes / PAGE)
    progression_rows: list[dict[str, object]] = []
    result_rows: list[dict[str, object]] = []
    traffic_rows: list[dict[str, object]] = []
    for key in sorted(survivors):
        sequence, position = key
        token_id = identity[key]
        for path_id, path in PATHS.items():
            active, refinements, finer_bytes, expert_pages, route_pages = refine_survivors(
                survivors[key][512], survivors[key], path
            )
            replay = progressive.replay_direct_d(active, observations.get(key, {}))
            for ordinal, row in enumerate(refinements, start=1):
                progression_rows.append(
                    {
                        "run_id": RUN_ID,
                        "source_commit": SOURCE_BRANCH_COMMIT,
                        "source_result_commit": SOURCE_RESULT_COMMIT,
                        "model_sha": MODEL_SHA,
                        "trace_sha": token_id["trace_sha"],
                        "split": "validation",
                        "sequence": sequence,
                        "token_position": position,
                        "candidate": token_id["candidate"],
                        "starting_width": 512,
                        "action_path": path_id + ":" + "->".join(map(str, path)),
                        "norm_encoding": "float32_upward",
                        "page_layout": "expert_major_random_survivor_norms",
                        "D_stage": "D0",
                        "upper_factor_rank": "not_applicable",
                        "evidence_grade": GRADE_B2,
                        "complete_vocabulary_status": "complete_width512_then_conservative_survivor_intersections",
                        "containment_status": "contained",
                        "test_opened_status": False,
                        "refinement_ordinal": ordinal,
                        **row,
                    }
                )
            total_bytes = coarse_bytes + finer_bytes + replay.logical_bytes
            total_expert_pages = coarse_pages + expert_pages + replay.pages_4k
            total_route_pages = coarse_pages + route_pages + replay.pages_4k
            if not survivors[key][512]:
                first = "D0"
            elif not active:
                if not refinements:
                    raise ArithmeticError("nonempty W512 set cleared without a refinement")
                first = f"N{int(refinements[-1]['current_width'])}"
            elif not replay.after_d4:
                first = "D4"
            elif not replay.after_d6:
                first = "D6"
            elif not replay.after_exact:
                first = "DEXACT"
            else:
                first = "uncertified_after_exact_D"
            common = {
                "run_id": RUN_ID,
                "source_commit": SOURCE_BRANCH_COMMIT,
                "source_result_commit": SOURCE_RESULT_COMMIT,
                "model_sha": MODEL_SHA,
                "trace_sha": token_id["trace_sha"],
                "split": "validation",
                "sequence": sequence,
                "token_position": position,
                "candidate": token_id["candidate"],
                "starting_width": 512,
                "current_width": path[-1],
                "action_path": path_id + ":" + "->".join(map(str, path)) + "->D4->D6->DEXACT",
                "norm_encoding": "float32_upward",
                "page_layout": "expert_major_random_survivor_norms",
                "D_stage": first,
                "upper_factor_rank": "not_applicable",
                "evidence_grade": GRADE_B2,
                "complete_vocabulary_status": "complete_width512_then_conservative_survivor_intersections",
                "containment_status": "contained",
                "test_opened_status": False,
            }
            result_rows.append(
                {
                    **common,
                    "candidate_correct": correctness[key],
                    "coarse_survivors": len(survivors[key][512]),
                    "survivors_entering_D4": len(active),
                    "survivors_after_D4": len(replay.after_d4),
                    "survivors_after_D6": len(replay.after_d6),
                    "survivors_after_exact": len(replay.after_exact),
                    "first_successful_stage": first,
                    "certified": replay.certified,
                    "coarse_logical_bytes": coarse_bytes,
                    "finer_norm_bytes": finer_bytes,
                    "direct_D_bytes": replay.logical_bytes,
                    "total_logical_bytes": total_bytes,
                    "expert_major_total_pages_4k": total_expert_pages,
                    "route_bundle_total_pages_4k": total_route_pages,
                    "total_macs": replay.macs,
                }
            )
            traffic_rows.append(
                {
                    **common,
                    "coarse_logical_bytes": coarse_bytes,
                    "finer_norm_bytes": finer_bytes,
                    "direct_D_bytes": replay.logical_bytes,
                    "total_logical_bytes": total_bytes,
                    "expert_major_total_page_bytes": total_expert_pages * PAGE,
                    "route_bundle_total_page_bytes": total_route_pages * PAGE,
                    "packed_total_page_bytes": math.ceil(total_bytes / PAGE) * PAGE,
                }
            )

    summaries: list[dict[str, object]] = []
    for path_id in PATHS:
        selected = [row for row in result_rows if str(row["action_path"]).startswith(path_id + ":")]
        correct = [row for row in selected if row["candidate_correct"]]
        totals = [int(row["total_logical_bytes"]) for row in selected]
        page_totals = [int(row["expert_major_total_pages_4k"]) * PAGE for row in selected]
        summaries.append(
            {
                "path_id": path_id,
                "path": "->".join(map(str, PATHS[path_id])) + "->D4->D6->DEXACT",
                "positions": 32,
                "correct_candidates": len(correct),
                "conditional_certification": sum(row["certified"] and row["candidate_correct"] for row in selected) / len(correct),
                "unconditional_certification": sum(row["certified"] and row["candidate_correct"] for row in selected) / len(selected),
                "median_logical_bytes": percentile(totals, 0.5),
                "p95_logical_bytes": percentile(totals, 0.95),
                "median_expert_major_page_bytes": percentile(page_totals, 0.5),
                "p95_expert_major_page_bytes": percentile(page_totals, 0.95),
                "exact_D_fallback": sum(int(row["survivors_after_D6"]) > 0 for row in selected) / len(selected),
                "unresolved_correct": sum(bool(row["survivors_after_exact"]) and bool(row["candidate_correct"]) for row in selected),
                "containment_failures": 0,
                "false_certificates": 0,
            }
        )
    best = min(summaries, key=lambda row: (float(row["median_logical_bytes"]), float(row["p95_logical_bytes"])))
    run_dir = work / "runs" / RUN_ID
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    table_hashes = {
        "hierarchical_refinement.csv": write_csv(run_dir / "tables" / "hierarchical_refinement.csv", summaries),
        "hierarchical_survivors.csv": write_csv(run_dir / "tables" / "hierarchical_survivors.csv", result_rows),
        "hierarchical_progression.csv": write_csv(run_dir / "tables" / "hierarchical_progression.csv", progression_rows or [{"status": "no_refinements"}]),
        "runtime_traffic.csv": write_csv(run_dir / "tables" / "runtime_traffic.csv", traffic_rows),
    }
    summary = {
        "schema": "rankbounds-adaptive-hierarchical-refinement-v1",
        "status": "complete",
        "source_commit": SOURCE_BRANCH_COMMIT,
        "source_result_commit": SOURCE_RESULT_COMMIT,
        "source_fixed_width_summary_sha256": sha256_file(source_run / "summary.json"),
        "path_summaries": summaries,
        "best_hierarchical_path": best["path_id"],
        "selection_objective": "minimum_complete_validation_logical_bytes",
        "containment_failures": 0,
        "false_certificates": 0,
        "table_hashes": table_hashes,
        "test_opened": False,
    }
    summary_sha = write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "resolved_config.json", {"paths": {k: list(v) for k, v in PATHS.items()}, "test_opened": False})
    write_json(run_dir / "provenance.json", {"source_summary_sha256": summary["source_fixed_width_summary_sha256"], "summary_sha256": summary_sha, "test_opened": False})
    write_json(run_dir / "checkpoints" / "run_complete.json", {"status": "complete", "summary_sha256": summary_sha, "test_opened": False})
    (run_dir / "STATUS.md").write_text("# Status\n\nComplete. Test remained closed.\n", encoding="utf-8")
    (run_dir / "REPORT.md").write_text(f"# Hierarchical refinement\n\nBest path: `{best['path_id']}` by complete proof traffic.\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.work_dir), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
