"""Derive the immutable top-one validation selection without editing run outputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Any

from operational_control import (
    CASCADE_GATE_TABLE_NAMES,
    COARSE_GATE_TABLE_NAMES,
    DEFAULT_COARSE_VALIDATION_RUN_ID,
    DEFAULT_SURVIVOR_CASCADE_RUN_ID,
    FROZEN_TEST_RUNNER_PATH,
    authenticate_validation_selection,
    evaluate_continuation_gate,
    evaluate_final_gate,
)


SCHEMA = "rankbounds-candidate-major-validation-operating-point-selection-v1"


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root is not an object: {path}")
    return value


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def _quantile(values: list[int], probability: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    low = math.floor(index)
    high = math.ceil(index)
    if low == high:
        return float(ordered[low])
    fraction = index - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction


def build_selection(
    work_dir: Path,
    *,
    coarse_run_id: str = DEFAULT_COARSE_VALIDATION_RUN_ID,
    cascade_run_id: str = DEFAULT_SURVIVOR_CASCADE_RUN_ID,
) -> dict[str, Any]:
    work = Path(work_dir).resolve()
    coarse_summary = _load(work / "runs" / coarse_run_id / "summary.json")
    cascade_summary = _load(work / "runs" / cascade_run_id / "summary.json")
    cascade_config = _load(work / "runs" / cascade_run_id / "resolved_config.json")
    width = int(coarse_summary["best_block_width"])
    encoding = "float32_upward"
    scan = [
        row
        for row in _rows(work / "runs" / coarse_run_id / "tables/full_vocabulary_scan.csv")
        if row.get("split") == "validation"
        and int(row["block_width"]) == width
        and row.get("norm_encoding") == encoding
        and "grade_b2" in row.get("evidence_grade", "").casefold()
    ]
    if len(scan) != 32:
        raise ValueError("selected coarse scan does not contain 32 validation positions")
    survivors = [int(row["survivors"]) for row in scan]
    bounds = sorted({row["bound_family"] for row in scan})
    metrics = {
        "containment_failures": int(cascade_summary["containment_failures"]),
        "false_certificates": int(cascade_summary["false_certificates"]),
        "at_least_one_width_meets_all_geometry_and_D6_traffic_limits": bool(
            coarse_summary["continuation_gate_passed"]
        ),
        "conditional_post_direct_d_certificate_rate": float(
            cascade_summary["conditional_certificate_rate"]
        ),
        "unconditional_post_direct_d_certificate_rate": float(
            cascade_summary["unconditional_certificate_rate"]
        ),
        "median_pre_direct_d_survivors": _quantile(survivors, 0.50),
        "p95_pre_direct_d_survivors": _quantile(survivors, 0.95),
        "maximum_pre_direct_d_survivors": max(survivors),
        "median_runtime_proof_bytes": float(cascade_summary["median_runtime_logical_bytes"]),
        "p95_runtime_proof_bytes": float(cascade_summary["p95_runtime_logical_bytes"]),
        "exact_d_fallback_rate": float(cascade_summary["exact_D_fallback_rate"]),
        "unresolved_after_exact_d_correct_candidate_rate": float(
            cascade_summary["unresolved_after_exact_D_correct_candidate_rate"]
        ),
        "expert_weight_precision_fallback_count": 0,
    }
    paths = [
        *(f"runs/{coarse_run_id}/tables/{name}" for name in sorted(COARSE_GATE_TABLE_NAMES)),
        *(f"runs/{cascade_run_id}/tables/{name}" for name in sorted(CASCADE_GATE_TABLE_NAMES)),
    ]
    result = {
        "schema": SCHEMA,
        "coarse_validation_run_id": coarse_run_id,
        "survivor_cascade_run_id": cascade_run_id,
        "selected_candidate_source": "rank_zero_shadow_top1",
        "selected_candidate_count": 1,
        "selected_block_width": width,
        "selected_norm_encoding": encoding,
        "selected_residual_bounds": bounds,
        "selected_direct_d_cascade": list(cascade_config["stages"]),
        "selected_sparse_order": str(cascade_config["sparse_order"]),
        "static_database_format": "candidate_major_float32_upward_block_norms_plus_nested_direct_D_dual_v1",
        "validation_table_paths": paths,
        "validation_metrics": metrics,
        "frozen_test_runner": FROZEN_TEST_RUNNER_PATH,
        "frozen_test_runner_args": ["--execute-frozen-test", "--work-dir", "."],
    }
    authenticated, hashes, binding = authenticate_validation_selection(work, result)
    if authenticated != metrics:
        raise RuntimeError("derived metrics differ from independently authenticated validation tables")
    result["authenticated_validation_table_hashes"] = hashes
    result["authenticated_run_binding"] = binding
    result["continuation_gate_preview"] = evaluate_continuation_gate(metrics)
    result["final_validation_gate_preview"] = evaluate_final_gate(metrics)
    return result


def write_selection(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--coarse-run-id", default=DEFAULT_COARSE_VALIDATION_RUN_ID)
    parser.add_argument("--cascade-run-id", default=DEFAULT_SURVIVOR_CASCADE_RUN_ID)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = build_selection(
        args.work_dir,
        coarse_run_id=args.coarse_run_id,
        cascade_run_id=args.cascade_run_id,
    )
    write_selection(args.output, selection)
    print(json.dumps(selection, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
