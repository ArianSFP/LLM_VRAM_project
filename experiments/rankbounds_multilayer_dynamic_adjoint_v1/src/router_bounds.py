"""Strict fail-closed top-k router stability bounds."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RouterCertificate:
    certified: bool
    selected_minimum_lower: float
    outside_maximum_upper: float
    strict_slack: float


def certify_topk(
    lower: np.ndarray, upper: np.ndarray, selected_ids: np.ndarray
) -> RouterCertificate:
    low = np.asarray(lower, dtype=np.float64)
    high = np.asarray(upper, dtype=np.float64)
    selected = np.asarray(selected_ids, dtype=np.int64)
    if low.ndim != 1 or low.shape != high.shape or np.any(low > high):
        raise ValueError("invalid router intervals")
    if selected.ndim != 1 or not selected.size or len(set(selected.tolist())) != selected.size:
        raise ValueError("selected IDs must be a nonempty unique vector")
    if np.any(selected < 0) or np.any(selected >= low.size) or selected.size >= low.size:
        raise ValueError("selected IDs are out of range")
    outside_mask = np.ones(low.size, dtype=bool)
    outside_mask[selected] = False
    selected_minimum = float(np.min(low[selected]))
    outside_maximum = float(np.max(high[outside_mask]))
    slack = float(np.nextafter(selected_minimum - outside_maximum, -np.inf))
    return RouterCertificate(selected_minimum > outside_maximum, selected_minimum, outside_maximum, slack)


def linear_router_intervals(
    weight: np.ndarray, lower: np.ndarray, upper: np.ndarray, bias: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(weight, dtype=np.float64)
    low = np.asarray(lower, dtype=np.float64)
    high = np.asarray(upper, dtype=np.float64)
    if matrix.ndim != 2 or low.ndim != 1 or high.shape != low.shape or matrix.shape[1] != low.size:
        raise ValueError("router shapes are incompatible")
    positive = np.maximum(matrix, 0.0)
    negative = np.minimum(matrix, 0.0)
    out_low = positive @ low + negative @ high
    out_high = positive @ high + negative @ low
    if bias is not None:
        offset = np.asarray(bias, dtype=np.float64)
        if offset.shape != out_low.shape:
            raise ValueError("router bias shape mismatch")
        out_low += offset
        out_high += offset
    return np.nextafter(out_low, -np.inf), np.nextafter(out_high, np.inf)


def emit_capability(work_dir: Path) -> dict[str, Any]:
    experiment = json.loads((work_dir / "config" / "experiment.json").read_text(encoding="utf-8"))
    trace = json.loads((work_dir / "runs" / "trace_capability_audit" / "summary.json").read_text(encoding="utf-8"))
    common = {
        "run_id": "router_stability",
        "source_commit": experiment["source_commit"],
        "model_sha": experiment["model_sha256"],
        "trace_sha": trace["trace_corpus_aggregate_sha256"],
        "split": "validation_capability",
        "sequence": "aggregate",
        "token_position": "not_executed",
        "candidate": "not_applicable",
        "competitor_count": 248,
        "evidence_grade": "GRADE_B2_deployable_continuous_suffix_certificate",
        "suffix_depth": "not_selected",
        "uncertainty_scope": "router_stability",
        "layer": "suffix",
        "projection": "router",
        "expert": "selected_8_vs_248",
        "basis": "not_selected",
        "rank": "not_selected",
        "landmark_count": "not_applicable",
        "storage_budget": "not_selected",
        "precision_stage": "not_executed",
        "complete_vocabulary_status": "not_applicable_router",
        "containment_status": "not_evaluated",
        "test_opened_status": False,
    }
    rows = []
    for depth in (1, 2, 4, 8, 16):
        row = dict(common)
        row["suffix_depth"] = depth
        if depth == 1:
            row["status"] = "deferred_until_fixed_route_suffix_passes"
            row["reason"] = "router logits exist at layer 39, but the declared stage order defers router uncertainty"
        else:
            row["status"] = "blocked_missing_multilayer_router_states"
            row["reason"] = "router traces exist only for layer 39"
        row.update(
            {
                "exact_route_agreement": "unavailable_not_executed",
                "router_certificate_rate": "unavailable_not_executed",
                "first_rank_precision": "unavailable_not_executed",
                "ambiguous_layers": "unavailable_not_executed",
                "route_repair_bytes": "unavailable_not_executed",
            }
        )
        rows.append(row)
    run_dir = work_dir / "runs" / "router_stability"
    for child in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / child).mkdir(parents=True, exist_ok=True)
    table = run_dir / "tables" / "router_stability.csv"
    temporary = table.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, table)
    summary = {
        "schema": "rankbounds-router-stability-capability-v1",
        "status": "deferred_by_stage_gate",
        "controlled_topk_bound_implemented": True,
        "numeric_results": False,
        "test_opened": False,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "resolved_config.json").write_text((work_dir / "config" / "router_stability.json").read_text(encoding="utf-8"), encoding="utf-8")
    (run_dir / "provenance.json").write_text(json.dumps({"source_commit": experiment["source_commit"], "model_sha256": experiment["model_sha256"], "trace_sha256": trace["trace_corpus_aggregate_sha256"], "test_payload_opened": False}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "STATUS.md").write_text("# Status\n\nDeferred until a fixed-route suffix passes; K>=2 also lacks router traces.\n", encoding="utf-8")
    (run_dir / "REPORT.md").write_text("# Router stability\n\nThe strict selected-vs-outside interval test is implemented and controlled-tested. Genuine router certification is deferred by the declared stage order; deeper suffixes additionally lack router traces. No shadow route is silently assumed under uncertainty.\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(emit_capability(args.work_dir.resolve()), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
