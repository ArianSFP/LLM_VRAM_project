"""Deterministic resume/status inspection without launching expensive work."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


RUN_ORDER = (
    "baseline_reproduction",
    "trace_capability_audit",
    "float16_final_down",
    "heldout_preflight",
    "final_moe_scope_sweep",
    "exact_activation_oracle",
    "adjoint_capture",
    "storage_budget_sweep",
    "down_only_suffix",
    "complete_moe_suffix",
    "router_stability",
    "state_continuity",
    "final_report",
)


def inspect(work: Path) -> dict[str, object]:
    rows = []
    next_run = None
    for name in RUN_ORDER:
        summary_path = work / "runs" / name / "summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            status = str(summary.get("status", "unknown"))
        elif name == "float16_final_down" and (
            work / "runs" / name / "checkpoints" / "stream_build_progress.json"
        ).is_file():
            status = "in_progress_checkpointed"
        else:
            status = "not_started"
            if next_run is None:
                next_run = name
        rows.append({"run": name, "status": status})
    return {
        "schema": "rankbounds-multilayer-resume-inspection-v1",
        "runs": rows,
        "next_unstarted_run": next_run or "none_all_runs_have_status",
        "automatic_heavy_execution": False,
        "test_opened": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.work_dir.resolve()), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
