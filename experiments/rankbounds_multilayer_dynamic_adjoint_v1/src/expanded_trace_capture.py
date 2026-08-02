"""Fail-closed controller for a future all-layer teacher-forced trace capture.

The existing source capture remains immutable.  This controller may write only
below this experiment and will not invoke the backend unless Stage B explicitly
passes and an experiment-local capture executable and corpus are present.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def run(work: Path) -> dict[str, object]:
    stage_b_path = work / "runs" / "final_moe_scope_sweep" / "summary.json"
    stage_b = (
        json.loads(stage_b_path.read_text(encoding="utf-8"))
        if stage_b_path.is_file()
        else None
    )
    stage_b_passed = bool(stage_b and stage_b.get("stage_B_gate_passed") is True)
    backend = work / "build" / "llama-ranktrace-multilayer.exe"
    corpus = work / "config" / "expanded_trace_corpus.json"
    executable = stage_b_passed and backend.is_file() and corpus.is_file()
    if executable:
        status = "ready_requires_explicit_capture_invocation"
        blocker = "none"
    elif not stage_b_passed:
        status = "deferred_by_stage_B_gate"
        blocker = "complete final-MoE gate has not passed"
    else:
        status = "blocked_missing_experiment_local_backend_or_corpus"
        blocker = "multilayer capture executable or frozen corpus is absent"

    run_dir = work / "runs" / "expanded_trace_capture"
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    row = {
        "run_id": "expanded_trace_capture",
        "stage_B_gate_passed": stage_b_passed,
        "status": status,
        "teacher_forced": True,
        "capture_schedule": "1;4;16;64;128",
        "captured_positions": "unavailable_not_executed",
        "backend_path": backend.relative_to(work).as_posix(),
        "backend_present": backend.is_file(),
        "corpus_present": corpus.is_file(),
        "test_payload_opened": False,
        "blocker": blocker,
    }
    table = run_dir / "tables" / "expanded_trace_capture.csv"
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    summary: dict[str, object] = {
        "schema": "rankbounds-multilayer-expanded-trace-controller-v1",
        "status": status,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage_B_gate_passed": stage_b_passed,
        "teacher_forced": True,
        "capture_schedule": [1, 4, 16, 64, 128],
        "captured_positions": "unavailable_not_executed",
        "test_opened": False,
        "blocker": blocker,
    }
    _write_json(run_dir / "summary.json", summary)
    _write_json(
        run_dir / "resolved_config.json",
        json.loads((work / "config" / "trace_plan.json").read_text(encoding="utf-8")),
    )
    _write_json(
        run_dir / "provenance.json",
        {
            "stage_B_summary_sha256": (
                hashlib.sha256(stage_b_path.read_bytes()).hexdigest()
                if stage_b_path.is_file()
                else "unavailable_stage_not_complete"
            ),
            "source_trace_modified": False,
            "test_payload_opened": False,
        },
    )
    (run_dir / "STATUS.md").write_text(f"# Status\n\n`{status}`.\n", encoding="utf-8")
    (run_dir / "REPORT.md").write_text(
        "# Expanded trace capture\n\n"
        f"Status: `{status}`. {blocker}. No source trace or held-out payload was opened.\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.work_dir.resolve()), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
