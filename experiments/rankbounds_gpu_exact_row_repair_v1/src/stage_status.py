"""Fail-closed run artifacts for experiment stages that cannot be executed.

This module never synthesizes measurements.  It creates the complete run
directory contract and fills every required table with an explicit
``UNAVAILABLE_NOT_RUN`` row so that an unavailable stage cannot be mistaken
for a successful run with zero failures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

try:
    from .common import (
        EXPECTED_MODEL_SHA256,
        SOURCE_BRANCH,
        SOURCE_COMMIT,
        WORK_DIR,
        make_run_directory,
        utc_now,
        write_json,
        write_text,
    )
    from .reporting import scaffold_required_tables
except ImportError:
    from common import (  # type: ignore
        EXPECTED_MODEL_SHA256,
        SOURCE_BRANCH,
        SOURCE_COMMIT,
        WORK_DIR,
        make_run_directory,
        utc_now,
        write_json,
        write_text,
    )
    from reporting import scaffold_required_tables  # type: ignore


UNAVAILABLE_STATUS = "UNAVAILABLE_NOT_RUN"


def write_unavailable_run(
    *,
    category: str,
    run_id: str,
    stage: str,
    reason: str,
) -> Path:
    """Create an honest, complete, non-scientific run record."""

    if not category or not run_id or not stage or not reason:
        raise ValueError("category, run_id, stage, and reason must be non-empty")
    if any(part in {"", ".", ".."} for part in Path(category).parts):
        raise ValueError("category must be a relative run category")
    if Path(category).is_absolute() or Path(run_id).name != run_id:
        raise ValueError("category and run_id must remain below WORK_DIR/runs")

    intended_run_dir = WORK_DIR / "runs" / category / run_id
    if intended_run_dir.exists():
        summary_path = intended_run_dir / "summary.json"
        if not summary_path.is_file():
            if any(intended_run_dir.iterdir()):
                raise RuntimeError(
                    "refusing to relabel a nonempty incomplete run as unavailable: "
                    f"{intended_run_dir}"
                )
        else:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            if existing.get("status") != UNAVAILABLE_STATUS:
                raise RuntimeError(
                    "refusing to overwrite a run containing a scientific or different status: "
                    f"{intended_run_dir}"
                )
    run_dir = make_run_directory(category, run_id)
    captured_utc = utc_now()
    resolved = {
        "schema": "rankbounds-unavailable-stage-config-v1",
        "run_id": run_id,
        "stage": stage,
        "status": UNAVAILABLE_STATUS,
        "reason": reason,
        "source_branch": SOURCE_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "heldout_opened": False,
    }
    provenance = {
        "schema": "rankbounds-unavailable-stage-provenance-v1",
        "captured_utc": captured_utc,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "trace_sha256": "UNAVAILABLE",
        "scientific_inputs_opened": False,
        "scientific_arithmetic_executed": False,
        "heldout_opened": False,
    }
    summary = {
        "schema": "rankbounds-unavailable-stage-summary-v1",
        "run_id": run_id,
        "stage": stage,
        "status": UNAVAILABLE_STATUS,
        "decision": "BLOCKED",
        "reason": reason,
        "scientific_result_claimed": False,
        "numeric_zero_imputed": False,
        "heldout_opened": False,
    }

    write_json(run_dir / "resolved_config.json", resolved)
    write_json(run_dir / "provenance.json", provenance)
    write_json(run_dir / "summary.json", summary)
    scaffold_required_tables(
        run_dir / "tables",
        run_id=run_id,
        reason=reason,
        preserve_observations=True,
    )
    write_text(
        run_dir / "STATUS.md",
        f"# {stage}\n\nStatus: `{UNAVAILABLE_STATUS}`\n\nReason: {reason}\n",
    )
    write_text(
        run_dir / "REPORT.md",
        "# Stage report\n\n"
        f"The `{stage}` stage was not executed. Its decision is `BLOCKED`.\n\n"
        f"Reason: {reason}\n\n"
        "No scientific measurement or numeric zero is claimed by this run.\n",
    )
    write_json(run_dir / "failures" / "UNAVAILABLE_NOT_RUN.json", summary)
    write_text(
        run_dir / "logs" / "stage_status.log",
        f"{captured_utc} {UNAVAILABLE_STATUS} {stage}: {reason}\n",
    )
    write_text(
        run_dir / "checkpoints" / "README.md",
        "No checkpoint exists because this stage was not run.\n",
    )
    write_text(
        run_dir / "plots" / "README.md",
        "No plot exists because this stage was not run.\n",
    )
    return run_dir


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    run_dir = write_unavailable_run(
        category=args.category,
        run_id=args.run_id,
        stage=args.stage,
        reason=args.reason,
    )
    print(
        json.dumps(
            {
                "status": UNAVAILABLE_STATUS,
                "decision": "BLOCKED",
                "run_dir": str(run_dir),
                "reason": args.reason,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
