"""Designated Gate-A1 decision after the PRE_GATE_A_DIAGNOSTIC.

This orchestration file is intentionally outside the source files bound by the
Gate-A1 freeze.  It calls the frozen evaluator without changing its thresholds,
fixtures, negative controls, boundary mapping, or decision rule, and retains
the complete boundary inventory in the JSON prerequisite required by A2.
"""

from __future__ import annotations

import json

try:
    from .common import (
        SOURCE_DIR,
        WORK_DIR,
        ContractError,
        read_json,
        scaffold_run,
        sha256_file,
        write_csv,
        write_json,
        write_text,
    )
    from .gate_a1 import evaluate_genuine_replay, verify_freeze
except ImportError:
    from common import (  # type: ignore
        SOURCE_DIR,
        WORK_DIR,
        ContractError,
        read_json,
        scaffold_run,
        sha256_file,
        write_csv,
        write_json,
        write_text,
    )
    from gate_a1 import evaluate_genuine_replay, verify_freeze  # type: ignore


RUN_ID = "gate-a1-genuine-20260802-03-post-diagnostic"
DIAGNOSTIC_SUMMARY = (
    WORK_DIR
    / "runs"
    / "pre_gate_a_k2_diagnostic"
    / "pre-gate-a-k2-genuine-20260802-01"
    / "summary.json"
)
FREEZE_PATH = (
    WORK_DIR / "provenance" / "gate_a1_freeze_corrected_bookkeeping.json"
)
RUN_DIR = WORK_DIR / "runs" / "gate_a1_genuine_post_diagnostic"


def run() -> dict[str, object]:
    freeze = read_json(FREEZE_PATH)
    verify_freeze(freeze)
    if not DIAGNOSTIC_SUMMARY.is_file():
        raise ContractError(
            "designated Gate-A1 decision requires PRE_GATE_A_DIAGNOSTIC first"
        )
    diagnostic = read_json(DIAGNOSTIC_SUMMARY)
    if (
        diagnostic.get("evidence_grade") != "PRE_GATE_A_DIAGNOSTIC"
        or diagnostic.get("scientific_use_authorized") is not False
        or diagnostic.get("held_out_opened") is not False
    ):
        raise ContractError("pre-Gate-A diagnostic evidence boundary differs")
    result = evaluate_genuine_replay(
        SOURCE_DIR
        / "runs"
        / "k2_replay"
        / "genuine-20260802-07"
        / "summary.json",
        FREEZE_PATH,
        run_id=RUN_ID,
    )
    result["designated_scientific_decision_after_pre_gate_diagnostic"] = True
    result["pre_gate_diagnostic_summary_sha256"] = sha256_file(
        DIAGNOSTIC_SUMMARY
    )
    if result["gate_a1_pass"] is not True:
        raise ContractError("designated post-diagnostic Gate-A1 decision failed")
    rows = result["boundary_rows"]
    if not isinstance(rows, list) or not rows:
        raise ContractError("Gate-A1 boundary inventory is empty")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    scaffold_run(RUN_DIR)
    write_csv(WORK_DIR / "artifacts" / "replay_boundary_agreement.csv", fields, rows)
    write_csv(RUN_DIR / "tables" / "replay_boundary_agreement.csv", fields, rows)
    write_json(RUN_DIR / "summary.json", result)
    write_json(
        RUN_DIR / "resolved_config.json",
        read_json(WORK_DIR / "config" / "gate_a1.json"),
    )
    write_json(
        RUN_DIR / "provenance.json",
        {
            "freeze_file_sha256": sha256_file(FREEZE_PATH),
            "freeze_content_sha256": freeze["freeze_content_sha256"],
            "pre_gate_diagnostic_summary_sha256": sha256_file(
                DIAGNOSTIC_SUMMARY
            ),
            "heldout_opened": False,
        },
    )
    write_text(
        RUN_DIR / "STATUS.md",
        "# Status\n\nGate A1: `pass`. This designated decision ran after the "
        "strictly labelled PRE_GATE_A_DIAGNOSTIC. Held-out data remained closed.\n",
    )
    write_text(
        RUN_DIR / "REPORT.md",
        "# Designated post-diagnostic Gate A1 decision\n\nEvery genuine boundary "
        "passed its pre-frozen operation-specific envelope and every negative "
        "semantic control was rejected. The complete boundary inventory is retained "
        "in `summary.json` for A2 authentication.\n",
    )
    return result


def main() -> int:
    result = run()
    print(json.dumps({key: value for key, value in result.items() if key != "boundary_rows"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
