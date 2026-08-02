"""Fail-closed freeze and held-out authorization controls."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def freeze(work: Path) -> dict[str, object]:
    stage_a_path = work / "runs" / "float16_final_down" / "summary.json"
    stage_b_path = work / "runs" / "final_moe_scope_sweep" / "summary.json"
    stage_a = _json(stage_a_path) if stage_a_path.is_file() else None
    stage_b = _json(stage_b_path) if stage_b_path.is_file() else None
    checks = {
        "stage_A_complete_and_passed": bool(
            stage_a
            and stage_a.get("status") == "complete"
            and stage_a.get("stage_A_gate_passed") is True
        ),
        "stage_B_complete_and_passed": bool(
            stage_b
            and stage_b.get("status") == "complete"
            and stage_b.get("stage_B_gate_passed") is True
        ),
        "deployable_suffix_depth_at_least_4": False,
        "fresh_heldout_payload_frozen": False,
    }
    # The requested primary claim requires useful genuine multi-layer evidence;
    # this controller cannot silently freeze a final-layer-only point.
    allowed = all(checks.values())
    payload: dict[str, object] = {
        "schema": "rankbounds-multilayer-frozen-operating-point-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "frozen": allowed,
        "authorized": False,
        "test_opened": False,
        "gate_checks": checks,
        "reason": (
            "all freeze checks passed; separate single-use authorization is still required"
            if allowed
            else "No genuine multilayer operating point passed every applicable gate."
        ),
        "stage_A_summary_sha256": (
            hashlib.sha256(stage_a_path.read_bytes()).hexdigest()
            if stage_a_path.is_file()
            else "unavailable_not_complete"
        ),
        "stage_B_summary_sha256": (
            hashlib.sha256(stage_b_path.read_bytes()).hexdigest()
            if stage_b_path.is_file()
            else "unavailable_not_complete"
        ),
    }
    _write(work / "config" / "frozen_operating_point.json", payload)
    return payload


def heldout(work: Path) -> dict[str, object]:
    frozen = _json(work / "config" / "frozen_operating_point.json")
    authorization = _json(work / "config" / "fresh_heldout_authorization.json")
    if frozen.get("frozen") is not True or frozen.get("authorized") is not True:
        raise RuntimeError("held-out access denied: operating point is not frozen and authorized")
    if authorization.get("authorization_state") != "AUTHORIZED_SINGLE_USE":
        raise RuntimeError("held-out access denied: no single-use authorization")
    raise RuntimeError("held-out runner intentionally unavailable without a frozen fresh payload")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("freeze", "heldout"))
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    work = args.work_dir.resolve()
    if args.command == "freeze":
        print(json.dumps(freeze(work), indent=2, sort_keys=True))
        return 0
    try:
        heldout(work)
    except RuntimeError as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc), "test_opened": False}, indent=2))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
