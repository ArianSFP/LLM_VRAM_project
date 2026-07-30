"""Fail-closed stage gates for unsupported certificate levels.

These entry points create complete, resumable run records when a later
experimental stage is scientifically blocked.  They never turn a missing
certificate into a measured zero and never assign an evidence grade to a
blocker record.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Sequence


WORK_DIR = Path(__file__).resolve().parents[1]
MODEL_SHA256 = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)
RUN_SUBDIRECTORIES = (
    "tables",
    "plots",
    "checkpoints",
    "logs",
    "failures",
    "hard_cases",
)


def _canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.partial.{os.getpid()}")
    with temporary.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_bytes(path, _canonical_bytes(value))


def _atomic_text(path: Path, value: str) -> None:
    _atomic_bytes(path, value.encode("utf-8"))


def _safe_run_dir(run_id: str) -> Path:
    if not run_id or any(
        character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
        for character in run_id
    ):
        raise ValueError("run-id contains unsafe characters")
    target = (WORK_DIR / "runs" / run_id).resolve()
    target.relative_to(WORK_DIR.resolve())
    return target


def _read_gap() -> tuple[Path, dict[str, Any]]:
    path = WORK_DIR / "provenance" / "final_head_backend_gap.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("whole_suffix_grade_c_authorized") is not False:
        raise ValueError(
            "stage blocker is stale: final-head provenance no longer says blocked"
        )
    return path, value


def _create_run(
    run_id: str,
    *,
    stage: str,
    requested_scopes: Sequence[str],
    reason: str,
    first_unsupported_operation: str,
) -> Path:
    target = _safe_run_dir(run_id)
    if target.exists():
        raise FileExistsError(
            f"immutable stage run already exists; choose a new run-id: {target}"
        )
    for name in RUN_SUBDIRECTORIES:
        (target / name).mkdir(parents=True, exist_ok=False)

    gap_path, gap = _read_gap()
    resolved = {
        "schema": "rankbounds-token-certification-blocked-stage-config-v1",
        "run_id": run_id,
        "stage": stage,
        "requested_scopes": list(requested_scopes),
        "model_sha256": MODEL_SHA256,
        "strict_certificate_slack": True,
        "full_vocabulary_required": True,
        "stop_at_first_unsupported_operation": True,
    }
    provenance = {
        "schema": "rankbounds-token-certification-blocked-stage-provenance-v1",
        "run_id": run_id,
        "model_sha256": MODEL_SHA256,
        "final_head_backend_gap": str(gap_path.resolve()),
        "final_head_backend_gap_sha256": _sha256_file(gap_path),
        "whole_suffix_grade_c_authorized": gap[
            "whole_suffix_grade_c_authorized"
        ],
    }
    summary = {
        "schema": "rankbounds-token-certification-blocked-stage-summary-v1",
        "run_id": run_id,
        "status": "scientifically_blocked",
        "stage": stage,
        "evidence_grade": None,
        "result_rows": 0,
        "certificate_claim": False,
        "certification_rate": {
            "status": "unavailable",
            "reason": reason,
        },
        "false_certificate_count": {
            "status": "unavailable",
            "reason": "the blocked stage issued no certificate decisions",
        },
        "first_unsupported_operation": first_unsupported_operation,
        "requested_scopes": list(requested_scopes),
    }
    _atomic_json(target / "resolved_config.json", resolved)
    _atomic_json(target / "provenance.json", provenance)
    _atomic_json(target / "summary.json", summary)

    with (target / "blocked_stage_results.csv").open(
        "x", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "run_id",
                "stage",
                "requested_scope",
                "status",
                "evidence_grade",
                "certificate_claim",
                "first_unsupported_operation",
                "reason",
            ),
            lineterminator="\n",
        )
        writer.writeheader()
        for scope in requested_scopes:
            writer.writerow(
                {
                    "run_id": run_id,
                    "stage": stage,
                    "requested_scope": scope,
                    "status": "scientifically_blocked",
                    "evidence_grade": "",
                    "certificate_claim": False,
                    "first_unsupported_operation": first_unsupported_operation,
                    "reason": reason,
                }
            )

    status = (
        "# Run status\n\n"
        "Status: `scientifically_blocked`\n\n"
        f"Stage: `{stage}`\n\n"
        f"First unsupported operation: {first_unsupported_operation}\n\n"
        "No certificate decision or certification-rate measurement was issued.\n"
    )
    report = (
        "# Blocked stage report\n\n"
        f"Run: `{run_id}`\n\n"
        f"Requested stage: `{stage}`\n\n"
        f"{reason}\n\n"
        "The stop rule was applied before this stage could generate a result. "
        "Missing certification evidence is unavailable, not zero. No evidence "
        "grade is attached because this is a blocker record rather than an "
        "experimental result.\n"
    )
    blocker = (
        "# Build blocker\n\n"
        f"Stage `{stage}` is blocked at: {first_unsupported_operation}.\n\n"
        f"{reason}\n\n"
        "Resume only after `provenance/final_head_backend_gap.json` is replaced "
        "by a tested analytical contract covering the complete final suffix.\n"
    )
    _atomic_text(target / "STATUS.md", status)
    _atomic_text(target / "REPORT.md", report)
    _atomic_text(target / "BUILD_BLOCKER.md", blocker)
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rankbounds-stage-control")
    parser.add_argument(
        "stage", choices=("final-moe", "suffix-depth", "cpu-repair-relay")
    )
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)

    gap_path, gap = _read_gap()
    del gap_path
    preceding = tuple(map(str, gap.get("preceding_unproved_operations", ())))
    first_head = str(
        gap["first_unsupported_final_head_operation"]["operation"]
    )
    first = (
        "preceding analytical contract absent for "
        + "; ".join(preceding)
        + f"; first known unsupported final-head operation: {first_head}"
    )
    if args.stage == "final-moe":
        scopes = (
            "down_only",
            "gate_only",
            "up_only",
            "gate_up_exact_down",
            "gate_up_down",
        )
        reason = (
            "Level 4 was not opened because the preceding whole-token Level 3 "
            "contract is blocked. Projection-local Q8 bounds do not cover the "
            "pinned final RMSNorm and uncertain-state Q8 output head."
        )
    elif args.stage == "suffix-depth":
        scopes = ("final_1_block", "final_2_blocks", "final_4_blocks", "final_8_blocks")
        reason = (
            "The progressive stop rule forbids deeper suffix propagation before "
            "a useful and sound final-down whole-token certificate exists. "
            "Attention, normalization, routing, and state operations at deeper "
            "boundaries are therefore not silently replaced by nominal VJPs."
        )
    else:
        scopes = ("speculative_depth_1", "speculative_depth_2", "speculative_depth_4", "speculative_depth_8")
        reason = (
            "No valid whole-token certificate is available to race against the "
            "authoritative verifier, so time-to-certificate, early emission, and "
            "exact-state catch-up cannot be measured without fabricating a "
            "certificate event. Existing exact capture timings remain separate "
            "low-memory NVMe baseline measurements."
        )
    target = _create_run(
        args.run_id,
        stage=args.stage,
        requested_scopes=scopes,
        reason=reason,
        first_unsupported_operation=first,
    )
    print(
        json.dumps(
            {
                "run_dir": str(target),
                "status": "scientifically_blocked",
                "first_unsupported_operation": first,
                "preceding_unproved_operations": list(preceding),
                "first_known_unsupported_final_head_operation": first_head,
            },
            indent=2,
        )
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
