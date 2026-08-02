"""State-continuity mathematics and accounting-only replay diagnostics."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

try:
    from .suffix_certificate import (
        StageAuthenticationError,
        authenticate_stage_a,
        authenticated_k1_metrics,
    )
except ImportError:  # pragma: no cover - direct script execution
    from suffix_certificate import (  # type: ignore
        StageAuthenticationError,
        authenticate_stage_a,
        authenticated_k1_metrics,
    )


FINAL_DOWN_Q8_REPLAY_BYTES = 8_912_896
REPLAY_DEPTHS = (1, 2, 4, 8, 16)
EVIDENCE_NOT_APPLICABLE = "NOT_APPLICABLE"


@dataclass(frozen=True)
class ReplayAccounting:
    chain_depth: int
    proof_bytes_per_token: float
    exact_replay_bytes: float
    average_bytes_per_token: float


def periodic_replay_accounting(
    proof_bytes_per_token: float, exact_replay_bytes: float, chain_depth: int
) -> ReplayAccounting:
    if proof_bytes_per_token < 0.0 or exact_replay_bytes < 0.0 or chain_depth <= 0:
        raise ValueError("traffic must be nonnegative and chain depth positive")
    return ReplayAccounting(
        chain_depth,
        float(proof_bytes_per_token),
        float(exact_replay_bytes),
        float(proof_bytes_per_token + exact_replay_bytes / chain_depth),
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def emit_capability(work_dir: Path) -> dict[str, Any]:
    experiment = json.loads((work_dir / "config" / "experiment.json").read_text(encoding="utf-8"))
    trace = json.loads((work_dir / "runs" / "trace_capability_audit" / "summary.json").read_text(encoding="utf-8"))
    depths = REPLAY_DEPTHS
    stage_a_metrics: dict[str, Any] | None = None
    stage_a_authentication = "PENDING"
    stage_a_authentication_error = ""
    try:
        stage_a = authenticate_stage_a(work_dir)
        if stage_a is not None:
            stage_a_metrics = authenticated_k1_metrics(stage_a, scope="down_only")
            stage_a_authentication = "AUTHENTICATED_COMPLETE"
    except StageAuthenticationError as exc:
        # A present but inconsistent result is never consumed.  The accounting
        # table stays unavailable and records the fail-closed reason.
        stage_a_authentication = "AUTHENTICATION_FAILED"
        stage_a_authentication_error = str(exc)
    common = {
        "run_id": "state_continuity",
        "source_commit": experiment["source_commit"],
        "model_sha": experiment["model_sha256"],
        "trace_sha": trace["trace_corpus_aggregate_sha256"],
        "split": "validation_capability",
        "sequence": "aggregate",
        "token_position": "not_executed",
        "candidate": "not_executed",
        "competitor_count": "not_executed",
        "evidence_grade": EVIDENCE_NOT_APPLICABLE,
        "suffix_depth": "not_applicable",
        "uncertainty_scope": "state_continuity",
        "layer": "all_suffix_layers",
        "projection": "hidden_and_kv_state",
        "expert": "selected_8",
        "basis": "not_selected",
        "rank": "not_selected",
        "landmark_count": "not_selected",
        "storage_budget": "not_selected",
        "precision_stage": "not_executed",
        "complete_vocabulary_status": "not_applicable_state_diagnostic",
        "containment_status": "not_evaluated",
        "test_opened_status": False,
    }
    state_rows = []
    replay_rows = []
    for depth in depths:
        if depth == 1:
            status = "available_after_executed_K1_suffix"
            reason = "an exact checkpoint can start one token, but current proof does not restore exact hidden/KV state"
        else:
            status = "blocked_missing_rigorous_recurrent_state_propagation"
            reason = "no multilayer attention/GDN/KV trace or certified recurrent-state transformer is available"
        state_rows.append(
            {
                **common,
                "chain_depth": depth,
                "status": status,
                "reason": reason,
                "hidden_state_centre_error": "unavailable_not_executed",
                "hidden_state_radius": "unavailable_not_executed",
                "attention_kv_uncertainty": "unavailable_not_executed",
                "route_uncertainty": "unavailable_not_executed",
                "token_certificate_slack": "unavailable_not_executed",
            }
        )
        replay_common = {
            **common,
            "chain_depth": depth,
            "accounting_only": True,
            "accounting_scope": "final_down_local_periodic_replay",
            "replay_baseline": "complete_Q8_selected_final_down",
            "whole_model_backend_performance": False,
            "rigorous_H_gt_1_state_propagation": False,
            "multilayer_suffix_saving": False,
            "source_stage": "float16_final_down",
            "source_stage_authentication": stage_a_authentication,
        }
        if stage_a_metrics is not None:
            replay = periodic_replay_accounting(
                float(stage_a_metrics["median_proof_bytes"]),
                float(FINAL_DOWN_Q8_REPLAY_BYTES),
                depth,
            )
            replay_rows.append(
                {
                    **replay_common,
                    "status": "accounting_only_final_down_local",
                    "proof_bytes_per_token": replay.proof_bytes_per_token,
                    "exact_replay_bytes": replay.exact_replay_bytes,
                    "average_bytes_per_token": replay.average_bytes_per_token,
                    "formula": "proof_bytes_per_token + exact_replay_bytes / H",
                    "unavailable_reason": "",
                }
            )
        else:
            replay_rows.append(
                {
                    **replay_common,
                    "status": "unavailable_stage_A_not_authenticated",
                    "proof_bytes_per_token": "unavailable",
                    "exact_replay_bytes": "unavailable",
                    "average_bytes_per_token": "unavailable",
                    "formula": "proof_bytes_per_token + exact_replay_bytes / H",
                    "unavailable_reason": (
                        stage_a_authentication_error
                        if stage_a_authentication_error
                        else "Stage A has not completed"
                    ),
                }
            )
    run_dir = work_dir / "runs" / "state_continuity"
    for child in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / child).mkdir(parents=True, exist_ok=True)
    _write_csv(run_dir / "tables" / "state_continuity.csv", state_rows)
    _write_csv(run_dir / "tables" / "replay_accounting.csv", replay_rows)
    summary = {
        "schema": "rankbounds-state-continuity-capability-v1",
        "status": "blocked_beyond_single_exact_checkpoint",
        "token_decision_exactness": "final-down primitive only; later stages pending",
        "hidden_state_exactness": False,
        "kv_state_exactness": False,
        "numeric_chain_results": False,
        "numeric_accounting_results": stage_a_metrics is not None,
        "accounting_scope": "final_down_local_periodic_replay",
        "accounting_evidence_grade": EVIDENCE_NOT_APPLICABLE,
        "accounting_is_whole_model_backend_performance": False,
        "accounting_is_rigorous_H_gt_1_state_propagation": False,
        "stage_A_authentication": stage_a_authentication,
        "stage_A_authentication_error": stage_a_authentication_error,
        "selected_median_proof_bytes": (
            stage_a_metrics["median_proof_bytes"]
            if stage_a_metrics is not None
            else "unavailable"
        ),
        "complete_Q8_final_down_replay_bytes": FINAL_DOWN_Q8_REPLAY_BYTES,
        "replay_depths": list(depths),
        "test_opened": False,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "resolved_config.json").write_text((work_dir / "config" / "state_continuity.json").read_text(encoding="utf-8"), encoding="utf-8")
    (run_dir / "provenance.json").write_text(json.dumps({"source_commit": experiment["source_commit"], "model_sha256": experiment["model_sha256"], "trace_sha256": trace["trace_corpus_aggregate_sha256"], "test_payload_opened": False}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "STATUS.md").write_text("# Status\n\nState-continuity evidence is blocked beyond one exact checkpoint. No hidden/KV exactness is claimed.\n", encoding="utf-8")
    accounting_sentence = (
        "The periodic replay table uses the authenticated Stage-A selected median "
        f"and the {FINAL_DOWN_Q8_REPLAY_BYTES:,}-byte complete-Q8 final-down "
        "baseline for H in {1,2,4,8,16}."
        if stage_a_metrics is not None
        else "Periodic replay inputs are unavailable because Stage A is not authenticated."
    )
    (run_dir / "REPORT.md").write_text(
        "# State continuity\n\nA token decision certificate does not produce an exact hidden or KV state. "
        "H=1 can begin from an exact checkpoint once the relevant suffix stage is "
        "executed. H>1 is not evaluated rigorously because the corpus lacks "
        "multilayer attention/GDN/KV states and no operation-complete recurrent "
        "uncertainty transformer exists. "
        + accounting_sentence
        + " This is final-down-local accounting only, not whole-model/backend "
        "performance, rigorous H>1 state propagation, or a measured multilayer "
        "suffix saving.\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(emit_capability(args.work_dir.resolve()), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
