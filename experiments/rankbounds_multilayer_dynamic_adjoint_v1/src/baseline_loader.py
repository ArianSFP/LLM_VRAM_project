"""Authenticate the scientific baseline inherited by this experiment.

This module intentionally reads aggregate source summaries only.  It does not
open any train, validation, or test tensor payload.  The source experiment's
held-out ledger is reported exactly as found: the operational claim was
consumed, but the failed runner materialised zero scientific test positions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Iterable, Mapping


SCHEMA = "rankbounds-multilayer-baseline-v1"
RUN_ID = "baseline_reproduction"
SOURCE_BRANCH = "agent/rankbounds-adaptive-survivor-refinement-v1"
SOURCE_RELATIVE = Path("experiments/rankbounds_adaptive_survivor_refinement_v1")
MODEL_SHA256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"

INPUT_RELATIVES = {
    "split_manifest": "config/split_manifest.json",
    "validation_selection": "runs/final_report/validation_summary.json",
    "fixed_width_summary": "runs/fixed_widths/summary.json",
    "fixed_width_table": "runs/fixed_widths/tables/fixed_width_cascade.csv",
    "repair_baselines": "runs/proof_byte_audit/tables/exact_repair_baselines.csv",
    "compact_norm_summary": "runs/norm_encoding_pilot/summary.json",
    "compact_norm_table": "runs/norm_encoding_pilot/tables/norm_encoding_results.csv",
    "frozen_test_summary": "runs/frozen_test/summary.json",
    "frozen_test_table": "runs/frozen_test/tables/test_results.csv",
}


class BaselineAuthenticationError(RuntimeError):
    """Raised when an inherited scientific fact fails authentication."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise BaselineAuthenticationError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def atomic_json(path: Path, value: Any) -> None:
    atomic_text(path, canonical_json(value))


def git(repo: Path, *arguments: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", "-c", f"safe.directory={repo.as_posix()}", *arguments],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and result.returncode:
        raise BaselineAuthenticationError(
            f"git {' '.join(arguments)} failed: {result.stderr.strip()}"
        )
    return result


def _load_json(path: Path) -> Mapping[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    require(isinstance(value, dict), f"expected JSON object: {path}")
    return value


def _manifest_map(work_dir: Path) -> dict[str, Mapping[str, Any]]:
    before_path = work_dir / "provenance" / "source_before.json"
    require(before_path.is_file(), "source_before.json is required before baseline authentication")
    before = _load_json(before_path)
    rows = before.get("files")
    require(isinstance(rows, list), "source_before.json has no file manifest")
    return {
        str(row["relative_path"]).replace("\\", "/"): row
        for row in rows
        if isinstance(row, dict) and "relative_path" in row
    }


def authenticate_inputs(
    repo: Path, work_dir: Path, source_dir: Path
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    experiment = _load_json(work_dir / "config" / "experiment.json")
    expected_commit = str(experiment["source_commit"])
    resolved = git(repo, "rev-parse", SOURCE_BRANCH).stdout.strip()
    require(resolved == expected_commit, "source branch moved after workspace bootstrap")
    require(source_dir.resolve() == (repo / SOURCE_RELATIVE).resolve(), "source path mismatch")
    require(source_dir.is_dir(), "source experiment missing")

    tracked = git(
        repo,
        "diff",
        "--quiet",
        expected_commit,
        "--",
        SOURCE_RELATIVE.as_posix(),
        check=False,
    )
    require(tracked.returncode == 0, "tracked source experiment differs from resolved source commit")

    before_files = _manifest_map(work_dir)
    values: dict[str, Any] = {}
    provenance: list[dict[str, Any]] = []
    for name, relative in INPUT_RELATIVES.items():
        path = (source_dir / relative).resolve(strict=True)
        require(source_dir.resolve() in path.parents, f"source path escaped source root: {relative}")
        repo_relative = path.relative_to(repo).as_posix()
        require(repo_relative in before_files, f"input absent from before-manifest: {repo_relative}")
        observed_sha = sha256_file(path)
        expected_sha = str(before_files[repo_relative]["sha256"])
        require(observed_sha == expected_sha, f"scientific input changed: {repo_relative}")
        if path.suffix.lower() == ".json":
            values[name] = _load_json(path)
        else:
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                values[name] = list(csv.DictReader(stream))
        provenance.append(
            {
                "name": name,
                "relative_path": repo_relative,
                "bytes": path.stat().st_size,
                "sha256": observed_sha,
                "access": "authenticated_aggregate_source_artifact",
                "trace_payload_deserialised": False,
                "test_payload_deserialised": False,
            }
        )
    return values, provenance, resolved


def _fact(metric: str, expected: Any, observed: Any, source: str) -> dict[str, Any]:
    require(observed == expected, f"baseline mismatch for {metric}: {observed!r} != {expected!r}")
    return {
        "metric": metric,
        "expected": expected,
        "observed": observed,
        "status": "pass",
        "evidence_grade": "authenticated_source_result",
        "source": source,
    }


def _single(rows: Iterable[Mapping[str, Any]], key: str, value: str) -> Mapping[str, Any]:
    matches = [row for row in rows if str(row.get(key)) == value]
    require(len(matches) == 1, f"expected one row where {key}={value}; observed {len(matches)}")
    return matches[0]


def reproduce(values: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    split = values["split_manifest"]
    selection = values["validation_selection"]
    fixed = values["fixed_width_summary"]
    fixed_table = values["fixed_width_table"]
    baselines = values["repair_baselines"]
    compact = values["compact_norm_summary"]
    compact_table = values["compact_norm_table"]
    frozen = values["frozen_test_summary"]
    frozen_table = values["frozen_test_table"]

    require(fixed.get("status") == "complete", "fixed-width source run is incomplete")
    require(selection.get("status") == "complete", "validation selection is incomplete")
    require(compact.get("status") == "complete", "compact-norm pilot is incomplete")
    require(frozen.get("status") == "complete_technical_failure_pre_payload_import", "held-out failure status changed")
    require(selection.get("model_sha") == fixed.get("model_sha256") == compact.get("model_sha") == MODEL_SHA256,
            "model SHA chain differs")

    counts = {
        name: {"sequences": int(split[name]["sequences"]), "positions": int(split[name]["positions"])}
        for name in ("train", "validation", "test")
    }
    facts = [
        _fact(
            "corpus_counts",
            {
                "train": {"sequences": 8, "positions": 64},
                "validation": {"sequences": 4, "positions": 32},
                "test": {"sequences": 4, "positions": 32},
            },
            counts,
            "config/split_manifest.json",
        ),
        _fact("whole_sequence_split_isolation", True, bool(split["whole_sequence_isolation"]),
              "config/split_manifest.json"),
    ]

    width_summary = _single(fixed["width_summaries"], "starting_width", "512")
    width_csv = _single(fixed_table, "starting_width", "512")
    expected_width = {
        "positions": 32,
        "correct_candidates": 31,
        "conditional_certification": 1.0,
        "unconditional_certification": 0.96875,
        "first_coarse": 2,
        "first_D4": 27,
        "first_D6": 2,
        "first_exact_D": 0,
        "exact_D_fallback": 1,
        "unresolved_correct": 0,
        "containment_failures": 0,
        "false_certificates": 0,
    }
    observed_width = {
        "positions": int(width_summary["positions"]),
        "correct_candidates": int(width_summary["correct_candidates"]),
        "conditional_certification": float(width_summary["conditional_final_rate"]),
        "unconditional_certification": float(width_summary["unconditional_final_rate"]),
        "first_coarse": int(width_summary["coarse_certificates"]),
        "first_D4": int(width_summary["first_certified_D4"]),
        "first_D6": int(width_summary["first_certified_D6"]),
        "first_exact_D": int(width_summary["first_certified_exact_D"]),
        "exact_D_fallback": int(width_summary["exact_D_fallback_positions"]),
        "unresolved_correct": int(width_summary["unresolved_correct_candidates"]),
        "containment_failures": int(width_summary["containment_failures"]),
        "false_certificates": int(width_summary["false_certificates"]),
    }
    # Independent table/summary cross-check catches stale or mixed aggregates.
    require(int(width_csv["first_certified_D4"]) == observed_width["first_D4"], "D4 table/summary mismatch")
    require(float(width_csv["total_logical_p50"]) == float(width_summary["total_logical_p50"]),
            "traffic table/summary mismatch")
    facts.extend(
        [
            _fact("validation_candidate_agreement",
                  {"correct": 31, "positions": 32, "rate": 0.96875},
                  {"correct": observed_width["correct_candidates"], "positions": observed_width["positions"],
                   "rate": observed_width["unconditional_certification"]},
                  "runs/fixed_widths/summary.json"),
            _fact("float32_width512_complete_cascade", expected_width, observed_width,
                  "runs/fixed_widths/summary.json + tables/fixed_width_cascade.csv"),
            _fact("float32_width512_logical_traffic",
                  {"median": 7_965_216.0, "p95": 8_515_708.8},
                  {"median": float(width_summary["total_logical_p50"]),
                   "p95": float(width_summary["total_logical_p95"])},
                  "runs/fixed_widths/summary.json"),
        ]
    )

    six = _single(baselines, "economic_baseline", "complete_six_bit_final_down_residual")
    q8 = _single(baselines, "economic_baseline", "complete_q8_0_final_down")
    facts.append(
        _fact(
            "final_down_transfer_baselines",
            {"complete_six_bit_residual_bytes": 6_291_520, "complete_q8_bytes": 8_912_896},
            {"complete_six_bit_residual_bytes": int(six["logical_bytes"]),
             "complete_q8_bytes": int(q8["logical_bytes"])},
            "runs/proof_byte_audit/tables/exact_repair_baselines.csv",
        )
    )

    f16 = _single(compact["results"], "norm_encoding", "FLOAT16_UPWARD")
    f16_csv = _single(compact_table, "norm_encoding", "FLOAT16_UPWARD")
    expected_f16 = {
        "positions": 1,
        "values": 1_986_560,
        "decoded_underestimates": 0,
        "payload_ratio_to_float32": 0.5,
        "survivor_increase": 0,
    }
    observed_f16 = {
        "positions": 1,
        "values": int(f16["values_audited"]),
        "decoded_underestimates": int(f16["decode_underestimates"]),
        "payload_ratio_to_float32": float(f16["payload_ratio_to_float32"]),
        "survivor_increase": int(f16["coarse_survivor_increase"]),
    }
    require(int(f16_csv["decode_underestimates"]) == observed_f16["decoded_underestimates"],
            "FLOAT16 table/summary mismatch")
    facts.append(_fact("float16_upward_one_token_pilot", expected_f16, observed_f16,
                       "runs/norm_encoding_pilot/summary.json + tables/norm_encoding_results.csv"))

    heldout_row = frozen_table[0]
    heldout = {
        "operational_payload_read_claims": int(frozen["operational_payload_read_claims"]),
        "scientific_test_payload_materializations": int(frozen["scientific_test_payload_materializations"]),
        "test_positions_evaluated": int(frozen["test_positions_evaluated"]),
        "runner_exit_code": int(frozen["runner_exit_code"]),
        "status": str(frozen["test_result_status"]),
    }
    require(int(heldout_row["scientific_test_payload_materializations"]) == 0,
            "held-out table claims a scientific materialisation")
    facts.append(
        _fact(
            "source_frozen_heldout_attempt",
            {
                "operational_payload_read_claims": 1,
                "scientific_test_payload_materializations": 0,
                "test_positions_evaluated": 0,
                "runner_exit_code": 1,
                "status": "blocked_pre_payload_import",
            },
            heldout,
            "runs/frozen_test/summary.json + tables/test_results.csv",
        )
    )
    facts.append(_fact("containment_failures", 0, observed_width["containment_failures"],
                       "runs/fixed_widths/summary.json"))
    facts.append(_fact("false_certificates", 0, observed_width["false_certificates"],
                       "runs/fixed_widths/summary.json"))

    detail = {
        "counts": counts,
        "float32_width512": observed_width,
        "traffic": {
            "median_logical_bytes": float(width_summary["total_logical_p50"]),
            "p95_logical_bytes": float(width_summary["total_logical_p95"]),
        },
        "float16_one_token_pilot": observed_f16,
        "source_heldout_ledger": heldout,
    }
    return facts, detail


def write_metrics(path: Path, facts: Iterable[Mapping[str, Any]], source_commit: str) -> None:
    fields = [
        "run_id", "source_commit", "model_sha", "trace_sha", "split", "sequence",
        "token_position", "candidate", "competitor_count", "evidence_grade", "suffix_depth",
        "uncertainty_scope", "layer", "projection", "expert", "basis", "rank",
        "landmark_count", "storage_budget", "precision_stage", "complete_vocabulary_status",
        "containment_status", "test_opened_status", "metric", "expected", "observed",
        "status", "source",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for fact in facts:
            writer.writerow(
                {
                    "run_id": RUN_ID,
                    "source_commit": source_commit,
                    "model_sha": MODEL_SHA256,
                    "trace_sha": "not_opened_aggregate_source_authentication",
                    "split": "train_validation_aggregate",
                    "sequence": "aggregate",
                    "token_position": "aggregate",
                    "candidate": "runtime_shadow_top1",
                    "competitor_count": "complete_vocabulary_when_applicable",
                    "evidence_grade": fact["evidence_grade"],
                    "suffix_depth": 1,
                    "uncertainty_scope": "final_selected_routed_expert_down_only",
                    "layer": 39,
                    "projection": "down",
                    "expert": "selected_8",
                    "basis": "not_applicable",
                    "rank": "not_applicable",
                    "landmark_count": "not_applicable",
                    "storage_budget": "source_baseline",
                    "precision_stage": "D0_D4_D6_DEXACT",
                    "complete_vocabulary_status": "complete_0_through_248319_for_certificate_metrics",
                    "containment_status": "contained",
                    "test_opened_status": False,
                    "metric": fact["metric"],
                    "expected": json.dumps(fact["expected"], sort_keys=True, separators=(",", ":")),
                    "observed": json.dumps(fact["observed"], sort_keys=True, separators=(",", ":")),
                    "status": fact["status"],
                    "source": fact["source"],
                }
            )
    os.replace(temporary, path)


def run(repo: Path, work_dir: Path) -> dict[str, Any]:
    repo = repo.resolve(strict=True)
    work_dir = work_dir.resolve(strict=True)
    source_dir = repo / SOURCE_RELATIVE
    values, inputs, source_commit = authenticate_inputs(repo, work_dir, source_dir)
    facts, detail = reproduce(values)
    model_verification = _load_json(work_dir / "provenance" / "model_verification.json")
    require(model_verification.get("sha256") == MODEL_SHA256, "workspace model verification differs")
    require(model_verification.get("passed") is True, "workspace model was not verified")

    result = {
        "schema": SCHEMA,
        "status": "pass",
        "authentication_kind": "content_addressed_source_aggregate_reproduction",
        "independent_numerical_rerun": False,
        "source_branch": SOURCE_BRANCH,
        "source_commit": source_commit,
        "model_sha256": MODEL_SHA256,
        "trace_payloads_deserialised": 0,
        "test_payloads_deserialised": 0,
        "new_experiment_test_opened": False,
        "facts_passed": len(facts),
        "facts_failed": 0,
        "facts": facts,
        "detail": detail,
        "inputs": inputs,
    }

    run_dir = work_dir / "runs" / RUN_ID
    for child in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / child).mkdir(parents=True, exist_ok=True)
    atomic_json(work_dir / "artifacts" / "baseline_reproduction.json", result)
    atomic_json(run_dir / "summary.json", result)
    atomic_json(
        run_dir / "resolved_config.json",
        {
            "schema": "rankbounds-multilayer-baseline-config-v1",
            "source_branch": SOURCE_BRANCH,
            "source_commit": source_commit,
            "input_allowlist": sorted(INPUT_RELATIVES.values()),
            "test_payload_access_permitted": False,
        },
    )
    atomic_json(
        run_dir / "provenance.json",
        {
            "schema": "rankbounds-multilayer-baseline-provenance-v1",
            "inputs": inputs,
            "model_verification_sha256": sha256_file(work_dir / "provenance" / "model_verification.json"),
            "test_payload_files_read": 0,
        },
    )
    write_metrics(run_dir / "tables" / "baseline_metrics.csv", facts, source_commit)
    write_metrics(run_dir / "tables" / "baseline_reproduction.csv", facts, source_commit)
    atomic_text(
        run_dir / "STATUS.md",
        f"# Baseline reproduction\n\nPASS — {len(facts)}/{len(facts)} inherited facts authenticated. "
        "No trace payload was deserialised.\n",
    )
    atomic_text(
        run_dir / "REPORT.md",
        "# Baseline reproduction report\n\n"
        "The source baseline is authenticated from content-addressed aggregate artifacts. "
        "The selected FLOAT32 width-512 cascade certified 31/31 correct validation "
        "candidates (31/32 unconditionally), with 2 coarse, 27 D4, and 2 D6 first "
        "certifications, zero containment failures, and zero false certificates. "
        "Median/p95 logical traffic was 7,965,216/8,515,708.8 bytes.\n\n"
        "The FLOAT16_UPWARD evidence remains a one-position pilot: zero decoded "
        "underestimates, half the FLOAT32 payload, and no survivor increase. The source "
        "held-out runner failed before trace discovery and materialised zero scientific "
        "test positions; therefore no held-out statistic exists.\n",
    )
    for child in ("plots", "checkpoints", "logs", "failures"):
        atomic_text(run_dir / child / "README.md", "No artifact required for this authentication stage.\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.repo_root, args.work_dir)
    print(json.dumps({"status": result["status"], "facts_passed": result["facts_passed"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
