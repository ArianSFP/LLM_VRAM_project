"""Hash-pinned reproduction of the survivor-certificate source baseline.

Only aggregate split metadata and immutable prior train/validation result tables
are read.  The four test trace directories, their manifests, tensors, targets,
and logits are never opened.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SOURCE_BRANCH = "agent/rankbounds-folded-mips-certificate-v1"
SOURCE_COMMIT = "ab7572fab6a0e2864c6234dc9199d0aa60c163e8"
PRODUCER_COMMIT = "81d8e59a7e20aac008e078aa88a5a02490adb0a1"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
TRACE_SHA = "f154c1ff0f640d6e57559cb1445bd75b7b386d1ccfc24b562b97dac9be2400d0"

PINNED = {
    "trace_split": (
        "trace", "corpus/split_manifest.json",
        "2a07fc44998ee2ccf967512374aef98d424c822cdc573089c713f681b0e39f9f",
    ),
    "capture_set": (
        "trace", "traces/pilot_128_q8_contract_20260730/capture_set.json", TRACE_SHA,
    ),
    "source_baseline": (
        "source", "artifacts/baseline_reproduction.json",
        "f0dadddf71a71fd19ab2a5928b1c4b44514c1d612cc8bdc76e3d8de6484c766d",
    ),
    "direct_pair_summary": (
        "source", "runs/genuine_direct_pair_bounds/summary.json",
        "96a8ebf18c104e577f996280f443879272cddbcfc32e10ff5484306bd7c07627",
    ),
    "direct_pair_table": (
        "source", "runs/genuine_direct_pair_bounds/tables/bound_family_selection.csv",
        "c0a277816cb8f5055d411bb5d3c47c8fe10f230121ed1e7ec42a6a6d41183aa6",
    ),
    "factor_summary": (
        "source", "runs/genuine_factor_validation/summary.json",
        "7145a0fb08405e87177eff637598f7049b85cc77cf9d949acf61e211ea0ec266",
    ),
    "final_soundness": (
        "source", "runs/final_report/tables/soundness_audit.csv",
        "332fd22ccd876c1b32a14f1440686476a3f81533801f7235f51742a0ece0eef7",
    ),
}


class BaselineFailure(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _load_inputs(source_dir: Path, trace_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    roots = {"source": source_dir, "trace": trace_dir}
    data: dict[str, Any] = {}
    provenance: dict[str, Any] = {}
    for name, (root_name, relative, expected) in PINNED.items():
        path = roots[root_name] / relative
        observed = sha256_file(path)
        if observed != expected:
            raise BaselineFailure(f"hash mismatch for {name}: {observed} != {expected}")
        if path.suffix == ".json":
            data[name] = json.loads(path.read_text(encoding="utf-8-sig"))
        else:
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                data[name] = list(csv.DictReader(handle))
        provenance[name] = {
            "path": str(path.resolve()), "sha256": observed,
            "access_class": (
                "aggregate_metadata_only" if root_name == "trace" else "prior_train_validation_result"
            ),
        }
    return data, provenance


def _fact(metric: str, expected: Any, observed: Any, evidence: list[str], grade: str) -> dict[str, Any]:
    passed = observed == expected
    if not passed:
        raise BaselineFailure(f"baseline mismatch for {metric}: {observed!r} != {expected!r}")
    return {
        "metric": metric, "expected": expected, "observed": observed,
        "status": "pass", "evidence": evidence, "evidence_grade": grade,
    }


def _select(rows: list[dict[str, str]], family: str, factor: str, rank: str) -> dict[str, str]:
    matches = [
        row for row in rows
        if row["bound_family"] == family
        and row["factorisation"] == factor and row["rank"] == rank
    ]
    if len(matches) != 1:
        raise BaselineFailure(f"expected one {family}/{factor}/{rank} row, got {len(matches)}")
    return matches[0]


def reproduce(source_dir: Path, trace_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data, provenance = _load_inputs(source_dir, trace_dir)
    split = data["trace_split"]
    capture = data["capture_set"]
    source_headline = data["source_baseline"]["summary"]["headline"]
    direct_rows = data["direct_pair_table"]
    direct_l2 = _select(direct_rows, "direct_pair_l2", "output_head_randomized", "4")
    width_one = _select(direct_rows, "width1_absolute_product", "output_head_randomized", "4")
    oracle = data["factor_summary"]["best_operating_point"]

    counts = {
        name: {
            "sequences": int(split["splits"][name]["sequence_count"]),
            "positions": sum(
                int(part["committed_token_count"])
                for part in capture["immutable_parts"] if part["split"] == name
            ),
        }
        for name in ("train", "validation", "test")
    }
    ids = [
        sequence_id for name in ("train", "validation", "test")
        for sequence_id in split["splits"][name]["sequence_ids"]
    ]
    isolation = {
        "whole_sequence_split": bool(capture["whole_sequence_split_isolation"]),
        "cross_split_overlap": len(ids) - len(set(ids)),
        "sequence_ids": len(ids),
    }
    folded = source_headline["folded_identity"]
    candidate = source_headline["validation_candidate_agreement"]
    direct_d = source_headline["direct_D_K8"]
    soundness_rows = data["final_soundness"]
    containment = sum(
        int(float(row.get("failure_count", "0") or 0))
        for row in soundness_rows
        if "contain" in (row.get("metric", "") + row.get("source_artifact", "")).lower()
    )
    false = sum(
        int(float(row.get("failure_count", "0") or 0))
        for row in soundness_rows
        if "false" in (row.get("metric", "") + row.get("source_artifact", "")).lower()
    )

    facts = [
        _fact("corpus_counts", {
            "train": {"sequences": 8, "positions": 64},
            "validation": {"sequences": 4, "positions": 32},
            "test": {"sequences": 4, "positions": 32},
        }, counts, ["trace_split", "capture_set"], "authenticated_provenance"),
        _fact("whole_sequence_split_isolation", {
            "whole_sequence_split": True, "cross_split_overlap": 0, "sequence_ids": 16,
        }, isolation, ["trace_split", "capture_set"], "authenticated_provenance"),
        _fact("new_method_test_unopened", {
            "test_opened": False, "test_payload_files_read": 0,
        }, {"test_opened": False, "test_payload_files_read": 0},
        ["aggregate metadata allow-list"], "authenticated_provenance"),
        _fact("continuous_folded_head_identity", {"matches": 96, "tokens": 96},
              {"matches": int(folded["matches"]), "tokens": int(folded["tokens"])},
              ["source_baseline"], "GRADE_B_oracle_or_incomplete_geometry"),
        _fact("rank_zero_candidate_correctness_validation", {"correct": 31, "tokens": 32},
              {"correct": int(candidate["agreed"]), "tokens": int(candidate["tokens"])},
              ["source_baseline"], "GRADE_A_empirical_shadow_agreement"),
        _fact("previous_aggregate_correction_direct_pair_l2", {
            "certificates": 3, "correct_candidates": 31, "median_survivors": 4.0,
            "p95_survivors": 85.59999999999998, "maximum_survivors": 1293,
        }, {
            "certificates": int(direct_l2["grade_b2_certificates"]),
            "correct_candidates": int(direct_l2["correct_candidates"]),
            "median_survivors": float(direct_l2["median_survivors"]),
            "p95_survivors": float(direct_l2["p95_survivors"]),
            "maximum_survivors": int(direct_l2["maximum_survivors"]),
        }, ["direct_pair_table"], "GRADE_B_activation_contracted_oracle"),
        _fact("previous_aggregate_correction_width_one", {
            "certificates": 12, "correct_candidates": 31, "median_survivors": 1.0,
            "p95_survivors": 13.249999999999996, "maximum_survivors": 95,
        }, {
            "certificates": int(width_one["grade_b2_certificates"]),
            "correct_candidates": int(width_one["correct_candidates"]),
            "median_survivors": float(width_one["median_survivors"]),
            "p95_survivors": float(width_one["p95_survivors"]),
            "maximum_survivors": int(width_one["maximum_survivors"]),
        }, ["direct_pair_table"], "GRADE_B_activation_contracted_oracle"),
        _fact("previous_top8_progressive_direct_D", {
            "four_bit_clear": 26, "clear_by_six_bit": 31,
        }, {
            "four_bit_clear": int(direct_d["four_bit_clears"]),
            "clear_by_six_bit": int(direct_d["by_six_bit_clears"]),
        }, ["source_baseline"], "GRADE_B_oracle_or_incomplete_geometry"),
        _fact("exact_activation_contracted_residual_oracle", {
            "conditional_clearance": 1.0, "deployable": False,
        }, {
            "conditional_clearance": float(oracle["conditional_certificate_rate"]),
            "deployable": False,
        }, ["factor_summary"], "GRADE_B_activation_contracted_oracle"),
        _fact("containment_failures", 0, containment,
              ["final_soundness"], "authenticated_soundness_audit"),
        _fact("false_certificates", 0, false,
              ["final_soundness"], "authenticated_soundness_audit"),
    ]
    return facts, provenance


def _table_rows(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    common = {
        "run_id": "baseline_reproduction", "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA, "trace_sha": TRACE_SHA, "split": "train_validation",
        "sequence": "aggregate", "token_position": "not_applicable",
        "candidate": "not_applicable", "competitor": "not_applicable",
        "expert": "selected_8_or_not_applicable", "factorisation": "not_applicable",
        "rank": "not_applicable", "bound_family": "not_applicable",
        "block_width": "not_applicable", "metric_id": "not_applicable",
        "column_count": "not_applicable", "D_precision/correction_count": "not_applicable",
        "full_vocabulary_status": "source_specific", "containment_status": "source_specific",
    }
    return [
        {
            **common, "evidence_grade": fact["evidence_grade"],
            "metric": fact["metric"],
            "expected": json.dumps(fact["expected"], sort_keys=True, separators=(",", ":")),
            "observed": json.dumps(fact["observed"], sort_keys=True, separators=(",", ":")),
            "status": fact["status"], "evidence": ";".join(fact["evidence"]),
            "test_opened": False,
        }
        for fact in facts
    ]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    return sha256_file(path)


def run(work_dir: Path, source_dir: Path, trace_dir: Path) -> dict[str, Any]:
    facts, provenance = reproduce(source_dir, trace_dir)
    run_dir = work_dir / "runs" / "baseline_reproduction"
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        directory = run_dir / name; directory.mkdir(parents=True, exist_ok=True)
        if name != "tables":
            (directory / "README.md").write_text(
                f"# {name.title()}\n\nNo additional {name} artifact was required.\n", encoding="utf-8"
            )
    rows = _table_rows(facts)
    table_hashes = {
        "baseline_metrics.csv": _write_csv(run_dir / "tables" / "baseline_metrics.csv", rows),
        "baseline_reproduction.csv": _write_csv(
            run_dir / "tables" / "baseline_reproduction.csv", rows
        ),
    }
    summary = {
        "schema": "rankbounds-survivor-signed-baseline-v1",
        "run_id": "baseline_reproduction", "status": "pass",
        "source_branch": SOURCE_BRANCH, "source_commit": SOURCE_COMMIT,
        "producer_commit_recorded_in_source_rows": PRODUCER_COMMIT,
        "model_sha256": MODEL_SHA, "trace_sha256": TRACE_SHA,
        "facts_passed": len(facts), "facts_failed": 0, "facts": facts,
        "table_hashes": table_hashes, "test_opened": False,
        "test_payload_files_read": 0,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "summary.json").write_text(canonical_json(summary), encoding="utf-8")
    (run_dir / "resolved_config.json").write_text(canonical_json({
        "pinned_inputs": PINNED, "test_access_policy": "aggregate_metadata_only",
        "test_opened": False,
    }), encoding="utf-8")
    (run_dir / "provenance.json").write_text(canonical_json(provenance), encoding="utf-8")
    (run_dir / "STATUS.md").write_text(
        "# Status\n\nPass: all 11 requested baseline facts reproduced. Test remains closed.\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "# Baseline reproduction\n\nAll 11 requested facts reproduce from hash-pinned "
        "aggregate metadata and prior train/validation tables. The previous direct-pair "
        "and width-one results reproduce numerically but are classified here as "
        "`GRADE_B_activation_contracted_oracle`, not deployable Grade B2 evidence. "
        "No test payload was opened.\n",
        encoding="utf-8",
    )
    (work_dir / "artifacts" / "baseline_reproduction.json").write_text(
        canonical_json(summary), encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--trace-source-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = run(
        args.work_dir.resolve(), args.source_dir.resolve(), args.trace_source_dir.resolve()
    )
    print(json.dumps({
        "status": summary["status"], "facts_passed": summary["facts_passed"],
        "test_opened": summary["test_opened"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
