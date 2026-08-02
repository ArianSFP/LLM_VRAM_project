"""Fail-closed audit of unavailable runtime inputs in the folded-MIPS source.

This module is intentionally independent of the source experiment's reporting
code.  It scans immutable Python sources, authenticates the two implementations
that produced the affected genuine results, and reclassifies every row in the
primary affected run tables.  It never reads a trace payload or a test target.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping


SOURCE_BRANCH = "agent/rankbounds-folded-mips-certificate-v1"
SOURCE_COMMIT = "ab7572fab6a0e2864c6234dc9199d0aa60c163e8"
PRODUCER_COMMIT = "81d8e59a7e20aac008e078aa88a5a02490adb0a1"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
TRACE_SHA = "f154c1ff0f640d6e57559cb1445bd75b7b386d1ccfc24b562b97dac9be2400d0"
CORRECTED_GRADE = "GRADE_B_activation_contracted_oracle"
OLD_GRADE = "GRADE_B2_continuous_full_vocabulary_certificate"

SOURCE_FILE_HASHES = {
    "src/genuine_bound_pilot.py":
        "721ce312056c9eb2b13bdf25db00ba324f5ee4eba25d16c9c598b9fc7b2c26a5",
    "src/genuine_factor_pilot.py":
        "5a8d273d90e0f35f3c8e28cf3ff445d87ce1b756114cc4c3b592ab9fcf05d5b7",
}

# These are primary run tables, not final-report copies.  A row is affected if
# it carries the old Grade-B2 label, identifies the activation-contracted
# residual oracle, or belongs to genuine_direct_pair_bounds (whose runtime
# vector is correction_hidden).
AFFECTED_TABLES = (
    "runs/genuine_factor_validation/tables/certification_by_rank.csv",
    "runs/genuine_factor_validation/tables/factorisation_comparison.csv",
    "runs/genuine_factor_validation/tables/factorisation_reconstruction.csv",
    "runs/genuine_factor_validation/tables/full_vocabulary_scan.csv",
    "runs/genuine_factor_validation/tables/full_vocabulary_survivors.csv",
    "runs/genuine_factor_validation/tables/soundness_audit.csv",
    "runs/genuine_direct_pair_bounds/tables/bound_family_selection.csv",
    "runs/genuine_direct_pair_bounds/tables/direct_pair_vs_rowwise.csv",
    "runs/genuine_direct_pair_bounds/tables/pair_residual_norms.csv",
    "runs/genuine_direct_pair_bounds/tables/soundness_audit.csv",
)

TERMS = {
    "direct_full_hidden": re.compile(r"\bdirect_full_hidden\b"),
    "full_hidden": re.compile(r"\bfull_hidden\b"),
    "correction_hidden": re.compile(r"\bcorrection_hidden\b"),
    "full_hidden_minus_base_hidden": re.compile(
        r"\bfull_hidden\s*-\s*base_hidden\b"
    ),
    "exact_activation_contracted_residual": re.compile(
        r"exact[_ -]activation[_ -]contracted|activation-contracted",
        re.IGNORECASE,
    ),
    "exact_residual_dot": re.compile(r"\bexact_dot\b|exact_signed_residual"),
    "activation_contracted_residual_centre": re.compile(r"\bresidual_centre\b"),
    "exact_final_hidden_alias": re.compile(r"\bdirect_full\b"),
}

FORBIDDEN_DEPLOYMENT_KEYS = {
    "full_hidden",
    "direct_full_hidden",
    "correction_hidden",
    "exact_correction_hidden",
    "exact_final_residual_correction",
    "target",
    "target_label",
    "target_logits",
}

COMMON_COLUMNS = {
    "run_id": "evidence_audit",
    "source_commit": SOURCE_COMMIT,
    "model_sha": MODEL_SHA,
    "trace_sha": TRACE_SHA,
    "split": "validation",
    "sequence": "all_4_sequences",
    "token_position": "not_applicable",
    "candidate": "rank_zero_shadow",
    "competitor": "complete_vocabulary",
    "expert": "selected_8",
    "evidence_grade": CORRECTED_GRADE,
    "factorisation": "not_applicable",
    "rank": "not_applicable",
    "bound_family": "not_applicable",
    "block_width": "not_applicable",
    "metric_id": "not_applicable",
    "column_count": "not_applicable",
    "D_precision/correction_count": "not_applicable",
    "full_vocabulary_status": "complete_or_source_specific",
    "containment_status": "contained_as_oracle_not_deployable",
}


class EvidenceAuditFailure(RuntimeError):
    """Raised when authenticated evidence or deployment policy fails closed."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def reject_unavailable_deployable_inputs(inputs: Mapping[str, Any]) -> None:
    """Reject forbidden keys recursively before a Grade-B2 computation starts."""

    found: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                normalized = str(key).strip().lower()
                if normalized in FORBIDDEN_DEPLOYMENT_KEYS:
                    found.add(normalized)
                walk(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                walk(child)

    walk(inputs)
    if found:
        raise EvidenceAuditFailure(
            "unavailable runtime quantities supplied to deployable path: "
            + ", ".join(sorted(found))
        )


def _classification(relative: str, line_number: int, text: str) -> tuple[str, bool, bool]:
    normalized = relative.replace("\\", "/")
    if normalized.endswith("src/final_reporting.py"):
        return "evidence_classification_guard", True, False
    if "rankbounds_folded_mips_certificate_v1/src/genuine_bound_pilot.py" in normalized:
        if "exact_dot" in text or "exact_signed_residual" in text:
            return "oracle_exact_residual_evaluation", False, True
        if line_number in {134, 138}:
            return "forbidden_validation_runtime_vector", False, True
        if line_number in {62, 64}:
            return "exact_runtime_capture_or_derivation", False, True
        return "oracle_basis_or_score_construction", False, True
    if "rankbounds_folded_mips_certificate_v1/src/genuine_factor_pilot.py" in normalized:
        if "residual_centre" in text:
            return "oracle_exact_residual_evaluation", False, True
        if line_number in {328, 331, 355}:
            return "forbidden_validation_runtime_or_radius", False, True
        if line_number in {218, 220}:
            return "exact_runtime_capture_or_derivation", False, True
        if "exact_activation_contracted" in text or "activation-contracted" in text:
            return "explicit_oracle_labelling", True, True
        return "oracle_basis_or_score_construction", False, True
    if "rankbounds_signed_dual_atlas_v1/src/" in normalized:
        return "upstream_nominal_or_posthoc_exact_diagnostic", False, False
    return "lexical_occurrence_no_deployable_use", False, False


def scan_source_uses(roots: Iterable[Path], repo_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for root in roots:
        for path in sorted(root.rglob("*.py")):
            text = path.read_text(encoding="utf-8-sig")
            for line_number, line in enumerate(text.splitlines(), 1):
                matches = sorted(name for name, pattern in TERMS.items() if pattern.search(line))
                if not matches:
                    continue
                relative = path.relative_to(repo_root).as_posix()
                use_class, allowed, affects = _classification(relative, line_number, line)
                rows.append(
                    {
                        **COMMON_COLUMNS,
                        "source_scope": root.parent.name,
                        "source_file": relative,
                        "source_line": line_number,
                        "matched_terms": ";".join(matches),
                        "source_text": line.strip(),
                        "use_class": use_class,
                        "deployable_grade_b2_allowed": allowed,
                        "affects_folded_source_result": affects,
                        "unavailable_runtime_quantity": ";".join(matches),
                        "reason": (
                            "Exact final hidden/correction information is unavailable before "
                            "the selected-expert down correction has been certified."
                            if not allowed
                            else "Text is an evidence guard or explicit oracle label, not a runtime input."
                        ),
                    }
                )
    return rows


def _is_affected(row: Mapping[str, str], relative_table: str) -> bool:
    joined = " ".join(str(value) for value in row.values()).lower()
    return (
        row.get("evidence_grade") == OLD_GRADE
        or "activation_contracted" in joined
        or "activation-contracted" in joined
        or "genuine_direct_pair_bounds" in relative_table
    )


def _headline(row: Mapping[str, str]) -> str:
    keys = (
        "positions", "correct_candidates", "grade_b2_certificates",
        "conditional_certificate_rate", "unconditional_certificate_rate",
        "median_survivors", "p95_survivors", "maximum_survivors",
        "survivors", "certificate", "false_certificate",
        "containment_failures", "false_certificates",
        "signed_centre_error_mean_abs", "signed_centre_error_p95_abs",
    )
    return json.dumps(
        {key: row[key] for key in keys if key in row and row[key] != ""},
        sort_keys=True,
        separators=(",", ":"),
    )


def reclassify_source_tables(source_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for relative in AFFECTED_TABLES:
        path = source_dir / relative
        if not path.is_file():
            raise EvidenceAuditFailure(f"missing affected source table: {path}")
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise EvidenceAuditFailure(f"missing CSV header: {path}")
            for source_row, row in enumerate(reader, 2):
                if not _is_affected(row, relative):
                    continue
                old = row.get("evidence_grade") or "implicit_oracle_geometry_in_source_run"
                bound = row.get("bound_family") or row.get("residual_bound") or "not_applicable"
                rows.append(
                    {
                        **COMMON_COLUMNS,
                        "source_run": row.get("run_id", Path(relative).parts[1]),
                        "source_table": relative,
                        "source_row": source_row,
                        "old_label": old,
                        "corrected_label": CORRECTED_GRADE,
                        "unavailable_runtime_quantity": (
                            "full_hidden - base_hidden (correction_hidden)"
                        ),
                        "reason": (
                            "The source centre/radius contracts residual rows with the exact "
                            "aggregate hidden correction rather than runtime-computable per-expert x_e,w_e."
                        ),
                        "affected_headline_metrics": _headline(row),
                        "factorisation": row.get("factorisation", "not_applicable"),
                        "rank": row.get("rank", "not_applicable"),
                        "bound_family": bound,
                        "block_width": row.get("block_width", "not_applicable"),
                        "sequence": row.get("sequence", "all_4_sequences"),
                        "token_position": row.get("token_position", "not_applicable"),
                        "candidate": row.get("candidate", "rank_zero_shadow"),
                        "competitor": row.get(
                            "competitor_or_node", row.get("competitor", "complete_vocabulary")
                        ),
                        "containment_status": (
                            "contained_as_activation_contracted_oracle_not_deployable"
                        ),
                    }
                )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return sha256_file(path)


def _make_run_layout(run_dir: Path) -> None:
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        directory = run_dir / name
        directory.mkdir(parents=True, exist_ok=True)
        if name != "tables":
            (directory / "README.md").write_text(
                f"# {name.title()}\n\nNo additional {name} artifact was required.\n",
                encoding="utf-8",
            )


def run_audit(
    repo_root: Path,
    work_dir: Path,
    source_dir: Path,
    dual_source_dir: Path,
    trace_source_dir: Path,
) -> dict[str, Any]:
    del trace_source_dir  # Trace payloads are deliberately not opened by this audit.
    for relative, expected in SOURCE_FILE_HASHES.items():
        observed = sha256_file(source_dir / relative)
        if observed != expected:
            raise EvidenceAuditFailure(
                f"source hash mismatch for {relative}: {observed} != {expected}"
            )

    audit_rows = scan_source_uses(
        (source_dir / "src", dual_source_dir / "src"), repo_root
    )
    reclassified = reclassify_source_tables(source_dir)
    if not audit_rows or not reclassified:
        raise EvidenceAuditFailure("audit produced no evidence rows")
    forbidden_folded = [
        row for row in audit_rows
        if row["affects_folded_source_result"] and not row["deployable_grade_b2_allowed"]
    ]
    if not forbidden_folded:
        raise EvidenceAuditFailure("expected folded deployment-contract breach was not found")

    run_dir = work_dir / "runs" / "evidence_audit"
    _make_run_layout(run_dir)
    table_hashes = {
        "oracle_reclassification.csv": _write_csv(
            run_dir / "tables" / "oracle_reclassification.csv", reclassified
        ),
        "deployment_input_audit.csv": _write_csv(
            run_dir / "tables" / "deployment_input_audit.csv", audit_rows
        ),
    }
    headline = {
        "evidence_correction_verdict": "ORACLE_RECLASSIFICATION_REQUIRED",
        "source_occurrences_audited": len(audit_rows),
        "folded_forbidden_occurrences": len(forbidden_folded),
        "affected_primary_table_rows": len(reclassified),
        "reclassified_headlines": {
            "exact_activation_contracted_factor_scan": {
                "conditional": 1.0, "unconditional": 0.96875,
                "median_survivors": 0.0, "p95_survivors": 0.0,
                "maximum_survivors": 1,
            },
            "aggregate_correction_direct_pair_l2": {
                "conditional": 3 / 31, "unconditional": 3 / 32,
                "median_survivors": 4.0, "p95_survivors": 85.6,
                "maximum_survivors": 1293,
            },
            "aggregate_correction_width_one": {
                "conditional": 12 / 31, "unconditional": 12 / 32,
                "median_survivors": 1.0, "p95_survivors": 13.25,
                "maximum_survivors": 95,
            },
        },
        "new_grade_b2_test_payload_reads": 0,
        "test_opened": False,
    }
    summary = {
        "schema": "rankbounds-survivor-signed-evidence-audit-v1",
        "run_id": "evidence_audit",
        "status": "pass_with_required_reclassification",
        "source_branch": SOURCE_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "producer_commit_recorded_in_source_rows": PRODUCER_COMMIT,
        "model_sha256": MODEL_SHA,
        "trace_sha256": TRACE_SHA,
        "headline": headline,
        "table_hashes": table_hashes,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "test_opened": False,
        "test_payload_files_read": 0,
    }
    (run_dir / "summary.json").write_text(canonical_json(summary), encoding="utf-8")
    (run_dir / "resolved_config.json").write_text(
        canonical_json({
            "source_scope": [str(source_dir), str(dual_source_dir)],
            "affected_tables": list(AFFECTED_TABLES),
            "corrected_grade": CORRECTED_GRADE,
            "test_opened": False,
        }), encoding="utf-8"
    )
    (run_dir / "provenance.json").write_text(
        canonical_json({
            "source_commit": SOURCE_COMMIT,
            "source_file_hashes": SOURCE_FILE_HASHES,
            "model_sha256": MODEL_SHA,
            "trace_sha256": TRACE_SHA,
            "test_payload_files_read": 0,
        }), encoding="utf-8"
    )
    (run_dir / "STATUS.md").write_text(
        "# Status\n\nPass: oracle reclassification is required and has been emitted.\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "# Evidence audit\n\n"
        "The prior factor and direct-pair pilots consume the exact aggregate hidden "
        "correction. Their containment remains mathematically meaningful as an oracle "
        "diagnostic, but their clearance and survivor counts are not deployable Grade B2 "
        "evidence. Every affected primary-table row is reclassified in the accompanying "
        "CSV. No test payload was opened.\n",
        encoding="utf-8",
    )
    (work_dir / "artifacts" / "evidence_audit.json").write_text(
        canonical_json(summary), encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--dual-source-dir", type=Path, required=True)
    parser.add_argument("--trace-source-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = run_audit(
        args.repo_root.resolve(), args.work_dir.resolve(), args.source_dir.resolve(),
        args.dual_source_dir.resolve(), args.trace_source_dir.resolve()
    )
    print(json.dumps(summary["headline"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
