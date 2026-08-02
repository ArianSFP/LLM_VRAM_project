from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from common import (
    EXPECTED_TESTED_COMMIT,
    LLAMA_CPP_COMMIT,
    MODEL_SHA256,
    RESOLVED_SOURCE_COMMIT,
    SOURCE_DIR,
    TRACE_DIR,
    TRACE_MANIFEST_SHA256,
    WORK_DIR,
    ContractError,
    read_json,
    require_equal,
    scaffold_run,
    scientific_row_defaults,
    sha256_file,
    utc_now,
    write_csv,
    write_json,
    write_text,
)


EXPECTED_VJP_ERRORS = {
    "suffix_coordinate_max_relative_error": 5.019861901622943e-09,
    "suffix_directional_max_relative_error": 9.699879591217868e-10,
    "layer38_moe_coordinate_max_relative_error": 4.9778806695587535e-11,
    "layer38_moe_directional_max_relative_error": 3.7767655260951807e-10,
}


def _dropped_count(equivalence: dict[str, Any]) -> int:
    keys = (
        "callback_disabled_root_dropped_records",
        "callback_disabled_retained_dropped_records",
        "callback_enabled_root_dropped_records",
        "callback_enabled_retained_dropped_records",
    )
    return sum(int(equivalence[key]) for key in keys)


def authenticate_baseline() -> dict[str, Any]:
    failures: list[str] = []
    eq_path = SOURCE_DIR / "artifacts" / "instrumentation_equivalence.json"
    replay_path = SOURCE_DIR / "runs" / "k2_replay" / "genuine-20260802-07" / "summary.json"
    vjp_dir = SOURCE_DIR / "runs" / "k2_vjp" / "genuine-pre-gate-a-20260802-02"
    vjp_summary_path = vjp_dir / "summary.json"
    vjp_audit_path = vjp_dir / "audit.json"
    vjp_fd_path = vjp_dir / "tables" / "vjp_finite_difference_audit.csv"
    manifest_path = TRACE_DIR / "manifest.json"

    paths = [eq_path, replay_path, vjp_summary_path, vjp_audit_path, vjp_fd_path, manifest_path]
    for path in paths:
        if not path.is_file():
            failures.append(f"missing baseline input: {path}")
    if failures:
        return {"status": "fail", "failures": failures}

    eq = read_json(eq_path)
    replay = read_json(replay_path)
    vjp_summary = read_json(vjp_summary_path)
    vjp_audit = read_json(vjp_audit_path)
    manifest = read_json(manifest_path)
    with vjp_fd_path.open("r", encoding="utf-8", newline="") as handle:
        fd_rows = list(csv.DictReader(handle))

    checks = [
        ("manifest SHA", sha256_file(manifest_path), TRACE_MANIFEST_SHA256),
        ("manifest llama.cpp commit", manifest.get("llama_cpp_commit"), LLAMA_CPP_COMMIT),
        ("manifest model SHA", manifest.get("observed_model_sha256"), MODEL_SHA256),
        ("callback records", manifest.get("records_written"), 174),
        ("callback payload bytes", manifest.get("payload_bytes_written"), 21_111_260),
        ("replay-input records", manifest.get("replay_input_capture", {}).get("record_count"), 5),
        ("replay-input bytes", manifest.get("replay_input_capture", {}).get("total_payload_bytes"), 5_152),
        ("equivalence status", eq.get("status"), "pass"),
        ("equivalence comparisons", eq.get("comparison_count"), 15),
        ("exact comparisons passed", eq.get("comparisons_exact_passed"), 15),
        ("maximum absolute error", eq.get("maximum_absolute_error"), 0.0),
        ("maximum relative error", eq.get("maximum_relative_error"), 0.0),
        ("maximum ULP error", eq.get("maximum_ulp_error"), 0),
        ("dropped records", _dropped_count(eq), 0),
        ("replay run schema", replay.get("schema"), "rankbounds-genuine-two-layer-replay-v2"),
        ("replay manifest SHA", replay.get("manifest_sha256"), TRACE_MANIFEST_SHA256),
        ("replay input authentication", replay.get("input_authentication_passed"), True),
        ("replay ID", replay_path.parent.name, "genuine-20260802-07"),
        ("replay Gate A", replay.get("gate_a_replay_agreement_passed"), False),
        ("replay scientific use", replay.get("scientific_use_authorized"), False),
        ("VJP candidate", vjp_audit.get("candidate"), 11),
        ("VJP competitor", vjp_audit.get("competitor"), 1528),
        ("VJP FD record count", len(fd_rows), 12),
        ("VJP thresholds enabled", vjp_audit.get("thresholds_enabled"), False),
        ("VJP Gate A", vjp_audit.get("gate_a_replay_agreement_passed"), False),
        ("VJP scientific use", vjp_audit.get("scientific_use_authorized"), False),
        ("VJP summary held-out", vjp_summary.get("heldout_opened"), False),
    ]
    margin_vjp = read_json(vjp_dir / "margin_vjp.json")
    checks.append(("nominal margin", margin_vjp.get("margin"), 2.0349301567681906))
    for key, expected in EXPECTED_VJP_ERRORS.items():
        checks.append((key, vjp_audit.get(key), expected))
    for name, observed, expected in checks:
        if observed != expected:
            failures.append(f"{name}: observed {observed!r}, expected {expected!r}")

    comparison_exact = all(
        row.get("absolute_error_max") == 0.0
        and row.get("relative_error_max") == 0.0
        and row.get("ulp_max") == 0
        and row.get("exact_match_fraction") == 1.0
        and row.get("exact_pass") is True
        for row in eq.get("comparisons", [])
    )
    if not comparison_exact:
        failures.append("not every instrumentation comparison is exact")

    facts = {
        "teacher_forced_smoke_tokens": 1,
        "callback_tensor_records": manifest.get("records_written"),
        "callback_payload_bytes": manifest.get("payload_bytes_written"),
        "callback_invisible_replay_inputs": manifest.get("replay_input_capture", {}).get("record_count"),
        "replay_input_bytes": manifest.get("replay_input_capture", {}).get("total_payload_bytes"),
        "instrumentation_comparisons_exact": eq.get("comparisons_exact_passed"),
        "instrumentation_comparisons_required": eq.get("comparisons_exact_required"),
        "maximum_absolute_error": eq.get("maximum_absolute_error"),
        "maximum_relative_error": eq.get("maximum_relative_error"),
        "maximum_ulp_error": eq.get("maximum_ulp_error"),
        "dropped_records": _dropped_count(eq),
        "continuous_replay_run_id": replay_path.parent.name,
        "candidate": vjp_audit.get("candidate"),
        "competitor": vjp_audit.get("competitor"),
        "nominal_margin": margin_vjp.get("margin"),
        "sealed_vjp_finite_difference_records": len(fd_rows),
        **{key: vjp_audit.get(key) for key in EXPECTED_VJP_ERRORS},
        "gate_a": False,
        "vjp_thresholds_enabled": False,
        "heldout_opened": False,
    }
    return {
        "schema": "rankbounds-k2-gate-a-baseline-reproduction-v1",
        "generated_utc": utc_now(),
        "status": "pass" if not failures else "fail",
        "authentication_kind": "independent_full_file_hash_and_schema_field_reproduction",
        "resolved_source_commit": RESOLVED_SOURCE_COMMIT,
        "expected_tested_implementation_commit": EXPECTED_TESTED_COMMIT,
        "model_sha256": MODEL_SHA256,
        "trace_manifest_sha256": TRACE_MANIFEST_SHA256,
        "facts": facts,
        "input_hashes": {
            str(path.relative_to(SOURCE_DIR)).replace("\\", "/"): sha256_file(path)
            for path in paths + [vjp_dir / "margin_vjp.json"]
        },
        "failures": failures,
        "heldout_opened": False,
    }


def emit(result: dict[str, Any]) -> None:
    run_dir = WORK_DIR / "runs" / "baseline_reproduction"
    scaffold_run(run_dir)
    write_json(WORK_DIR / "artifacts" / "baseline_reproduction.json", result)
    write_json(run_dir / "summary.json", result)
    write_json(
        run_dir / "resolved_config.json",
        {
            "schema": "rankbounds-k2-baseline-config-v1",
            "mode": "authenticate_existing_genuine_baseline_without_reexecuting_gate_decision",
            "source_commit": RESOLVED_SOURCE_COMMIT,
            "heldout_opened": False,
        },
    )
    write_json(
        run_dir / "provenance.json",
        {
            "schema": "rankbounds-k2-baseline-run-provenance-v1",
            "generated_utc": result["generated_utc"],
            "model_sha256": MODEL_SHA256,
            "trace_manifest_sha256": TRACE_MANIFEST_SHA256,
            "input_hashes": result.get("input_hashes", {}),
            "source_access": "read_only",
            "heldout_opened": False,
        },
    )
    rows = []
    for metric, value in result.get("facts", {}).items():
        row = scientific_row_defaults()
        row.update(
            {
                "run_id": "baseline_reproduction",
                "split_or_diagnostic_status": "baseline_authentication",
                "evidence_grade": "GRADE A" if metric.startswith("instrumentation") else "not_applicable",
                "gate_a_status": "false",
                "vjp_authorization_status": "thresholds_disabled",
                "metric": metric,
                "value": value,
                "status": result["status"],
            }
        )
        rows.append(row)
    fields = list(scientific_row_defaults()) + ["metric", "value", "status"]
    write_csv(run_dir / "tables" / "baseline_metrics.csv", fields, rows)
    write_csv(WORK_DIR / "artifacts" / "baseline_reproduction.csv", fields, rows)
    report = f"""# Baseline reproduction\n\nStatus: `{result['status']}`.\n\nThe prior genuine one-token baseline was authenticated from immutable source artifacts by full-file hash and schema-field checks. No Gate-A threshold was selected, no genuine replay metric was used to choose a threshold, and held-out data remained closed.\n\n- callback tensors: {result.get('facts', {}).get('callback_tensor_records', 'unavailable')}\n- callback payload bytes: {result.get('facts', {}).get('callback_payload_bytes', 'unavailable')}\n- replay inputs: {result.get('facts', {}).get('callback_invisible_replay_inputs', 'unavailable')}\n- exact callback comparisons: {result.get('facts', {}).get('instrumentation_comparisons_exact', 'unavailable')}/15\n- candidate / competitor: {result.get('facts', {}).get('candidate', 'unavailable')} / {result.get('facts', {}).get('competitor', 'unavailable')}\n- nominal margin: {result.get('facts', {}).get('nominal_margin', 'unavailable')}\n- Gate A: false\n- VJP thresholds: disabled\n- held-out opened: false\n\nFailures: {result.get('failures', [])!r}\n"""
    write_text(run_dir / "REPORT.md", report)
    write_text(run_dir / "STATUS.md", f"# Status\n\n- state: `{result['status']}`\n- heldout_opened: false\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    result = authenticate_baseline()
    emit(result)
    if result["status"] != "pass":
        raise ContractError("baseline reproduction failed: " + "; ".join(result["failures"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
