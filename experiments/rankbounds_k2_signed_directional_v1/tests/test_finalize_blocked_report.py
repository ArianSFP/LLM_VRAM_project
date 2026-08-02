from __future__ import annotations

import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest

WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR))

import src.finalize_blocked_report as finalizer

from src.finalize_blocked_report import (
    FinalizationError,
    IDENTITY_FIELDS,
    REQUIRED_PLOTS,
    REQUIRED_TABLES,
    SOURCE_EXPERIMENT_HEAD,
    finalize,
)


def _fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, gate_a: bool = False) -> Path:
    work = tmp_path / "w"
    replay = work / "runs" / "k2_replay" / "genuine-20260802-07"
    replay.mkdir(parents=True)
    baseline = work / "artifacts"
    baseline.mkdir()
    facts = [
        ("float16_validation_candidate_agreement", {"positions": 32, "correct": 31}),
        ("float16_conditional_certification", 1.0),
        ("float16_logical_proof_bytes", {"p50": 3992880.0, "p95": 4546435.2}),
        ("final_down_transfer_baselines", {"complete_six_bit_residual_bytes": 6291520, "complete_q8_bytes": 8912896}),
        ("float16_soundness", {"containment_failures": 0, "false_certificates": 0}),
        ("complete_final_moe_candidate_agreement", {"down_only": 31, "up_only": 30, "gate_only": 1, "gate_up": 0, "gate_up_down": 0}),
    ]
    (baseline / "baseline_reproduction.json").write_text(json.dumps({
        "status": "pass", "facts_failed": 0, "model_sha256": finalizer.MODEL_SHA256,
        "source_parent_commit": finalizer.SOURCE_PARENT_COMMIT,
        "source_experiment_head": finalizer.SOURCE_EXPERIMENT_HEAD,
        "trace_sha256": "d" * 64,
        "facts": [{"metric": key, "observed": value, "status": "pass"} for key, value in facts],
    }), encoding="utf-8")
    with (baseline / "trace_capability_matrix.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("layer", "capability", "status"))
        writer.writeheader()
        writer.writerows(
            {"layer": layer, "capability": capability, "status": "absent"}
            for layer in ("38", "39")
            for capability in sorted(finalizer.REQUIRED_TRACE_CAPABILITIES)
        )
    comparisons = [{
        "comparison": f"callback_pair_{index:02d}",
        "values_compared": 1,
        "exact_match_fraction": 1.0,
        "absolute_error_max": 0.0,
        "relative_error_max": 0.0,
        "ulp_max": 0,
        "exact_pass": True,
    } for index in range(15)]
    instrumentation = {
        "comparisons_exact_passed": 15, "comparisons_exact_required": 15,
        "maximum_absolute_error": 0.0, "maximum_relative_error": 0.0, "maximum_ulp_error": 0,
        "callback_disabled_root_dropped_records": 0, "callback_disabled_retained_dropped_records": 0,
        "callback_enabled_root_dropped_records": 0, "callback_enabled_retained_dropped_records": 0,
        "comparisons": comparisons,
    }
    (baseline / "instrumentation_equivalence.json").write_text(json.dumps(instrumentation), encoding="utf-8")
    manifest_path = work / "traces" / "k2_smoke" / "replay-inputs-20260802-01" / "enabled" / "manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_bytes = json.dumps({
        "run_status": "complete", "observed_model_sha256": finalizer.MODEL_SHA256,
        "records_written": 174, "payload_bytes_written": 21111260, "final_logits_written": True,
        "queue": {"dropped_record_count": 0},
        "replay_input_capture": {
            "record_count": 5,
            "total_payload_bytes": 5152,
            "semantic_roles": [
                "layer38_input",
                "layer38_recurrent_state_before",
                "layer39_recurrent_state_before",
                "final_head_rows",
                "teacher_forced_token",
            ],
        },
        "process_peak_working_set_bytes": 1024,
        "minimum_observed_system_available_physical_bytes": 4096,
        "resource_deltas": {
            "process_page_faults": 12,
            "process_io_read_operations": 4,
            "process_io_read_bytes": 8192,
        },
    }).encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    monkeypatch.setattr(finalizer, "TRACE_SHA256", sha256(manifest_bytes).hexdigest())
    capture_map_path = (
        work / "runs" / "graph_enumeration" / "smoke-20260802-01" / "tables"
        / "k2_suffix_capture_map.json"
    )
    capture_map_path.parent.mkdir(parents=True)
    capture_map_path.write_text(json.dumps({
        "model_sha256": finalizer.MODEL_SHA256,
        "entries": [{
            "layer": 38 if index < 87 else 39,
            "dtype": "float32",
            "local_graph_ordinal": 3600 + index,
            "name": f"tensor_{index:03d}",
            "operation": "captured_operation",
            "semantic_role": "authenticated_boundary",
            "shape": [1],
            "byte_count": 4,
        } for index in range(174)],
    }), encoding="utf-8")
    audits = [{
        "semantic_sentinel_status": "pass", "normalized_root_mean_square_error": index / 10000,
        "relative_l2_error": index / 9000, "absolute_error_max": index / 8000, "ordinal": 3600 + index,
    } for index in range(67)]
    (replay / "summary.json").write_text(
        json.dumps({
            "state": "complete_diagnostic",
            "gate_a_replay_agreement_passed": gate_a, "scientific_use_authorized": False,
            "input_authentication_passed": True, "model_reverified_after_replay": True,
            "model_sha256": finalizer.MODEL_SHA256, "manifest_sha256": finalizer.TRACE_SHA256,
            "semantic_sentinel_passed": True, "complete_final_logits": False,
            "boundary_audits": audits, "requested_output_rows": list(range(8)),
            "arithmetic_metadata": {"vocabulary_rows": 248320},
        }),
        encoding="utf-8",
    )
    for index in range(1, 7):
        run = work / "runs" / "k2_replay" / f"genuine-20260802-{index:02d}"
        run.mkdir(parents=True)
        (run / "summary.json").write_text(json.dumps({
            "state": "complete_diagnostic" if index == 6 else "failed_closed",
            "failure_class": None if index == 6 else f"replay_development_failure_{index}",
            "tmux_exit_code": 0 if index == 6 else 1,
        }), encoding="utf-8")
    (replay / "launch_provenance.json").write_text(json.dumps({
        "scientific_use_authorized": False,
        "observed_wall_seconds_including_launcher_and_model_reverification": 123.5,
    }), encoding="utf-8")
    provenance = work / "provenance"
    provenance.mkdir()
    vjp_root = work / "runs" / "k2_vjp"
    vjp_first = vjp_root / "genuine-pre-gate-a-20260802-01"
    vjp_corrected = vjp_root / finalizer.VJP_RUN_ID
    vjp_first.mkdir(parents=True)
    (vjp_corrected / "tables").mkdir(parents=True)
    first_summary_bytes = json.dumps({
        "status": "pre_gate_a_diagnostic_blocked",
        "evidence_grade": "not_applicable_pre_gate_a_nominal_vjp_diagnostic",
        "gate_a_replay_agreement_passed": False,
        "thresholds_enabled": False,
        "scientific_use_authorized": False,
        "heldout_opened": False,
    }).encode("utf-8")
    (vjp_first / "summary.json").write_bytes(first_summary_bytes)
    monkeypatch.setattr(finalizer, "VJP_FIRST_SUMMARY_SHA256", sha256(first_summary_bytes).hexdigest())
    corrected_summary_bytes = json.dumps({
        "run_id": finalizer.VJP_RUN_ID,
        "status": "pre_gate_a_diagnostic_complete_science_blocked",
        "model_sha256": finalizer.MODEL_SHA256,
        "capture_manifest_sha256": finalizer.TRACE_SHA256,
        "new_experiment_head": finalizer.VJP_IMPLEMENTATION_HEAD,
        "candidate": 11,
        "competitor": 1528,
        "token_position": 0,
        "evidence_grade": "not_applicable_pre_gate_a_nominal_vjp_diagnostic",
        "pass_status": "not_evaluated_thresholds_disabled",
        "audit_pass_decision": None,
        "empirical_gate_a_reuse_authorized": False,
        "gate_a_replay_agreement_passed": False,
        "thresholds_enabled": False,
        "scientific_use_authorized": False,
        "stage_gate_claimed": False,
        "certificate_claimed": False,
        "operating_point_frozen": False,
        "heldout_opened": False,
        "blocker": "Gate A false; thresholds disabled; no pass decision",
    }).encode("utf-8")
    (vjp_corrected / "summary.json").write_bytes(corrected_summary_bytes)
    monkeypatch.setattr(finalizer, "VJP_SUMMARY_SHA256", sha256(corrected_summary_bytes).hexdigest())
    vjp_csv_path = vjp_corrected / "tables" / "vjp_finite_difference_audit.csv"
    with vjp_csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=finalizer.VJP_CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        row_index = 0
        for operation in (
            "suffix_l38_output_to_margin",
            "layer38_moe_input_to_local_scalar",
        ):
            for check_kind in ("random_direction", "sampled_coordinate"):
                for step_index, step in enumerate(("0.0001", "3e-05", "1e-05")):
                    row_index += 1
                    writer.writerow({
                        "run_id": finalizer.VJP_RUN_ID,
                        "token_position": 0,
                        "candidate": 11,
                        "competitor": 1528,
                        "evidence_grade": "not_applicable_pre_gate_a_nominal_vjp_diagnostic",
                        "scientific_use_authorized": False,
                        "gate_a_replay_agreement_passed": False,
                        "thresholds_enabled": False,
                        "pass_status": "not_evaluated_thresholds_disabled",
                        "operation": operation,
                        "check_kind": check_kind,
                        "sample_index": 0,
                        "coordinate": "" if check_kind == "random_direction" else 163,
                        "step": step,
                        "numeric_derivative": 0.01 + row_index / 1000,
                        "analytic_derivative": 0.01 + row_index / 1000 + 1e-10,
                        "absolute_error": row_index * 1e-11,
                        "true_relative_error": row_index * 1e-9,
                        "true_relative_defined": True,
                        "selected_best_step": step_index == 0,
                        "selected_worst_step": step_index == 2,
                        "step_sensitivity_absolute": row_index * 1e-10,
                    })
    vjp_csv_hash = sha256(vjp_csv_path.read_bytes()).hexdigest()
    monkeypatch.setattr(finalizer, "VJP_FINITE_DIFFERENCE_SHA256", vjp_csv_hash)
    remote_vjp_bytes = json.dumps({
        "schema": "rankbounds-remote-genuine-vjp-diagnostic-v1",
        "execution_host": {
            "pod_id": "ybg590yz3srvx5",
            "gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "gpu_memory_mib": 97887,
        },
        "first_attempt": {
            "run_id": "genuine-pre-gate-a-20260802-01",
            "status": "pre_gate_a_diagnostic_blocked",
            "failure_stage": "CSV packaging",
            "failure_reason": "tuple record was rejected",
            "scientific_use_authorized": False,
        },
        "corrected_attempt": {
            "run_id": finalizer.VJP_RUN_ID,
            "implementation_head": finalizer.VJP_IMPLEMENTATION_HEAD,
            "status": "pre_gate_a_diagnostic_complete_science_blocked",
            "candidate": 11,
            "competitor": 1528,
            "finite_difference_step_records": 12,
            "finite_difference_csv_sha256": vjp_csv_hash,
            "approximate_wall_seconds": 124,
            "audit_pass_decision": None,
            "thresholds_enabled": False,
            "gate_a_replay_agreement_passed": False,
            "scientific_use_authorized": False,
            "certificate_claimed": False,
            "heldout_opened": False,
        },
        "live_resource_sample": {
            "sample_scope": "sample observed before process completion; counters are not final totals",
            "vm_peak_kib": 38710004,
            "vm_high_water_kib": 1606352,
            "vm_rss_kib": 1394208,
            "logical_read_characters": 73925982965,
            "logical_write_characters": 4757286,
            "read_syscalls": 394921,
            "write_syscalls": 428,
            "observed_storage_read_bytes": 0,
            "observed_storage_write_bytes": 0,
            "minor_page_faults": 712482,
            "major_page_faults": 2,
        },
    }).encode("utf-8")
    (provenance / "remote_genuine_vjp_diagnostic_20260802.json").write_bytes(remote_vjp_bytes)
    monkeypatch.setattr(
        finalizer,
        "REMOTE_GENUINE_VJP_PROVENANCE_SHA256",
        sha256(remote_vjp_bytes).hexdigest(),
    )
    (provenance / "local_test_execution_20260802.json").write_text(json.dumps({"result": {"passed": 1, "skipped": 0, "failed": 0, "errors": 0}}), encoding="utf-8")
    (provenance / "remote_vjp_autograd_validation.json").write_text(json.dumps({"result": {"status": "pass", "passed": 1}, "scientific_use_authorized": False}), encoding="utf-8")
    (provenance / "remote_model_sha256_20260802.json").write_text(json.dumps({"status": "pass", "sha256": finalizer.MODEL_SHA256}), encoding="utf-8")
    (work / "REPORT.md").write_text(
        "# Report\n\n" + "\n".join(f"{index}. **Question {index}?** Not evaluated." for index in range(1, 26)) + "\n",
        encoding="utf-8",
    )
    return work


def _authenticate_as(monkeypatch: pytest.MonkeyPatch, head: str) -> None:
    monkeypatch.setattr(finalizer, "_authenticate_current_head", lambda _repository, _work_dir: head)


def test_finalizer_writes_complete_fail_closed_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work = _fixture(tmp_path, monkeypatch)
    _authenticate_as(monkeypatch, "a" * 40)
    output = finalize(work)
    assert len(list((output / "tables").glob("*.csv"))) == len(REQUIRED_TABLES)
    assert len(list((output / "plots").glob("*.svg"))) == len(REQUIRED_PLOTS)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["verdicts"]["primary"] == "SCIENTIFICALLY BLOCKED"
    assert summary["proof_bytes"] is None
    assert summary["containment_failures"] is None
    assert summary["new_experiment_head"] == finalizer.VJP_IMPLEMENTATION_HEAD
    assert summary["report_input_head"] == "a" * 40
    assert summary["new_experiment_head"] != summary["report_input_head"]
    with (output / "tables" / "k2_down_oracle.csv").open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["availability"] == "unavailable"
    assert row["value"] == ""
    assert row["heldout_opened_status"] == "False"
    assert "Gate A did not pass" in row["reason"]

    for table_path in sorted((output / "tables").glob("*.csv")):
        with table_path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            assert rows, table_path.name
            assert set(IDENTITY_FIELDS).issubset(reader.fieldnames or ()), table_path.name
            assert all(set(row) == set(reader.fieldnames or ()) for row in rows), table_path.name
            for emitted in rows:
                if emitted.get("availability") in {"unavailable", "not_evaluated"}:
                    assert emitted.get("value", "") == "", table_path.name

    assert summary["required_table_files_written"] == len(REQUIRED_TABLES)
    assert summary["tables_with_measured_or_authenticated_rows"] == 9
    assert summary["not_evaluated_table_placeholders"] == len(REQUIRED_TABLES) - 9
    assert summary["scientific_plot_files_written"] == 0
    assert summary["not_evaluated_plot_notices_written"] == len(REQUIRED_PLOTS)
    for plot_path in (output / "plots").glob("*.svg"):
        assert "NOT EVALUATED" in plot_path.read_text(encoding="utf-8")
    with (output / "tables" / "resource_usage.csv").open(encoding="utf-8", newline="") as stream:
        resources = {row["metric"]: row for row in csv.DictReader(stream)}
    missing_counter = resources["capture_private_commit_bytes_end"]
    assert missing_counter["availability"] == "unavailable"
    assert missing_counter["value"] == ""
    assert "no numeric zero" in missing_counter["reason"]
    assert resources["remote_vjp_approximate_wall_seconds"]["value"] == "124"
    assert resources["remote_vjp_vm_high_water_kib"]["value"] == "1606352"
    assert resources["remote_vjp_observed_storage_read_bytes"]["value"] == "0"

    with (output / "tables" / "vjp_finite_difference_audit.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        vjp_rows = list(csv.DictReader(stream))
    assert len(vjp_rows) == 12
    assert {row["availability"] for row in vjp_rows} == {"diagnostic_only"}
    assert {row["evidence_grade"] for row in vjp_rows} == {
        "not_applicable_pre_gate_a_nominal_vjp_diagnostic"
    }
    assert {row["scientific_use_authorized"] for row in vjp_rows} == {"False"}
    assert {row["gate_a_replay_agreement_passed"] for row in vjp_rows} == {"False"}
    assert {row["thresholds_enabled"] for row in vjp_rows} == {"False"}
    assert {row["audit_pass_decision"] for row in vjp_rows} == {"not_evaluated"}
    assert {row["new_experiment_head"] for row in vjp_rows} == {
        finalizer.VJP_IMPLEMENTATION_HEAD
    }
    assert {row["report_input_head"] for row in vjp_rows} == {"a" * 40}

    with (output / "tables" / "failure_reproductions.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        failures = {row["run_id"]: row for row in csv.DictReader(stream)}
    assert failures["genuine-pre-gate-a-20260802-01"]["value"] == (
        "pre_gate_a_diagnostic_blocked"
    )
    assert failures[finalizer.VJP_RUN_ID]["value"] == (
        "pre_gate_a_diagnostic_complete_science_blocked"
    )


def test_finalizer_refuses_source_head_and_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work = _fixture(tmp_path, monkeypatch)
    _authenticate_as(monkeypatch, SOURCE_EXPERIMENT_HEAD)
    with pytest.raises(FinalizationError, match="committed new experiment head"):
        finalize(work)
    _authenticate_as(monkeypatch, "b" * 40)
    finalize(work)
    with pytest.raises(FinalizationError, match="overwrite"):
        finalize(work)


def test_finalizer_refuses_changed_gate_a_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work = _fixture(tmp_path, monkeypatch, gate_a=True)
    _authenticate_as(monkeypatch, "c" * 40)
    with pytest.raises(FinalizationError, match="gate_a_replay_agreement_passed"):
        finalize(work)


def test_finalizer_has_no_explicit_head_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work = _fixture(tmp_path, monkeypatch)
    with pytest.raises(TypeError, match="new_experiment_head"):
        finalize(work, new_experiment_head="e" * 40)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("missing_row", "exactly 15 comparison rows"),
        ("nonzero_error", "nonzero absolute_error_mean"),
    ),
)
def test_finalizer_refuses_inconsistent_instrumentation_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
    message: str,
) -> None:
    work = _fixture(tmp_path, monkeypatch)
    path = work / "artifacts" / "instrumentation_equivalence.json"
    evidence = json.loads(path.read_text(encoding="utf-8"))
    if mutation == "missing_row":
        evidence["comparisons"].pop()
    else:
        evidence["comparisons"][0]["absolute_error_mean"] = 0.25
    path.write_text(json.dumps(evidence), encoding="utf-8")
    _authenticate_as(monkeypatch, "f" * 40)
    with pytest.raises(FinalizationError, match=message):
        finalize(work)
