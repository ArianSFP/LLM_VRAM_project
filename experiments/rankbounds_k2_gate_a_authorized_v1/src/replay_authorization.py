"""Freeze, measure, and authorize the F0/F1/F2 cache-forward relationship.

The measurement and decision are separate artifacts.  The measurement remains
Grade A and non-authorizing.  The decision may authorize F0 only as the nominal
continuous surrogate for VJP/Grade-B geometry; it never claims a derivative of
the literal binary16 cast and never authorizes a backend certificate.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from . import cache_forward_alignment as cache
    from . import gate_a1
    from .common import (
        GRAPH_SHA256,
        LLAMA_CPP_COMMIT,
        MODEL_PATH,
        MODEL_SHA256,
        RESOLVED_SOURCE_COMMIT,
        TRACE_MANIFEST_SHA256,
        WORK_DIR,
        ContractError,
        canonical_json_sha256,
        read_json,
        run_git,
        scaffold_run,
        sha256_file,
        utc_now,
        write_csv,
        write_json,
        write_text,
    )
except ImportError:
    import cache_forward_alignment as cache  # type: ignore
    import gate_a1  # type: ignore
    from common import (  # type: ignore
        GRAPH_SHA256,
        LLAMA_CPP_COMMIT,
        MODEL_PATH,
        MODEL_SHA256,
        RESOLVED_SOURCE_COMMIT,
        TRACE_MANIFEST_SHA256,
        WORK_DIR,
        ContractError,
        canonical_json_sha256,
        read_json,
        run_git,
        scaffold_run,
        sha256_file,
        utc_now,
        write_csv,
        write_json,
        write_text,
    )


CACHE_FREEZE_SCHEMA = "rankbounds-k2-cache-forward-decision-freeze-v1"
CACHE_DECISION_SCHEMA = "rankbounds-k2-cache-forward-vjp-authorization-decision-v1"
NUMERIC_THREAD_VARIABLES = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
CACHE_FREEZE_PATH = WORK_DIR / "provenance" / "cache_alignment_freeze.json"
MEASUREMENT_PATH = WORK_DIR / "artifacts" / "cache_forward_alignment.json"
DECISION_PATH = WORK_DIR / "artifacts" / "cache_forward_vjp_authorization.json"
GATE_A1_FREEZE_PATH = (
    WORK_DIR / "provenance" / "gate_a1_freeze_corrected_bookkeeping.json"
)

BOUNDARY_OPERATION_CLASSES: Mapping[str, str] = {
    "current_k_cache_row": "cache_write_read_conversion",
    "current_v_cache_row": "cache_write_read_conversion",
    "q_dot_k_scores": "q_dot_k",
    "masked_scaled_scores": "q_dot_k",
    "softmax_probabilities": "softmax_propagated",
    "probability_times_v": "probability_times_v",
    "attention_output": "output_projection",
    "layer39_residual_output": "residual_addition",
    "layer39_moe_input": "rmsnorm",
    "final_hidden": "residual_addition",
    "selected_output_head_margin": "selected_output_head_rows",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def cache_freeze_payload(*, implementation_commit: str) -> dict[str, Any]:
    """Return the a-priori materiality rule without genuine observations."""

    gate_freeze = read_json(GATE_A1_FREEZE_PATH)
    gate_a1.verify_freeze(gate_freeze)
    _require(len(implementation_commit) == 40, "implementation commit is invalid")
    payload: dict[str, Any] = {
        "schema": CACHE_FREEZE_SCHEMA,
        "status": "frozen",
        "generated_utc": utc_now(),
        "decision_rule_frozen_before_genuine_alignment_access": True,
        "decision_rule_selected_from_genuine_observations": False,
        "historical_run_07_metrics_used": False,
        "source_commit": RESOLVED_SOURCE_COMMIT,
        "implementation_commit": implementation_commit,
        "model_sha256": MODEL_SHA256,
        "trace_manifest_sha256": TRACE_MANIFEST_SHA256,
        "graph_sha256": GRAPH_SHA256,
        "llama_cpp_commit": LLAMA_CPP_COMMIT,
        "gate_a1_freeze_file_sha256": sha256_file(GATE_A1_FREEZE_PATH),
        "gate_a1_freeze_content_sha256": gate_freeze["freeze_content_sha256"],
        "gate_a1_threshold_table_sha256": gate_freeze["threshold_table_sha256"],
        "boundary_operation_classes": dict(BOUNDARY_OPERATION_CLASSES),
        "decision_rule": {
            "F0_minus_F1": (
                "each boundary satisfies its frozen Gate-A1 operation envelope; "
                "current K/V rows equal exact binary16 RNE; selected margin sign is "
                "preserved; selected-margin absolute effect <= "
                "0.01*max(1,abs(F1_margin))"
            ),
            "F1_minus_F2": (
                "each boundary satisfies its frozen Gate-A1 operation envelope"
            ),
            "decomposition": "all eleven (F0-F1)+(F1-F2)=F0-F2 closure checks pass",
            "nonfinite": "zero",
            "derivative": "F0 only; no cast derivative; no STE",
            "authorization_scope": "nominal continuous-surrogate VJP geometry only",
        },
        "selected_margin_f0_f1_fraction_of_max_one_f1": 0.01,
        "backend_certificate_authorized": False,
        "heldout_opened": False,
    }
    payload["freeze_content_sha256"] = canonical_json_sha256(payload)
    return payload


def freeze_cache_alignment_contract(path: Path = CACHE_FREEZE_PATH) -> dict[str, Any]:
    if path.exists():
        existing = read_json(path)
        verify_cache_freeze(existing)
        return existing
    head = run_git("rev-parse", "HEAD").stdout.strip()
    payload = cache_freeze_payload(implementation_commit=head)
    write_json(path, payload)
    return payload


def verify_cache_freeze(payload: Mapping[str, Any]) -> None:
    _require(
        payload.get("schema") == CACHE_FREEZE_SCHEMA
        and payload.get("status") == "frozen",
        "cache-alignment freeze schema/status differs",
    )
    content = dict(payload)
    digest = content.pop("freeze_content_sha256", None)
    _require(digest == canonical_json_sha256(content), "cache freeze content hash differs")
    _require(
        payload.get("decision_rule_frozen_before_genuine_alignment_access") is True
        and payload.get("decision_rule_selected_from_genuine_observations") is False
        and payload.get("historical_run_07_metrics_used") is False,
        "cache decision was not frozen independently of genuine observations",
    )
    _require(
        payload.get("boundary_operation_classes") == dict(BOUNDARY_OPERATION_CLASSES),
        "cache boundary operation mapping differs",
    )
    _require(
        payload.get("selected_margin_f0_f1_fraction_of_max_one_f1") == 0.01,
        "cache margin materiality threshold differs",
    )
    _require(payload.get("heldout_opened") is False, "cache freeze opened held-out data")
    gate_freeze = read_json(GATE_A1_FREEZE_PATH)
    gate_a1.verify_freeze(gate_freeze)
    _require(
        payload.get("gate_a1_freeze_file_sha256") == sha256_file(GATE_A1_FREEZE_PATH)
        and payload.get("gate_a1_freeze_content_sha256")
        == gate_freeze["freeze_content_sha256"]
        and payload.get("gate_a1_threshold_table_sha256")
        == gate_freeze["threshold_table_sha256"],
        "cache freeze Gate-A1 binding differs",
    )


def _validate_measurement(artifact: Mapping[str, Any]) -> None:
    _require(artifact.get("schema") == cache.SCHEMA, "cache measurement schema differs")
    _require(
        artifact.get("status") == "measured_not_yet_authorizing_vjp"
        and artifact.get("scientific_use_authorized") is False,
        "cache measurement improperly authorizes science",
    )
    _require(artifact.get("heldout_opened") is False, "cache measurement opened held-out")
    content = dict(artifact)
    digest = content.pop("artifact_content_sha256", None)
    _require(digest == canonical_json_sha256(content), "cache measurement content hash differs")
    _require(
        artifact.get("binding_sha256") == canonical_json_sha256(artifact.get("binding")),
        "cache measurement binding hash differs",
    )
    contracts = artifact.get("forward_contracts")
    _require(
        contracts
        == {"F0": cache.F0_CONTRACT, "F1": cache.F1_CONTRACT, "F2": cache.F2_CONTRACT},
        "cache forward contracts differ",
    )
    _require(
        artifact.get("literal_float16_cast_derivative_claimed") is False
        and artifact.get("straight_through_estimator_used") is False,
        "cache measurement introduced a cast derivative or STE",
    )
    rows = artifact.get("comparison_rows")
    _require(
        isinstance(rows, list)
        and len(rows) == 2 * len(cache.REQUIRED_BOUNDARIES),
        "cache comparison inventory differs",
    )
    _require(
        all(row.get("status") == "pass" for row in artifact.get("decomposition_rows", []))
        and len(artifact.get("decomposition_rows", [])) == len(cache.REQUIRED_BOUNDARIES),
        "cache decomposition did not pass all boundaries",
    )


def _gate_metrics(row: Mapping[str, Any]) -> dict[str, Any]:
    reference_max = float(row["reference_absolute_max"])
    absolute_max = float(row["absolute_error_max"])
    return {
        "absolute_error_max": absolute_max,
        "max_error_over_max_one_captured_absolute_max": absolute_max
        / max(1.0, reference_max),
        "normalized_root_mean_square_error": float(row["normalized_rms_error"]),
        "relative_l2_error": float(row["relative_l2_error"]),
        "captured_absolute_max": reference_max,
        "nonfinite_count": 0,
    }


def authorize_cache_alignment(
    measurement_path: Path = MEASUREMENT_PATH,
    freeze_path: Path = CACHE_FREEZE_PATH,
) -> dict[str, Any]:
    """Apply only the pre-frozen decision rule to the genuine measurement."""

    freeze = read_json(freeze_path)
    verify_cache_freeze(freeze)
    measurement = read_json(measurement_path)
    _validate_measurement(measurement)
    binding = measurement["binding"]
    expected_binding = {
        "model_sha256": MODEL_SHA256,
        "trace_manifest_sha256": TRACE_MANIFEST_SHA256,
        "graph_sha256": GRAPH_SHA256,
        "llama_cpp_commit": LLAMA_CPP_COMMIT,
        "resolved_source_commit": RESOLVED_SOURCE_COMMIT,
    }
    for key, expected in expected_binding.items():
        _require(binding.get(key) == expected, f"cache measurement {key} differs")
    _require(
        binding.get("candidate") == 11
        and binding.get("competitor") == 1528
        and binding.get("token_position") == 0,
        "cache measurement candidate/competitor/token differs",
    )
    _require(
        binding.get("gate_a1_freeze_sha256") == freeze["gate_a1_freeze_file_sha256"]
        and binding.get("gate_a1_freeze_content_sha256")
        == freeze["gate_a1_freeze_content_sha256"],
        "cache measurement uses a different Gate-A1 freeze",
    )

    audit_rows: list[dict[str, Any]] = []
    for row in measurement["comparison_rows"]:
        boundary = str(row["boundary"])
        comparison = str(row["comparison"])
        _require(boundary in BOUNDARY_OPERATION_CLASSES, "unmapped cache boundary")
        operation_class = BOUNDARY_OPERATION_CLASSES[boundary]
        spec = gate_a1.SPECS[operation_class]
        passed, checks = gate_a1._within(_gate_metrics(row), spec)
        audit_rows.append(
            {
                **dict(row),
                "operation_class": operation_class,
                **checks,
                "prefrozen_operation_envelope_pass": passed,
            }
        )
    f0_f1 = [row for row in audit_rows if row["comparison"] == "F0_minus_F1"]
    f1_f2 = [row for row in audit_rows if row["comparison"] == "F1_minus_F2"]
    _require(
        len(f0_f1) == len(f1_f2) == len(cache.REQUIRED_BOUNDARIES),
        "cache comparison partition differs",
    )
    margin = measurement["margin_effect"]
    f0 = float(margin["F0_margin"])
    f1 = float(margin["F1_margin"])
    f2 = float(margin["F2_margin"])
    _require(all(math.isfinite(item) for item in (f0, f1, f2)), "cache margin is nonfinite")
    fraction = float(freeze["selected_margin_f0_f1_fraction_of_max_one_f1"])
    margin_limit = fraction * max(1.0, abs(f1))
    margin_effect = abs(f0 - f1)
    margin_sign_preserved = (f0 > 0.0) == (f1 > 0.0) and f0 != 0.0 and f1 != 0.0
    envelope_pass = all(row["prefrozen_operation_envelope_pass"] for row in audit_rows)
    margin_pass = margin_effect <= margin_limit and margin_sign_preserved
    passed = envelope_pass and margin_pass

    source_vjp = cache._source_module("genuine_suffix_vjp")
    decision_binding = {
        "source_commit": RESOLVED_SOURCE_COMMIT,
        "implementation_commit": freeze["implementation_commit"],
        "model_sha256": MODEL_SHA256,
        "trace_manifest_sha256": TRACE_MANIFEST_SHA256,
        "graph_sha256": GRAPH_SHA256,
        "llama_cpp_commit": LLAMA_CPP_COMMIT,
        "sequence_id": binding["sequence_id"],
        "token_position": binding["token_position"],
        "candidate": binding["candidate"],
        "competitor": binding["competitor"],
        "measurement_binding_sha256": measurement["binding_sha256"],
        "source_harness_binding_sha256": binding["source_harness_binding_sha256"],
    }
    decision = {
        "schema": CACHE_DECISION_SCHEMA,
        "generated_utc": utc_now(),
        "status": "pass" if passed else "fail",
        "cache_forward_vjp_authorization_pass": passed,
        "decision_rule_frozen_before_genuine_alignment_access": True,
        "decision_rule_selected_from_genuine_observations": False,
        "f0_nominal_surrogate_aligned_for_vjp": passed,
        "literal_float16_cast_derivative_claimed": False,
        "straight_through_estimator_used": False,
        "heldout_opened": False,
        "cache_alignment_artifact_sha256": sha256_file(measurement_path),
        "cache_alignment_content_sha256": measurement["artifact_content_sha256"],
        "cache_freeze_file_sha256": sha256_file(freeze_path),
        "cache_freeze_content_sha256": freeze["freeze_content_sha256"],
        "measurement_f0_contract": cache.F0_CONTRACT,
        "f0_cache_edge_contract": source_vjp.CACHE_EDGE_CONTRACT,
        "binding": decision_binding,
        "binding_sha256": canonical_json_sha256(decision_binding),
        "boundary_audits": audit_rows,
        "all_f0_f1_operation_envelopes_pass": all(
            row["prefrozen_operation_envelope_pass"] for row in f0_f1
        ),
        "all_f1_f2_operation_envelopes_pass": all(
            row["prefrozen_operation_envelope_pass"] for row in f1_f2
        ),
        "f0_margin": f0,
        "f1_margin": f1,
        "f2_margin": f2,
        "f0_minus_f1_margin_absolute": margin_effect,
        "f0_minus_f1_margin_limit": margin_limit,
        "f0_f1_margin_sign_preserved": margin_sign_preserved,
        "remaining_f1_minus_f2_margin": f1 - f2,
        "authorization_scope": "nominal_continuous_surrogate_vjp_geometry_only",
        "backend_certificate_authorized": False,
    }
    decision["decision_content_sha256"] = canonical_json_sha256(decision)
    return decision


def run_genuine_cache_measurement(*, run_id: str) -> dict[str, Any]:
    thread_controls = {
        variable: os.environ.get(variable) for variable in NUMERIC_THREAD_VARIABLES
    }
    _require(
        all(value == "1" for value in thread_controls.values()),
        "cache F0/F1/F2 measurement requires single-threaded BLAS/OpenMP controls",
    )
    freeze = read_json(CACHE_FREEZE_PATH)
    verify_cache_freeze(freeze)
    _require(
        freeze["implementation_commit"] == run_git("rev-parse", "HEAD").stdout.strip(),
        "cache freeze implementation commit differs from checked-out HEAD",
    )
    gguf = cache._source_module("gguf_tensor_reader")
    index = gguf.read_gguf_index(MODEL_PATH)
    reader = gguf.ReadOnlyGGUFTensorReader(index)
    measurement = cache.build_genuine_alignment_from_reader(
        reader,
        GATE_A1_FREEZE_PATH,
        candidate=11,
        competitor=1528,
        new_experiment_head=freeze["implementation_commit"],
    )
    measurement.pop("artifact_content_sha256", None)
    measurement["runtime_numeric_environment"] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": cache.np.__version__,
        "thread_controls": thread_controls,
    }
    measurement["artifact_content_sha256"] = canonical_json_sha256(measurement)
    write_json(MEASUREMENT_PATH, measurement)
    decision = authorize_cache_alignment(MEASUREMENT_PATH, CACHE_FREEZE_PATH)
    write_json(DECISION_PATH, decision)

    run_dir = WORK_DIR / "runs" / "cache_forward_alignment" / run_id
    scaffold_run(run_dir)
    write_json(
        run_dir / "resolved_config.json",
        read_json(WORK_DIR / "config" / "cache_alignment.json"),
    )
    write_json(
        run_dir / "provenance.json",
        {
            "run_id": run_id,
            "measurement_sha256": sha256_file(MEASUREMENT_PATH),
            "decision_sha256": sha256_file(DECISION_PATH),
            "freeze_sha256": sha256_file(CACHE_FREEZE_PATH),
            "model_sha256": MODEL_SHA256,
            "trace_manifest_sha256": TRACE_MANIFEST_SHA256,
            "heldout_opened": False,
        },
    )
    write_json(run_dir / "summary.json", decision)
    rows = [dict(item) for item in measurement["comparison_rows"]]
    margin_rows = [dict(measurement["margin_effect"])]
    fields = list(rows[0])
    write_csv(WORK_DIR / "artifacts" / "cache_forward_alignment.csv", fields, rows)
    write_csv(run_dir / "tables" / "cache_forward_alignment.csv", fields, rows)
    write_csv(
        WORK_DIR / "artifacts" / "cache_forward_margin_effect.csv",
        list(margin_rows[0]),
        margin_rows,
    )
    write_csv(
        run_dir / "tables" / "cache_forward_margin_effect.csv",
        list(margin_rows[0]),
        margin_rows,
    )
    status = "pass" if decision["cache_forward_vjp_authorization_pass"] else "fail"
    write_text(
        run_dir / "STATUS.md",
        f"# Status\n\nCache-forward VJP alignment decision: `{status}`. Held-out data remained closed.\n",
    )
    report = (
        "# Cache-forward alignment\n\n"
        f"Decision: `{status}`. F0−F1 isolates current-row FP16 rounding; "
        "F1−F2 is the remaining empirical-backend discrepancy.\n\n"
        f"F0 margin: {decision['f0_margin']:.17g}. F1 margin: {decision['f1_margin']:.17g}. "
        f"F2 margin: {decision['f2_margin']:.17g}.\n\n"
        f"Current-row rounding changed the selected margin by "
        f"{decision['f0_minus_f1_margin_absolute']:.17g}; the pre-frozen limit was "
        f"{decision['f0_minus_f1_margin_limit']:.17g}.\n\n"
        "The VJP is the derivative of F0 only. No derivative through the literal "
        "FP16 cast and no straight-through estimator are claimed.\n"
    )
    write_text(run_dir / "REPORT.md", report)
    write_text(WORK_DIR / "CACHE_FORWARD_ALIGNMENT.md", report)
    return decision


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    run = sub.add_parser("run")
    run.add_argument("--run-id", default="cache-forward-alignment-20260802-01")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ["GIT_CONFIG_COUNT"] = "1"
    os.environ["GIT_CONFIG_KEY_0"] = "safe.directory"
    os.environ["GIT_CONFIG_VALUE_0"] = str(WORK_DIR.parents[1]).replace("\\", "/")
    if args.command == "freeze":
        result = freeze_cache_alignment_contract()
    else:
        result = run_genuine_cache_measurement(run_id=args.run_id)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
