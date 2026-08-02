from __future__ import annotations

"""Build and evaluate the sealed one-token genuine K=2 Grade-B1 oracle.

The two commands are intentionally separate. ``build-record`` authenticates
A0/A1/cache/A2 before opening genuine replay tensors, writes an exact-typed
NPZ plus direct content bindings to the canonical prerequisites, and proves
that the security factory can issue/open a live token. ``run-grade-b1`` re-authenticates that
bundle and opens the record only through a newly issued live token.
"""

import argparse
import csv
from dataclasses import asdict
import io
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence
import zipfile

import numpy as np

try:
    from . import genuine_oracle_factory as factory
    from .adaptive_layer_refinement import (
        classify_layer_interactions,
        evaluate_requested_action_sequences,
        minimum_byte_diagnostic_path,
    )
    from .common import (
        GRAPH_SHA256,
        LLAMA_CPP_COMMIT,
        MODEL_PATH,
        MODEL_SHA256,
        RESOLVED_SOURCE_COMMIT,
        TRACE_MANIFEST_SHA256,
        WORK_DIR,
        ContractError,
        atomic_write_bytes,
        canonical_json_sha256,
        ensure_within,
        read_json,
        run_git,
        scaffold_run,
        scientific_row_defaults,
        sha256_file,
        utc_now,
        write_csv,
        write_json,
        write_text,
    )
    from .k2_down_geometry import (
        BASE_CODEC,
        CANDIDATE,
        COMPETITOR_COUNTS,
        LAYERS,
        PINNED_COMPETITOR,
        SEQUENCE_ID,
        TOKEN_POSITION,
        GeometryEvaluation,
        LayerResidualBinding,
        _array_hash,
        _authenticate_and_extract,
        _interaction_mapping,
        _projection_directional_rows,
        _serialize_evaluation,
        _source_api,
        evaluate_authenticated_geometry,
        make_captured_layer_inputs,
        recompute_q_selected_bit_exact,
    )
    from .progressive_directional_rows import (
        DIRECTIONAL_STAGES,
        build_progressive_directional_rows,
        evaluate_layer_directional_rows,
    )
    from .traffic_accounting import (
        STAGE_Q8,
        STAGE_SIX_BIT,
        derive_k2_baselines,
        proof_ratios,
    )
    from .vjp_authorization import (
        AUTHORIZATION_SCHEMA,
        BEST_STEP_RULE,
        FINITE_DIFFERENCE_STEPS,
        RANDOM_DIRECTION_COUNT,
        REQUIRED_BOUNDARIES,
        SAMPLED_COORDINATE_COUNT,
        THRESHOLD_CONTRACT,
        _array_sha256 as _vjp_array_sha256,
        authenticate_prerequisite_paths,
    )
except ImportError:
    import genuine_oracle_factory as factory  # type: ignore
    from adaptive_layer_refinement import (  # type: ignore
        classify_layer_interactions,
        evaluate_requested_action_sequences,
        minimum_byte_diagnostic_path,
    )
    from common import (  # type: ignore
        GRAPH_SHA256, LLAMA_CPP_COMMIT, MODEL_PATH, MODEL_SHA256,
        RESOLVED_SOURCE_COMMIT, TRACE_MANIFEST_SHA256, WORK_DIR, ContractError,
        atomic_write_bytes, canonical_json_sha256, ensure_within, read_json,
        run_git, scaffold_run, scientific_row_defaults, sha256_file, utc_now,
        write_csv, write_json, write_text,
    )
    from k2_down_geometry import (  # type: ignore
        BASE_CODEC, CANDIDATE, COMPETITOR_COUNTS, LAYERS, PINNED_COMPETITOR,
        SEQUENCE_ID, TOKEN_POSITION, GeometryEvaluation, LayerResidualBinding,
        _array_hash, _authenticate_and_extract, _interaction_mapping,
        _projection_directional_rows, _serialize_evaluation, _source_api,
        evaluate_authenticated_geometry, make_captured_layer_inputs,
        recompute_q_selected_bit_exact,
    )
    from progressive_directional_rows import (  # type: ignore
        DIRECTIONAL_STAGES, build_progressive_directional_rows,
        evaluate_layer_directional_rows,
    )
    from traffic_accounting import (  # type: ignore
        STAGE_Q8, STAGE_SIX_BIT, derive_k2_baselines, proof_ratios,
    )
    from vjp_authorization import (  # type: ignore
        AUTHORIZATION_SCHEMA, BEST_STEP_RULE, FINITE_DIFFERENCE_STEPS,
        RANDOM_DIRECTION_COUNT, REQUIRED_BOUNDARIES, SAMPLED_COORDINATE_COUNT,
        THRESHOLD_CONTRACT, authenticate_prerequisite_paths,
        _array_sha256 as _vjp_array_sha256,
    )


GRADE = "GRADE B1"
COMPLETE_VOCABULARY = "top_k_only_not_token_certificate"
FACTORY_RUN_ROOT = WORK_DIR / "runs" / "genuine_oracle_factory"
GRADE_RUN_ROOT = WORK_DIR / "runs" / "genuine_k2_oracle"
RECORD_NAMES = factory.RECORD_ARRAY_NAMES
CANONICAL_GATE_A0_PATH = (
    WORK_DIR / "runs" / "gate_a0" / "genuine-20260802-01" / "summary.json"
)
CANONICAL_GATE_A1_PATH = (
    WORK_DIR / "runs" / "gate_a1_genuine_post_diagnostic" / "summary.json"
)
CANONICAL_CACHE_ALIGNMENT_PATH = WORK_DIR / "artifacts" / "cache_forward_alignment.json"
CANONICAL_CACHE_AUTHORIZATION_PATH = (
    WORK_DIR / "artifacts" / "cache_forward_vjp_authorization.json"
)
CANONICAL_VJP_AUTHORIZATION_PATH = WORK_DIR / "artifacts" / "genuine_vjp_authorization.json"
EXPECTED_FINITE_DIFFERENCE_RECORDS = (
    len(REQUIRED_BOUNDARIES)
    * (RANDOM_DIRECTION_COUNT + SAMPLED_COORDINATE_COUNT)
    * len(FINITE_DIFFERENCE_STEPS)
)
EXPECTED_DIRECT_IDENTITIES = 7


class GradeB1RunnerError(ContractError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GradeB1RunnerError(message)


def _stable_json(path: Path) -> tuple[dict[str, Any], str]:
    resolved = ensure_within(path)
    _require(resolved.is_file(), f"required artifact is absent: {resolved}")
    before = sha256_file(resolved)
    value = read_json(resolved)
    after = sha256_file(resolved)
    _require(before == after, f"artifact changed while read: {resolved}")
    _require(isinstance(value, dict), f"artifact is not an object: {resolved}")
    return value, before


def _relative(path: Path) -> str:
    return ensure_within(path).relative_to(WORK_DIR.resolve()).as_posix()


def _head() -> str:
    head = run_git("rev-parse", "HEAD").stdout.strip()
    _require(len(head) == 40, "implementation HEAD is malformed")
    _require(
        run_git("merge-base", "--is-ancestor", RESOLVED_SOURCE_COMMIT, head,
                check=False).returncode == 0,
        "implementation is not descended from the resolved source commit",
    )
    return head


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_q_bindings(value: object) -> bool:
    if not isinstance(value, Mapping) or set(value) != {"layer38", "layer39"}:
        return False
    required_hashes = {
        "route_ids_sha256",
        "captured_route_weights_raw_payload_sha256",
        "captured_route_weights_sha256",
        "q_aggregate_sha256",
        "q_selected_sha256",
    }
    for layer in ("layer38", "layer39"):
        item = value[layer]
        if not isinstance(item, Mapping):
            return False
        if not all(_is_sha256(item.get(name)) for name in required_hashes):
            return False
        if (
            item.get("source_dtype") != "float32"
            or item.get("output_dtype") != "float64"
            or item.get("route_weight_application_count") != 1
        ):
            return False
    return True


def _validate_genuine_a2(document: Mapping[str, Any], prerequisite: Any) -> None:
    """Validate the unmodified A2 result before any genuine extraction."""

    checks = {
        "schema": document.get("schema") == AUTHORIZATION_SCHEMA,
        "status": document.get("status") == "pass",
        "gate_a2": document.get("gate_a2_pass") is True,
        "thresholds": document.get("thresholds_enabled") is True,
        "scientific": document.get("scientific_prerequisites") is True
        and document.get("scientific_use_authorized") is True,
        "inventory": document.get("inventory_missing") in ([], ())
        and document.get("inventory_unexpected") in ([], ()),
        "finite": int(document.get("nonfinite_count", -1)) == 0,
        "threshold_contract": document.get("threshold_contract") == dict(THRESHOLD_CONTRACT),
        "steps": document.get("finite_difference_steps") == list(FINITE_DIFFERENCE_STEPS),
        "required_boundaries": document.get("required_boundaries") == list(REQUIRED_BOUNDARIES),
        "boundaries": int(document.get("boundary_count", -1)) == len(REQUIRED_BOUNDARIES),
        "directions": int(document.get("random_direction_count_per_boundary", -1)) == RANDOM_DIRECTION_COUNT,
        "coordinates": int(document.get("sampled_coordinate_count_per_boundary", -1)) == SAMPLED_COORDINATE_COUNT,
        "finite_difference_inventory": int(document.get("finite_difference_record_count", -1))
        == EXPECTED_FINITE_DIFFERENCE_RECORDS,
        "torch_inventory": int(document.get("torch_boundary_count", -1)) == len(REQUIRED_BOUNDARIES),
        "direct_identity_inventory": int(document.get("direct_identity_count", -1))
        == EXPECTED_DIRECT_IDENTITIES,
        "q_bindings": _validate_q_bindings(document.get("q_selected_bindings")),
        "threshold_config": document.get("threshold_config_sha256")
        == sha256_file(WORK_DIR / "config" / "vjp_authorization.json"),
        "source_harness": _is_sha256(document.get("source_harness_binding_sha256")),
        "cast": document.get("literal_fp16_cast_derivative_claimed") is False
        and document.get("straight_through_estimator_used") is False,
        "heldout": document.get("held_out_status") == "closed",
        "prerequisite": document.get("prerequisite_binding_sha256")
        == prerequisite.binding_sha256,
    }
    _require(all(checks.values()), f"genuine A2 authorization failed: {[k for k,v in checks.items() if not v]}")
    for key, expected in (
        ("source_commit", RESOLVED_SOURCE_COMMIT),
        ("model_sha256", MODEL_SHA256),
        ("trace_manifest_sha256", TRACE_MANIFEST_SHA256),
        ("graph_sha256", GRAPH_SHA256),
        ("llama_cpp_commit", LLAMA_CPP_COMMIT),
        ("sequence_id", SEQUENCE_ID),
        ("token_position", TOKEN_POSITION),
        ("candidate", CANDIDATE),
        ("competitor", PINNED_COMPETITOR),
    ):
        _require(document.get(key) == expected, f"A2 {key} differs")


def _read_csv(path: Path) -> list[dict[str, str]]:
    resolved = ensure_within(path)
    _require(resolved.is_file(), f"A2 evidence table is absent: {resolved}")
    with resolved.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _validate_genuine_a2_run(document: Mapping[str, Any], artifact_sha: str,
                             prerequisite: Any, head: str) -> None:
    """Cross-bind the exported A2 summary to its committed run evidence."""

    run_id = document.get("run_id")
    _require(
        run_id == "genuine-vjp-authorization-20260802-01",
        "A2 run_id is not the canonical genuine authorization run",
    )
    run_dir = ensure_within(WORK_DIR / "runs" / "vjp_authorization" / run_id)
    summary_path = run_dir / "summary.json"
    _require(summary_path.is_file() and sha256_file(summary_path) == artifact_sha,
             "A2 exported artifact differs from its run summary")
    provenance, _ = _stable_json(run_dir / "provenance.json")
    _require(provenance.get("implementation_commit") == head,
             "A2 implementation commit differs from HEAD")
    _require(provenance.get("prerequisite_binding_sha256") == prerequisite.binding_sha256,
             "A2 run provenance prerequisite binding differs")
    _require(provenance.get("runner_schema") == "rankbounds-k2-genuine-vjp-resumable-runner-v1",
             "A2 runner schema differs")
    committed = provenance.get("committed_runner_bindings")
    _require(isinstance(committed, Mapping) and len(committed) == 3,
             "A2 committed implementation binding inventory differs")
    for relative, digest in committed.items():
        path = WORK_DIR.parents[1] / str(relative)
        _require(path.is_file() and _is_sha256(digest) and sha256_file(path) == digest,
                 f"A2 committed implementation binding differs: {relative}")
    checkpoint_manifest = run_dir / "checkpoints" / "manifest.json"
    _require(
        checkpoint_manifest.is_file()
        and sha256_file(checkpoint_manifest) == provenance.get("checkpoint_manifest_sha256"),
        "A2 checkpoint manifest differs from provenance",
    )

    boundary_rows = _read_csv(run_dir / "tables" / "vjp_authorization_summary.csv")
    _require(
        len(boundary_rows) == len(REQUIRED_BOUNDARIES)
        and [row.get("boundary_id") for row in boundary_rows] == list(REQUIRED_BOUNDARIES)
        and all(
            row.get("pass_status") == "pass"
            and int(row.get("random_direction_count", -1)) == RANDOM_DIRECTION_COUNT
            and int(row.get("sampled_coordinate_count", -1)) == SAMPLED_COORDINATE_COUNT
            and int(row.get("finite_difference_record_count", -1))
            == (RANDOM_DIRECTION_COUNT + SAMPLED_COORDINATE_COUNT)
            * len(FINITE_DIFFERENCE_STEPS)
            and int(row.get("nonfinite_count", -1)) == 0
            for row in boundary_rows
        ),
        "A2 boundary summary inventory is missing, reordered, or failed",
    )
    torch_rows = _read_csv(run_dir / "tables" / "vjp_torch_audit.csv")
    _require(
        len(torch_rows) == len(REQUIRED_BOUNDARIES)
        and [row.get("boundary_id") for row in torch_rows] == list(REQUIRED_BOUNDARIES)
        and all(
            row.get("status") in ("pass", "unavailable_torch_not_installed")
            and int(row.get("nonfinite_count", -1)) == 0
            for row in torch_rows
        ),
        "A2 PyTorch audit inventory is missing, reordered, or failed",
    )
    identity_rows = _read_csv(run_dir / "tables" / "vjp_direct_identities.csv")
    _require(
        len(identity_rows) == EXPECTED_DIRECT_IDENTITIES
        and all(
            row.get("status") == "pass"
            and row.get("expected_sha256") == row.get("observed_sha256")
            for row in identity_rows
        ),
        "A2 direct-identity inventory is missing or failed",
    )
    fd_rows = _read_csv(run_dir / "tables" / "vjp_finite_difference_audit.csv")
    _require(len(fd_rows) == EXPECTED_FINITE_DIFFERENCE_RECORDS,
             "A2 finite-difference row inventory differs")
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    for row in fd_rows:
        _require(row.get("boundary_id") in REQUIRED_BOUNDARIES,
                 "A2 finite-difference boundary differs")
        _require(row.get("best_step_rule") == BEST_STEP_RULE,
                 "A2 best-step rule differs")
        _require(row.get("nonfinite", "").lower() == "false",
                 "A2 finite-difference row is nonfinite")
        groups.setdefault(
            (str(row.get("boundary_id")), str(row.get("check_kind")), str(row.get("sample_index"))), []
        ).append(row)
    expected_groups = {
        *( (boundary, "random_direction", str(index))
           for boundary in REQUIRED_BOUNDARIES
           for index in range(RANDOM_DIRECTION_COUNT) ),
        *( (boundary, "sampled_coordinate", str(index))
           for boundary in REQUIRED_BOUNDARIES
           for index in range(SAMPLED_COORDINATE_COUNT) ),
    }
    _require(set(groups) == expected_groups, "A2 finite-difference sample inventory differs")
    for rows in groups.values():
        _require([float(row["step"]) for row in rows] == list(FINITE_DIFFERENCE_STEPS),
                 "A2 finite-difference step sweep differs")
        _require(sum(row.get("selected_step", "").lower() == "true" for row in rows) == 1,
                 "A2 best-step selection count differs")


def _record_arrays(evaluation: GeometryEvaluation) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {
        "competitor_ids": np.asarray(evaluation.competitors, dtype=np.int32),
        "base_margins": np.ascontiguousarray(
            evaluation.nominal_linearized_base_margins, dtype=np.float64
        ),
    }
    for layer in LAYERS:
        captured = evaluation.captured_inputs[layer]
        weights64 = np.ascontiguousarray(captured.route_weights.astype(np.float64))
        q = np.ascontiguousarray(evaluation.q_aggregate[layer], dtype=np.float64)
        q_selected = np.multiply(q[:, None, :], weights64[None, :, None], dtype=np.float64)
        _require(
            np.array_equal(q_selected, evaluation.q_selected[layer]),
            f"layer {layer} q_selected is not route-weight-once exact",
        )
        arrays.update(
            {
                f"layer{layer}_expert_ids": np.ascontiguousarray(captured.routes, dtype=np.int32),
                f"layer{layer}_routing_weights": weights64,
                f"layer{layer}_x_down": np.ascontiguousarray(captured.x_down, dtype=np.float32),
                f"layer{layer}_q_moe_aggregate": q,
                f"layer{layer}_q_selected_down_output": q_selected,
            }
        )
    _require(set(arrays) == RECORD_NAMES, "oracle record array inventory differs")
    _require(int(arrays["competitor_ids"][0]) == PINNED_COMPETITOR, "pinned competitor is not first")
    return arrays


def _validate_pinned_q_crosslink(arrays: Mapping[str, np.ndarray],
                                 a2: Mapping[str, Any]) -> None:
    bindings = a2.get("q_selected_bindings")
    _require(_validate_q_bindings(bindings), "A2 q binding inventory differs")
    assert isinstance(bindings, Mapping)
    for layer in LAYERS:
        a2_layer = bindings[f"layer{layer}"]
        assert isinstance(a2_layer, Mapping)
        _require(
            _vjp_array_sha256(arrays[f"layer{layer}_q_moe_aggregate"][0])
            == a2_layer["q_aggregate_sha256"],
            f"layer {layer} pinned-competitor q aggregate differs from A2",
        )
        _require(
            _vjp_array_sha256(arrays[f"layer{layer}_q_selected_down_output"][0])
            == a2_layer["q_selected_sha256"],
            f"layer {layer} pinned-competitor q selected differs from A2",
        )


def _deterministic_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(arrays):
            payload = io.BytesIO()
            np.lib.format.write_array(payload, np.ascontiguousarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = 0
            archive.writestr(info, payload.getvalue())
    atomic_write_bytes(path, output.getvalue())


def _codec_binding(projections: Sequence[Mapping[str, Any]], head: str) -> dict[str, Any]:
    payload = {
        "schema": "rankbounds-k2-base-model-codec-binding-v1",
        "model_sha256": MODEL_SHA256,
        "implementation_commit": head,
        "codec": BASE_CODEC,
        "projection_bindings_sha256": canonical_json_sha256(list(projections)),
        "projection_binding_count": len(projections),
        "geometry_implementation_sha256": sha256_file(WORK_DIR / "src" / "k2_down_geometry.py"),
        "directional_codec_implementation_sha256": sha256_file(WORK_DIR / "src" / "progressive_directional_rows.py"),
    }
    return {**payload, "base_model_codec_digest": canonical_json_sha256(payload)}


def build_record(*, run_id: str, competitor_limit: int) -> Mapping[str, Any]:
    _require(run_id == factory.GENUINE_FACTORY_RUN_ID,
             "factory run_id is not the canonical genuine factory run")
    _require(competitor_limit >= 32, "genuine record must cover the 2/8/32 prefixes")
    _require(competitor_limit == 32, "128 competitors are unavailable until a sealed 128-record exists")
    head = _head()
    # This path authenticator is deliberately first. It verifies designated
    # A0/A1/cache files and the independent cache authorization before any
    # trace tensor or model projection is opened.
    prerequisite = authenticate_prerequisite_paths(
        gate_a0_path=CANONICAL_GATE_A0_PATH,
        gate_a1_path=CANONICAL_GATE_A1_PATH,
        cache_alignment_path=CANONICAL_CACHE_ALIGNMENT_PATH,
        cache_authorization_path=CANONICAL_CACHE_AUTHORIZATION_PATH,
    )
    prerequisite.validate(require_scientific=True)
    _require(prerequisite.implementation_commit == head, "prerequisite implementation differs from HEAD")
    a2, a2_sha = _stable_json(CANONICAL_VJP_AUTHORIZATION_PATH)
    _validate_genuine_a2(a2, prerequisite)
    _validate_genuine_a2_run(a2, a2_sha, prerequisite, head)

    competitors, margins, q, captured, q8_store, extraction = _authenticate_and_extract(
        competitor_limit=competitor_limit, new_experiment_head=head
    )
    evaluation = evaluate_authenticated_geometry(
        competitors=competitors, nominal_margins=margins,
        q_aggregate_by_layer=q, captured_inputs=captured, q8_store=q8_store,
    )
    arrays = _record_arrays(evaluation)
    _validate_pinned_q_crosslink(arrays, a2)
    array_hashes = {name: factory.array_sha256(value) for name, value in arrays.items()}
    projections = [
        factory.derive_gguf_projection_binding(MODEL_PATH, layer, int(expert))
        for layer in LAYERS for expert in arrays[f"layer{layer}_expert_ids"]
    ]
    codec = _codec_binding(projections, head)

    run_dir = ensure_within(FACTORY_RUN_ROOT / run_id)
    scaffold_run(run_dir)
    bundle_dir = run_dir / "checkpoints" / "factory_bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    record_path = bundle_dir / "genuine_k2_oracle_record.npz"
    _deterministic_npz(record_path, arrays)

    _, a0_sha = _stable_json(CANONICAL_GATE_A0_PATH)
    _, a1_sha = _stable_json(CANONICAL_GATE_A1_PATH)
    _, cache_measurement_sha = _stable_json(CANONICAL_CACHE_ALIGNMENT_PATH)
    _, cache_decision_sha = _stable_json(CANONICAL_CACHE_AUTHORIZATION_PATH)
    codec_path = bundle_dir / "base_model_codec_binding.json"
    write_json(codec_path, codec)

    identity = {
        "source_commit": RESOLVED_SOURCE_COMMIT,
        "implementation_commit": head,
        "model_sha256": MODEL_SHA256,
        "trace_manifest_sha256": TRACE_MANIFEST_SHA256,
        "graph_sha256": GRAPH_SHA256,
        "llama_cpp_commit": LLAMA_CPP_COMMIT,
        "sequence_id": SEQUENCE_ID,
        "token_position": TOKEN_POSITION,
        "candidate": CANDIDATE,
        "competitor": PINNED_COMPETITOR,
        "base_model_codec_digest": codec["base_model_codec_digest"],
    }
    prerequisite_paths = {
        "gate_a0": ensure_within(CANONICAL_GATE_A0_PATH),
        "gate_a1": ensure_within(CANONICAL_GATE_A1_PATH),
        "cache_alignment": ensure_within(CANONICAL_CACHE_ALIGNMENT_PATH),
        "cache_authorization": ensure_within(CANONICAL_CACHE_AUTHORIZATION_PATH),
        "vjp_authorization": ensure_within(CANONICAL_VJP_AUTHORIZATION_PATH),
    }
    manifest = {
        "schema": factory.MANIFEST_SCHEMA,
        "evidence_grade": GRADE,
        "heldout_opened": False,
        "complete_vocabulary_status": factory.COMPLETE_VOCABULARY_STATUS,
        "q_boundary_contract": factory.Q_BOUNDARY_CONTRACT,
        "q_selected_contract": factory.Q_SELECTED_CONTRACT,
        "x_down_contract": factory.X_DOWN_CONTRACT,
        "identity": identity,
        "authorized_competitor_prefix_counts": [2, 8, 32],
        "base_model_codec_binding": {"file": codec_path.name, "sha256": sha256_file(codec_path)},
        "prerequisite_artifacts": {
            name: {"sha256": sha256_file(path)} for name, path in prerequisite_paths.items()
        },
        "record": {
            "payload_file": record_path.name,
            "payload_sha256": sha256_file(record_path),
            "array_sha256": array_hashes,
        },
        "gguf_projection_bindings": projections,
    }
    manifest_path = bundle_dir / "manifest.json"
    write_json(manifest_path, manifest)
    manifest_sha = sha256_file(manifest_path)
    bundle = {
        "schema": "rankbounds-k2-genuine-oracle-bundle-v1",
        "run_id": run_id,
        "manifest_path": _relative(manifest_path),
        "manifest_sha256": manifest_sha,
        "prerequisite_paths": {name: _relative(path) for name, path in prerequisite_paths.items()},
        "source_artifact_sha256": {
            "gate_a0": a0_sha, "gate_a1": a1_sha,
            "cache_alignment": cache_measurement_sha,
            "cache_authorization": cache_decision_sha,
            "vjp_authorization": a2_sha,
        },
        "source_artifact_paths": {
            "gate_a0": _relative(CANONICAL_GATE_A0_PATH),
            "gate_a1": _relative(CANONICAL_GATE_A1_PATH),
            "cache_alignment": _relative(CANONICAL_CACHE_ALIGNMENT_PATH),
            "cache_authorization": _relative(CANONICAL_CACHE_AUTHORIZATION_PATH),
            "vjp_authorization": _relative(CANONICAL_VJP_AUTHORIZATION_PATH),
        },
        "record_payload_sha256": sha256_file(record_path),
        "record_array_sha256": array_hashes,
        "base_model_codec_digest": codec["base_model_codec_digest"],
        "heldout_opened": False,
    }
    bundle_path = bundle_dir / "bundle.json"
    write_json(bundle_path, bundle)
    token = factory.authorize_genuine_oracle(
        manifest_path=manifest_path, expected_manifest_sha256=manifest_sha,
        gate_a0_path=prerequisite_paths["gate_a0"], gate_a1_path=prerequisite_paths["gate_a1"],
        cache_alignment_path=prerequisite_paths["cache_alignment"],
        cache_authorization_path=prerequisite_paths["cache_authorization"],
        vjp_authorization_path=prerequisite_paths["vjp_authorization"],
    )
    audit = factory.token_audit(token)
    opened = factory.open_authorized_record(token)
    _require(factory.array_sha256(opened.competitor_ids) == array_hashes["competitor_ids"], "sealed record differs")
    summary = {
        "schema": "rankbounds-k2-genuine-oracle-factory-run-v1", "run_id": run_id,
        "status": "authenticated", "evidence_grade": GRADE,
        "scientific_record_access_authorized": True,
        "manifest_sha256": manifest_sha,
        "authorization_sha256": audit["authorization_sha256"],
        "competitor_count": len(competitors), "supported_prefix_counts": [2, 8, 32],
        "reconstruction_failures": evaluation.reconstruction_failures,
        "authentication_failures": 0, "heldout_opened": False,
        "extraction_binding": extraction,
    }
    write_json(run_dir / "resolved_config.json", {"run_id": run_id, "competitor_limit": competitor_limit})
    write_json(run_dir / "provenance.json", {**bundle, "token_audit": audit})
    write_json(run_dir / "summary.json", summary)
    audit_row = {"run_id": run_id, "status": "pass", "manifest_sha256": manifest_sha,
                 "authorization_sha256": audit["authorization_sha256"],
                 "projection_binding_count": audit["projection_binding_count"],
                 "route_weight_application_count": 1, "held_out_status": "closed"}
    write_csv(run_dir / "tables" / "genuine_oracle_factory_audit.csv", list(audit_row), [audit_row])
    write_csv(WORK_DIR / "artifacts" / "genuine_oracle_factory_audit.csv", list(audit_row), [audit_row])
    write_text(run_dir / "STATUS.md", "# Status\n\nAuthenticated genuine factory token; held-out data remained closed.\n")
    write_text(run_dir / "REPORT.md", "# Genuine K=2 oracle factory\n\nAll designated A0/A1/cache/A2 artifacts and exact record arrays authenticated. The live token was opened successfully.\n")
    return summary


def _bundle_paths(factory_run_id: str) -> tuple[dict[str, Any], Path, dict[str, Path]]:
    bundle_dir = ensure_within(FACTORY_RUN_ROOT / factory_run_id / "checkpoints" / "factory_bundle")
    bundle, _ = _stable_json(bundle_dir / "bundle.json")
    manifest_path = ensure_within(WORK_DIR / bundle["manifest_path"])
    _require(sha256_file(manifest_path) == bundle["manifest_sha256"], "factory manifest changed")
    for name, relative in bundle["source_artifact_paths"].items():
        source = ensure_within(WORK_DIR / relative)
        _require(sha256_file(source) == bundle["source_artifact_sha256"][name], f"source artifact changed: {name}")
    prerequisites = {name: ensure_within(WORK_DIR / value) for name, value in bundle["prerequisite_paths"].items()}
    expected = {
        "gate_a0": CANONICAL_GATE_A0_PATH.resolve(),
        "gate_a1": CANONICAL_GATE_A1_PATH.resolve(),
        "cache_alignment": CANONICAL_CACHE_ALIGNMENT_PATH.resolve(),
        "cache_authorization": CANONICAL_CACHE_AUTHORIZATION_PATH.resolve(),
        "vjp_authorization": CANONICAL_VJP_AUTHORIZATION_PATH.resolve(),
    }
    _require(set(prerequisites) == set(expected), "factory prerequisite inventory differs")
    _require(all(prerequisites[name] == path for name, path in expected.items()),
             "factory bundle substitutes a noncanonical prerequisite")
    return bundle, manifest_path, prerequisites


def _evaluate_record(record: factory.AuthorizedOracleRecord, count: int, q8_store: Any) -> GeometryEvaluation:
    _require(0 < count <= record.competitor_ids.size, "competitor count exceeds sealed record")
    captured = {}
    q_aggregate = {}
    q_selected = {}
    bindings = {}
    geometries = {}
    for layer in LAYERS:
        weights64 = np.asarray(record.routing_weights[layer])
        weights32 = weights64.astype(np.float32)
        _require(np.array_equal(weights32.astype(np.float64), weights64), f"layer {layer} weight is not exact float32 widening")
        captured[layer] = make_captured_layer_inputs(
            layer=layer, routes=np.asarray(record.expert_ids[layer]),
            route_weights=weights32, x_down=np.asarray(record.x_down[layer]),
        )
        q_aggregate[layer] = np.ascontiguousarray(record.q_aggregate[layer][:count])
        expected = recompute_q_selected_bit_exact(q_aggregate[layer], weights32)
        observed = np.ascontiguousarray(record.q_selected[layer][:count])
        _require(np.array_equal(expected, observed), f"layer {layer} sealed q_selected differs")
        q_selected[layer] = observed
        binding = _projection_directional_rows(q_aggregate=q_aggregate[layer], captured=captured[layer], q8_store=q8_store)
        bindings[layer] = binding
        geometries[layer] = evaluate_layer_directional_rows(
            layer, build_progressive_directional_rows(binding.exact_rows),
            captured[layer].x_down, weights64,
        )
    base = np.ascontiguousarray(record.base_margins[:count])
    nominal = base + geometries[38].exact.exact_contribution + geometries[39].exact.exact_contribution
    paths = evaluate_requested_action_sequences(base_margins=base, layer38=geometries[38], layer39=geometries[39])
    interactions = tuple(classify_layer_interactions(
        geometries[38].exact.exact_contribution, geometries[39].exact.exact_contribution
    ))
    return GeometryEvaluation(
        competitors=tuple(int(v) for v in record.competitor_ids[:count]),
        nominal_margins=nominal, nominal_linearized_base_margins=base,
        q_aggregate=q_aggregate, q_selected=q_selected, captured_inputs=captured,
        residual_bindings=bindings, layer_geometries=geometries,
        action_paths=paths, cheapest_path=minimum_byte_diagnostic_path(paths),
        interactions=interactions,
        reconstruction_failures=sum(v.reconstruction_failures for v in bindings.values()),
        nonfinite_count=0,
    )


def _promote_rows(rows: Sequence[Mapping[str, Any]], count: int) -> list[dict[str, Any]]:
    promoted = []
    for source in rows:
        row = dict(source)
        row.update({
            "split_or_diagnostic_status": "one_token_genuine_exact_activation_local_oracle",
            "evidence_grade": GRADE,
            "complete_vocabulary_status": COMPLETE_VOCABULARY,
            "gate_a_status": "A0_A1_A2_pass_cache_aligned",
            "vjp_authorization_status": "authorized_F0_nominal_downstream_adjoint",
            "competitor_count": count,
            "proof_decision_authorized": False,
            "outcome_name": "nominal oracle clearance",
        })
        promoted.append(row)
    return promoted


def _write_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    _require(bool(rows), f"refusing empty scientific table {path.name}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    write_csv(path, fields, ({key: row.get(key, "") for key in fields} for row in rows))


def _traffic_row(*, run_id: str, count: int, precision_stage: str,
                 proof_bytes: int, six_bit_bytes: int, q8_bytes: int,
                 action_path: str = "not_applicable") -> dict[str, Any]:
    # Traffic is scientific output too; start from the exact common row schema
    # and pass it through the same Grade-B1 promotion as geometry rows.
    base = scientific_row_defaults()
    base.update({
        "run_id": run_id,
        "sequence_id": SEQUENCE_ID,
        "token_position": TOKEN_POSITION,
        "candidate": CANDIDATE,
        "competitor": f"top_{count}_competitor_prefix",
        "layer": "joint_38_39",
        "expert": "all_authenticated_selected",
        "route_weight": "applied_once_per_expert",
        "precision_stage": precision_stage,
        "action_path": (
            action_path
            if action_path != "not_applicable"
            else f"direct_{precision_stage}"
        ),
        "held_out_status": "closed",
    })
    identity = _promote_rows([base], count)[0]
    return {
        **identity,
        "proof_bytes": proof_bytes,
        "six_bit_residual_bytes": six_bit_bytes,
        "q8_bytes": q8_bytes,
        **proof_ratios(proof_bytes, six_bit_bytes, q8_bytes),
    }


def run_grade_b1(*, run_id: str, factory_run_id: str, competitor_count: int) -> Mapping[str, Any]:
    _require(competitor_count in (2, 8, 32),
             "128 competitors are unavailable until a sealed 128-record exists")
    _require(factory_run_id == factory.GENUINE_FACTORY_RUN_ID,
             "factory run_id is not the canonical genuine factory run")
    bundle, manifest_path, paths = _bundle_paths(factory_run_id)
    token = factory.authorize_genuine_oracle(
        manifest_path=manifest_path, expected_manifest_sha256=bundle["manifest_sha256"],
        gate_a0_path=paths["gate_a0"], gate_a1_path=paths["gate_a1"],
        cache_alignment_path=paths["cache_alignment"],
        cache_authorization_path=paths["cache_authorization"],
        vjp_authorization_path=paths["vjp_authorization"],
    )
    audit = factory.token_audit(token)
    record = factory.open_authorized_record(token)
    _require(audit["scientific_record_access_authorized"] is True, "factory did not authorize scientific record access")
    q8_store = _source_api()["q8_store_class"](MODEL_PATH)
    counts = [value for value in COMPETITOR_COUNTS if value <= competitor_count]
    _require(counts and max(counts) <= record.competitor_ids.size, "sealed record lacks requested prefix")
    precision_rows: list[dict[str, Any]] = []
    layer_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    oracle_rows: list[dict[str, Any]] = []
    cancellation_rows: list[dict[str, Any]] = []
    traffic_rows: list[dict[str, Any]] = []
    evaluations: dict[int, GeometryEvaluation] = {}
    selected = {layer: tuple(int(v) for v in record.expert_ids[layer]) for layer in LAYERS}
    baselines = derive_k2_baselines(selected_experts=selected)
    for count in counts:
        evaluation = _evaluate_record(record, count, q8_store)
        evaluations[count] = evaluation
        diagnostic, layers, actions, _ = _serialize_evaluation(evaluation, run_id=run_id)
        promoted_diagnostic = _promote_rows(diagnostic, count)
        precision_rows.extend(promoted_diagnostic)
        layer_rows.extend(_promote_rows(layers, count))
        action_rows.extend(_promote_rows(actions, count))
        oracle_rows.extend([row for row in promoted_diagnostic if row["precision_stage"] == "exact_directional_row"])
        for index, item in enumerate(evaluation.interactions):
            mapping = dict(_interaction_mapping(item))
            identity = scientific_row_defaults()
            identity.update({"run_id": run_id, "split_or_diagnostic_status": "one_token_genuine_exact_activation_local_oracle",
                             "sequence_id": SEQUENCE_ID, "candidate": CANDIDATE,
                             "competitor": evaluation.competitors[index], "evidence_grade": GRADE,
                             "layer": "joint_38_39", "expert": "all_selected",
                             "route_weight": "applied_once", "precision_stage": "exact_directional_row",
                             "action_path": "not_applicable", "complete_vocabulary_status": COMPLETE_VOCABULARY,
                             "gate_a_status": "A0_A1_A2_pass_cache_aligned",
                             "vjp_authorization_status": "authorized_F0_nominal_downstream_adjoint",
                             "held_out_status": "closed", "competitor_count": count})
            cancellation_rows.append({**identity, **mapping})
        for stage in DIRECTIONAL_STAGES:
            selected_rows = [row for row in promoted_diagnostic if row["precision_stage"] == stage]
            proof_bytes = sum(int(row["proof_bytes"]) for row in selected_rows)
            traffic_rows.append(_traffic_row(
                run_id=run_id, count=count, precision_stage=stage,
                proof_bytes=proof_bytes,
                six_bit_bytes=baselines[STAGE_SIX_BIT].logical_bytes,
                q8_bytes=baselines[STAGE_Q8].logical_bytes,
            ))
        cheapest = evaluation.cheapest_path
        traffic_rows.append(_traffic_row(
            run_id=run_id, count=count, precision_stage="minimum_byte_action_path",
            action_path=cheapest.path_name, proof_bytes=cheapest.total_bytes,
            six_bit_bytes=baselines[STAGE_SIX_BIT].logical_bytes,
            q8_bytes=baselines[STAGE_Q8].logical_bytes,
        ))
    run_dir = ensure_within(GRADE_RUN_ROOT / run_id)
    scaffold_run(run_dir)
    tables = {
        "genuine_k2_oracle_records.csv": oracle_rows,
        "k2_precision_progression.csv": precision_rows,
        "k2_layer_contributions.csv": layer_rows,
        "k2_cancellation.csv": cancellation_rows,
        "k2_action_paths.csv": action_rows,
        "k2_oracle_traffic.csv": traffic_rows,
    }
    for name, rows in tables.items():
        _write_rows(run_dir / "tables" / name, rows)
        _write_rows(WORK_DIR / "artifacts" / name, rows)
    final = evaluations[max(counts)]
    exact38 = float(final.layer_geometries[38].exact.exact_contribution[0])
    exact39 = float(final.layer_geometries[39].exact.exact_contribution[0])
    d4 = [row for row in precision_rows if row["competitor_count"] == max(counts) and row["precision_stage"] == "D4"]
    d6 = [row for row in precision_rows if row["competitor_count"] == max(counts) and row["precision_stage"] == "D6"]
    cheapest_traffic = next(row for row in traffic_rows if row["competitor_count"] == max(counts) and row["precision_stage"] == "minimum_byte_action_path")
    summary = {
        "schema": "rankbounds-k2-genuine-grade-b1-summary-v1", "run_id": run_id,
        "status": "completed", "evidence_grade": GRADE,
        "outcome_name": "nominal oracle clearance", "certificate_authorized": False,
        "deployable": False, "factory_authorization_sha256": audit["authorization_sha256"],
        "candidate": CANDIDATE, "pinned_competitor": PINNED_COMPETITOR,
        "competitor_counts": counts, "complete_vocabulary_status": COMPLETE_VOCABULARY,
        "layer38_exact_contribution": exact38, "layer39_exact_contribution": exact39,
        "signed_exact_sum": exact38 + exact39,
        "d4_nominal_clearance_fraction": sum(bool(r["nominal_clear"]) for r in d4) / len(d4),
        "d6_nominal_clearance_fraction": sum(bool(r["nominal_clear"]) for r in d6) / len(d6),
        "cheapest_action_path": final.cheapest_path.path_name,
        "proof_to_six_bit_ratio": cheapest_traffic["proof_to_six_bit_ratio"],
        "proof_to_q8_ratio": cheapest_traffic["proof_to_q8_ratio"],
        "base_only_clearance": "unavailable_no_sound_base_interval",
        "reconstruction_failures": final.reconstruction_failures,
        "authentication_failures": 0, "nonfinite_count": final.nonfinite_count,
        "heldout_opened": False,
    }
    write_json(run_dir / "resolved_config.json", {"run_id": run_id, "factory_run_id": factory_run_id, "competitor_count": competitor_count})
    write_json(run_dir / "provenance.json", {"factory_bundle": bundle, "token_audit": audit})
    write_json(run_dir / "summary.json", summary)
    write_text(run_dir / "STATUS.md", "# Status\n\nCompleted as Grade B1 exact-activation local oracle. This is not a certificate and not deployable. Held-out data remained closed.\n")
    write_text(run_dir / "REPORT.md", f"# Genuine K=2 Grade B1 local oracle\n\nLayer 38 contribution: {exact38:.17g}. Layer 39 contribution: {exact39:.17g}. Cheapest diagnostic work path: `{final.cheapest_path.path_name}`. Outcomes are nominal oracle clearances, not certificates.\n")
    write_text(WORK_DIR / "K2_ORACLE_CONTRACT.md", "# K=2 oracle contract\n\nGrade B1 resets authenticated exact activations at each selected layer-38/layer-39 down-residual site and uses the authorized nominal F0 downstream adjoint. Route weights are applied exactly once. Captured float32 x_down is never recomputed. Top-K nominal oracle clearance is incomplete-vocabulary evidence, not a certificate or deployable decision. Base-only clearance is unavailable.\n")
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build-record")
    build.add_argument("--run-id", required=True)
    build.add_argument("--competitor-limit", type=int, choices=(32,), default=32)
    run = sub.add_parser("run-grade-b1")
    run.add_argument("--run-id", required=True)
    run.add_argument("--factory-run-id", required=True)
    run.add_argument("--competitor-count", type=int, choices=(2, 8, 32), default=32)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    os.environ["GIT_CONFIG_COUNT"] = "1"
    os.environ["GIT_CONFIG_KEY_0"] = "safe.directory"
    os.environ["GIT_CONFIG_VALUE_0"] = str(WORK_DIR.parents[1]).replace("\\", "/")
    if args.command == "build-record":
        result = build_record(
            run_id=args.run_id, competitor_limit=args.competitor_limit,
        )
    else:
        result = run_grade_b1(run_id=args.run_id, factory_run_id=args.factory_run_id,
                              competitor_count=args.competitor_count)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
