"""Deterministic content-addressed tests for the genuine adjoint inventory."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from experiments.rankbounds_k2_signed_directional_v1.src.adjoint_capture import (
    AdjointCaptureError,
    DATA_CLASS,
    EVIDENCE_GRADE,
    EXPECTED_MODEL_SHA256,
    EXPECTED_SOURCE_EXPERIMENT_HEAD,
    EXPECTED_SOURCE_PARENT_COMMIT,
    GATE_A_GRADE,
    GATE_B_GRADE,
    MANIFEST_SCHEMA,
    authenticate_adjoint_capture_manifest,
)


NEW_HEAD = "b" * 40
TRACE_SHA = "c" * 64


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def file_ref(path: Path, root: Path, *, array: np.ndarray | None = None) -> dict[str, Any]:
    payload = path.read_bytes()
    result: dict[str, Any] = {
        "relative_path": path.relative_to(root).as_posix(),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
    }
    if array is not None:
        result["dtype"] = array.dtype.str
        result["shape"] = list(array.shape)
    return result


def common_binding() -> dict[str, Any]:
    return {
        "data_class": DATA_CLASS,
        "source_parent_commit": EXPECTED_SOURCE_PARENT_COMMIT,
        "source_experiment_head": EXPECTED_SOURCE_EXPERIMENT_HEAD,
        "new_experiment_head": NEW_HEAD,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "trace_sha256": TRACE_SHA,
        "heldout_opened": False,
    }


def deterministic_norm(value: np.ndarray) -> float:
    return math.sqrt(math.fsum(float(item) * float(item) for item in value))


def deterministic_dot(left: np.ndarray, right: np.ndarray) -> float:
    return math.fsum(float(a) * float(b) for a, b in zip(left, right))


def build_manifest(
    root: Path,
    *,
    gate_a_passed: bool = True,
    heldout_opened: bool = False,
    q_dtype: np.dtype[Any] = np.dtype("<f8"),
    tamper_scalar: bool = False,
) -> Path:
    artifacts = root / "artifacts"
    arrays_dir = root / "arrays"
    artifacts.mkdir(parents=True)
    arrays_dir.mkdir(parents=True)
    binding = common_binding()
    evidence_payloads = {
        "model_verification": {**binding, "status": "passed"},
        "trace_manifest": {**binding, "status": "authenticated"},
        "split_manifest": {**binding, "status": "frozen", "split": "training"},
        "gate_a_trace_replay_vjp": {
            **binding,
            "gate": "A",
            "passed": gate_a_passed,
            "scientific_use_authorized": True,
            "evidence_grade": GATE_A_GRADE,
        },
        "gate_b_k2_oracle": {
            **binding,
            "gate": "B",
            "passed": True,
            "scientific_use_authorized": True,
            "evidence_grade": GATE_B_GRADE,
            "containment_failures": 0,
        },
    }
    artifact_refs: dict[str, Any] = {}
    for label, payload in evidence_payloads.items():
        path = artifacts / f"{label}.json"
        write_json(path, payload)
        artifact_refs[label] = file_ref(path, root)

    selected = np.arange(7, 15, dtype=np.int64)
    weights = np.linspace(0.05, 0.12, 8, dtype=np.float64)
    q = np.linspace(-1.0, 1.0, 2048, dtype=q_dtype)
    rtq = np.linspace(-0.5, 0.5, 512, dtype=np.float64)
    activation = np.linspace(0.25, 1.25, 512, dtype=np.float64)
    arrays = {
        "selected_expert_ids": selected,
        "routing_weights": weights,
        "q": q,
        "rtq": rtq,
        "activation": activation,
    }
    array_refs: dict[str, Any] = {}
    for name, array in arrays.items():
        path = arrays_dir / f"{name}.npy"
        np.save(path, array, allow_pickle=False)
        array_refs[name] = file_ref(path, root, array=array)
    q64 = np.asarray(q, dtype=np.float64)
    scalar = float(weights[0]) * deterministic_dot(rtq, activation)
    if tamper_scalar:
        scalar = np.nextafter(scalar, np.inf)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "data_class": DATA_CLASS,
        "evidence_grade": EVIDENCE_GRADE,
        "source_parent_commit": EXPECTED_SOURCE_PARENT_COMMIT,
        "source_experiment_head": EXPECTED_SOURCE_EXPERIMENT_HEAD,
        "new_experiment_head": NEW_HEAD,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "trace_sha256": TRACE_SHA,
        "split": "training",
        "heldout_opened": heldout_opened,
        "artifacts": artifact_refs,
        "records": [
            {
                "sequence": "controlled-sequence-001",
                "token_position": 3,
                "layer": 39,
                "projection": "down",
                "expert": 7,
                "candidate": 101,
                "competitor": 202,
                "candidate_margin": 1.25,
                "q_norm": deterministic_norm(q64),
                "rtq_norm": deterministic_norm(rtq),
                "residual_scalar": scalar,
                "arrays": array_refs,
            }
        ],
    }
    path = root / "manifest.json"
    write_json(path, manifest)
    return path


def test_authenticated_inventory_opens_hashes_and_rederives_every_record_input(tmp_path: Path) -> None:
    manifest = build_manifest(tmp_path)
    inventory = authenticate_adjoint_capture_manifest(manifest, max_records=1)
    assert inventory.all_inputs_hashed
    assert not inventory.heldout_opened
    assert inventory.scientific_status == "authenticated_training_inventory_only_not_a_certificate"
    assert set(inventory.artifact_sha256) == {
        "model_verification", "trace_manifest", "split_manifest",
        "gate_a_trace_replay_vjp", "gate_b_k2_oracle",
    }
    assert len(inventory.records) == 1
    record = inventory.records[0]
    assert record.layer == 39 and record.projection == "down"
    assert record.selected_expert_ids == tuple(range(7, 15))
    assert record.evidence_grade == EVIDENCE_GRADE


def test_inventory_blocks_failed_gate_heldout_and_missing_artifact(tmp_path: Path) -> None:
    failed_gate = build_manifest(tmp_path / "failed", gate_a_passed=False)
    with pytest.raises(AdjointCaptureError, match="Gate A"):
        authenticate_adjoint_capture_manifest(failed_gate)
    heldout = build_manifest(tmp_path / "heldout", heldout_opened=True)
    with pytest.raises(AdjointCaptureError, match="training"):
        authenticate_adjoint_capture_manifest(heldout)
    missing = build_manifest(tmp_path / "missing")
    payload = json.loads(missing.read_text(encoding="utf-8"))
    del payload["artifacts"]["trace_manifest"]
    write_json(missing, payload)
    with pytest.raises(AdjointCaptureError, match="incomplete"):
        authenticate_adjoint_capture_manifest(missing)


def test_inventory_rejects_dtype_promotion_and_rederived_scalar_tampering(tmp_path: Path) -> None:
    float32_manifest = build_manifest(tmp_path / "f32", q_dtype=np.dtype("<f4"))
    with pytest.raises(AdjointCaptureError, match="binary64"):
        authenticate_adjoint_capture_manifest(float32_manifest)
    tampered = build_manifest(tmp_path / "scalar", tamper_scalar=True)
    with pytest.raises(AdjointCaptureError, match="residual scalar"):
        authenticate_adjoint_capture_manifest(tampered)


def test_inventory_rejects_content_address_mismatch_and_record_limit(tmp_path: Path) -> None:
    manifest = build_manifest(tmp_path / "hash")
    q_path = manifest.parent / "arrays" / "q.npy"
    with q_path.open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(AdjointCaptureError, match="content-address"):
        authenticate_adjoint_capture_manifest(manifest)
    limited = build_manifest(tmp_path / "limit")
    payload = json.loads(limited.read_text(encoding="utf-8"))
    duplicate = dict(payload["records"][0])
    duplicate["competitor"] = 203
    payload["records"].append(duplicate)
    write_json(limited, payload)
    with pytest.raises(AdjointCaptureError, match="materialization limit"):
        authenticate_adjoint_capture_manifest(limited, max_records=1)


def test_inventory_rejects_wrong_commit_model_and_mutable_evidence_label(tmp_path: Path) -> None:
    for field, value, match in (
        ("source_experiment_head", "0" * 40, "experiment head"),
        ("model_sha256", "0" * 64, "model SHA"),
        ("evidence_grade", "GRADE_B2", "evidence grade"),
    ):
        root = tmp_path / field
        manifest = build_manifest(root)
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        payload[field] = value
        write_json(manifest, payload)
        with pytest.raises(AdjointCaptureError, match=match):
            authenticate_adjoint_capture_manifest(manifest)
