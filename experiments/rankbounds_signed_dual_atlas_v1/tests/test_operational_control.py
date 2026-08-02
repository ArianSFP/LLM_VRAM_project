from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = WORK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from operational_control import (  # noqa: E402
    FROZEN_SCHEMA,
    GATE_SCHEMA,
    MODEL_SHA256,
    OperationalRefusal,
    check_combined_prerequisites,
    check_resume_prerequisites,
    extract_progressive_dual,
    freeze_operating_point,
    mark_mtp_unavailable,
    validate_dual_pilot,
    validate_frozen_operating_point,
    validation_gate_failures,
)


def _json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _valid_gate() -> dict[str, object]:
    return {
        "schema": GATE_SCHEMA,
        "status": "pass",
        "test_opened": False,
        "material_savings_before_exact_dual_fallback": True,
        "containment_failures": 0,
        "false_certificates": 0,
        "top_two_continuous_clearance_rate": 0.96875,
        "full_vocabulary_continuous_certification_rate": 0.8125,
        "median_logical_proof_bytes_per_token": 200_000,
        "p95_logical_proof_bytes_per_token": 1_900_000,
        "exact_dual_fallback_rate": 0.1875,
        "expert_weight_fallback_rate": 0.09375,
        "operating_point": {
            "code_tree_hash": "a" * 64,
            "source_trace_hashes": {"train": "b" * 64, "validation": "c" * 64},
            "model_hash": MODEL_SHA256,
            "selected_candidate_source": "rank0_shadow",
            "selected_proof_cascade": ["atlas", "D8", "exact_D"],
            "selected_dual_encoding": "direct_D_nested_power2",
            "selected_block_sizes": {"dual": 16, "tree": 32},
            "selected_codebook": {"id": "frozen-codebook", "sha256": "d" * 64},
            "selected_atlas": {"id": "train-only-atlas", "sha256": "e" * 64},
            "selected_vocabulary_tree": {"id": "full-tree", "sha256": "f" * 64},
            "selected_database_layout": {"alignment": 4096},
            "selected_stopping_thresholds": {"strict_margin": 0.0},
            "validation_table_hashes": {"cascade.csv": "1" * 64},
            "software_environment_hashes": {"environment.json": "2" * 64},
        },
    }


def _fake_dual_run(root: Path, split: str = "validation") -> None:
    run = root / "runs" / "dual_pilot_k8"
    table_dir = run / "tables"
    table_dir.mkdir(parents=True)
    tables = {}
    for filename in (
        "progressive_dual_precision.csv",
        "dual_precision_first_clear.csv",
    ):
        path = table_dir / filename
        path.write_text(
            "split,sequence,value\n"
            f"{split},sequence_validation_01,1\n",
            encoding="utf-8",
        )
        tables[f"tables/{filename}"] = _hash(path)
    _json(
        run / "summary.json",
        {
            "schema": "rankbounds-signed-dual-pilot-v1",
            "status": "pass",
            "run_id": "dual_pilot_k8",
            "model_sha256": MODEL_SHA256,
            "new_method_test_opened": False,
            "evidence_grade": "grade_b_contained_pairs_incomplete_vocabulary",
            "full_vocabulary_status": "not_covered",
            "grade_b2_certificate_claim": False,
            "claim_scope": "top-K only",
            "tokens": {"train": 64, "validation": 32, "total": 96},
            "soundness": {
                "false_certificates": 0,
                "hidden_containment_failures": 0,
                "high_precision_audit_failures": 0,
                "pair_containment_failures": 0,
            },
            "outputs": tables,
        },
    )


def test_freeze_refuses_absent_gate_without_mutating_config(
    tmp_path: Path,
) -> None:
    root = tmp_path / "work"
    current = {
        "schema": FROZEN_SCHEMA,
        "frozen": False,
        "test_authorized": False,
        "test_opened": False,
    }
    _json(root / "config" / "frozen_operating_point.json", current)
    before = (root / "config" / "frozen_operating_point.json").read_bytes()
    with pytest.raises(OperationalRefusal, match="required JSON is absent"):
        freeze_operating_point(root)
    assert (root / "config" / "frozen_operating_point.json").read_bytes() == before


def test_gate_thresholds_fail_closed() -> None:
    gate = _valid_gate()
    gate["containment_failures"] = 1
    gate["top_two_continuous_clearance_rate"] = 0.94
    gate["median_logical_proof_bytes_per_token"] = 262_145
    failures = validation_gate_failures(gate)
    assert "containment_failures must equal 0" in failures
    assert any("top_two_continuous_clearance_rate" in item for item in failures)
    assert any("median_logical_proof_bytes_per_token" in item for item in failures)


def test_passing_gate_freezes_and_is_hash_linked_without_test_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "work"
    gate_path = root / "runs" / "combined_cascade" / "validation_gate.json"
    _json(gate_path, _valid_gate())
    tripwire = root / "traces" / "closed_new_method_test_payload.bin"
    tripwire.parent.mkdir(parents=True)
    tripwire.write_bytes(b"must not be read")
    accessed: list[Path] = []
    original_open = Path.open

    def guarded_open(self: Path, *args: object, **kwargs: object):
        path = self.resolve()
        if path == tripwire.resolve():
            raise AssertionError("closed test payload was accessed")
        accessed.append(path)
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    frozen = freeze_operating_point(root)
    assert frozen["frozen"] is True
    assert frozen["test_opened"] is False
    assert frozen["validation_gate_sha256"] == _hash(gate_path)
    assert validate_frozen_operating_point(root)["test_authorized"] is True
    assert tripwire.resolve() not in accessed

    gate = _valid_gate()
    gate["p95_logical_proof_bytes_per_token"] = 1_899_999
    _json(gate_path, gate)
    with pytest.raises(OperationalRefusal, match="gate hash changed"):
        validate_frozen_operating_point(root)


def test_progressive_extraction_checks_hashes_and_copies_exactly(
    tmp_path: Path,
) -> None:
    root = tmp_path / "work"
    root.mkdir()
    _fake_dual_run(root)
    validated = validate_dual_pilot(root, "dual_pilot_k8")
    assert validated["tokens"]["validation"] == 32
    summary = extract_progressive_dual(root, "dual_pilot_k8")
    assert summary["status"] == "pass"
    assert summary["grade_b2_certificate_claim"] is False
    assert summary["full_vocabulary_status"] == "not_covered"
    for filename in (
        "progressive_dual_precision.csv",
        "dual_precision_first_clear.csv",
    ):
        source = root / "runs" / "dual_pilot_k8" / "tables" / filename
        copied = root / "runs" / "progressive_dual" / "tables" / filename
        assert copied.read_bytes() == source.read_bytes()


def test_progressive_extraction_rejects_closed_test_rows(
    tmp_path: Path,
) -> None:
    root = tmp_path / "work"
    root.mkdir()
    _fake_dual_run(root, split="test")
    with pytest.raises(OperationalRefusal, match="closed test split"):
        validate_dual_pilot(root, "dual_pilot_k8")


def test_combined_cascade_missing_prerequisites_refuses(
    tmp_path: Path,
) -> None:
    root = tmp_path / "work"
    root.mkdir()
    with pytest.raises(OperationalRefusal, match="COMBINED CASCADE REFUSED"):
        check_combined_prerequisites(root)


def test_combined_cascade_accepts_passed_incomplete_tree_for_honest_run(
    tmp_path: Path,
) -> None:
    root = tmp_path / "work"
    root.mkdir()
    for run_id in (
        "progressive_dual",
        "activation_codebooks",
        "scalar_lookup",
        "proof_atlas",
        "vocabulary_tree",
    ):
        _json(
            root / "runs" / run_id / "summary.json",
            {
                "status": "pass",
                "new_method_test_opened": False,
                "containment_failures": 0,
                "false_certificates": 0,
                "full_vocabulary_status": (
                    "incomplete" if run_id == "vocabulary_tree" else "n/a"
                ),
            },
        )
    result = check_combined_prerequisites(root)
    assert result["status"] == "prerequisites_pass"
    assert result["new_method_test_opened"] is False


def test_mtp_unavailable_record_has_no_measurement_rows(
    tmp_path: Path,
) -> None:
    root = tmp_path / "work"
    root.mkdir()
    summary = mark_mtp_unavailable(root)
    assert summary["status"] == "unavailable"
    assert summary["measurement_rows"] == 0
    assert summary["new_method_test_opened"] is False
    table = root / "runs" / "mtp_prefetch_simulation" / "tables" / "mtp_proof_prefetch.csv"
    with table.open(newline="", encoding="utf-8") as handle:
        assert list(csv.DictReader(handle)) == []


def test_resume_check_reads_only_administrative_manifests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "work"
    root.mkdir()
    _json(
        root / "runs" / "baseline_reproduction" / "summary.json",
        {"status": "pass", "test_opened": False},
    )
    _json(
        root / "runs" / "folded_head" / "summary.json",
        {"status": "pass", "new_method_test_opened": False},
    )
    _json(
        root / "provenance" / "model_verification.json",
        {
            "status": "verified",
            "sha256_match": True,
            "sha256_observed": MODEL_SHA256,
        },
    )
    _json(
        root / "config" / "frozen_operating_point.json",
        {"frozen": False, "test_opened": False},
    )
    tripwire = root / "traces" / "new_method_test_payload.bin"
    tripwire.parent.mkdir(parents=True)
    tripwire.write_bytes(b"closed")
    original_open = Path.open

    def guarded_open(self: Path, *args: object, **kwargs: object):
        if self.resolve() == tripwire.resolve():
            raise AssertionError("closed test payload was accessed")
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    result = check_resume_prerequisites(root)
    assert result["status"] == "resume_prerequisites_pass"
    assert result["test_opened"] is False


def test_checked_in_configs_parse_and_codebook_hashes_match() -> None:
    required = (
        "experiment.json",
        "representations.json",
        "codebooks.json",
        "atlas.json",
        "vocabulary_tree.json",
        "cascade.json",
        "split_manifest.json",
        "frozen_operating_point.json",
    )
    for filename in required:
        value = json.loads((WORK_DIR / "config" / filename).read_text("utf-8"))
        assert isinstance(value, dict)

    config = json.loads(
        (WORK_DIR / "config" / "codebooks.json").read_text("utf-8")
    )
    assert config["test_vectors_used"] == 0
    assert config["validation_vectors_used_for_training"] == 0
    assert config["certificate_claim"] is False
    assert len(config["models"]) == 6
    for model in config["models"]:
        directory = WORK_DIR / "codebooks" / model["id"]
        assert _hash(directory / "model.json") == model["model_json_sha256"]
        assert _hash(directory / "checksums.json") == model["checksums_json_sha256"]


def test_required_wrappers_have_no_bytecode_and_test_gate_order() -> None:
    names = (
        "run_progressive_dual.ps1",
        "run_combined_cascade.ps1",
        "freeze_operating_point.ps1",
        "run_frozen_test.ps1",
        "run_dynamic_q8_study.ps1",
        "run_mtp_prefetch_simulation.ps1",
        "resume_experiment.ps1",
    )
    for name in names:
        text = (WORK_DIR / "scripts" / name).read_text(encoding="utf-8")
        assert 'PYTHONDONTWRITEBYTECODE = "1"' in text
        assert "-B" in text
        assert "tmp\\" in text
    frozen = (
        WORK_DIR / "scripts" / "run_frozen_test.ps1"
    ).read_text(encoding="utf-8")
    assert frozen.index("check-frozen") < frozen.index(
        "Test-Path -LiteralPath $FrozenRunner"
    )
    dynamic = (
        WORK_DIR / "scripts" / "run_dynamic_q8_study.ps1"
    ).read_text(encoding="utf-8")
    assert "test_dynamic_q8_head.py" in dynamic
    assert "check-dynamic" in dynamic
