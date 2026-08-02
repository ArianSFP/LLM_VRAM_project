"""Fail-closed tests for the bounded genuine suffix-VJP diagnostic runner."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np


WORK_DIR = Path(__file__).resolve().parents[1]
SCRIPT = WORK_DIR / "scripts" / "run_genuine_suffix_vjp_diagnostic.py"


def _load_script():
    name = "rankbounds_test_genuine_suffix_vjp_diagnostic_entrypoint"
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _FakeCapture:
    def __init__(self, module):
        self.manifest_sha256 = module.CAPTURE_MANIFEST_SHA256
        self.replay_readiness = "ready"
        self._logits = np.array([1.0, 5.0, -2.0, 5.0], dtype=np.float32)

    def load_ordinal(self, token_position: int, ordinal: int) -> np.ndarray:
        assert token_position == 0
        assert ordinal == 3776
        return self._logits


class _FakeResult:
    def __init__(self, mapping):
        self._mapping = mapping

    def to_mapping(self):
        return json.loads(json.dumps(self._mapping))


def _fixture(tmp_path: Path, module, monkeypatch):
    repository = tmp_path / "r"
    work = repository / "experiments" / module.WORK_DIRECTORY_NAME
    capture = work / "traces" / "authenticated"
    provenance = work / "provenance"
    capture.mkdir(parents=True)
    provenance.mkdir()
    (work / "runs").mkdir()
    model = repository / "authoritative.gguf"
    model.write_bytes(b"fake-model-for-sealed-api-fixture")
    head = "a" * 40
    dependency_sha = "b" * 64
    freeze = {
        "schema": module.FREEZE_SCHEMA,
        "status": "implementation_frozen_only_no_operating_point",
        "source_parent_commit": module.SOURCE_PARENT_COMMIT,
        "source_experiment_head": module.SOURCE_EXPERIMENT_HEAD,
        "new_experiment_head": head,
        "model_sha256": module.MODEL_SHA256,
        "capture_manifest_sha256": module.CAPTURE_MANIFEST_SHA256,
        "sealed_vjp_dependency_sha256": {
            "src/genuine_suffix_vjp.py": dependency_sha,
        },
        "operating_point_frozen": False,
        "heldout_authorized": False,
        "heldout_opened": False,
        "gate_a_replay_agreement_passed": False,
        "scientific_use_authorized": False,
    }
    freeze_path = provenance / "implementation_freeze.json"
    freeze_path.write_text(json.dumps(freeze, sort_keys=True) + "\n", encoding="utf-8")
    monkeypatch.setattr(
        module,
        "_revalidate_freeze_repository",
        lambda actual_work, payload: (repository.resolve(), head),
    )
    output = work / "runs" / "k2_vjp" / "r"
    config = module.DiagnosticConfig(
        work_dir=work,
        capture_directory=capture,
        manifest_sha256=module.CAPTURE_MANIFEST_SHA256,
        model=model,
        implementation_freeze=freeze_path,
        output_directory=output,
        token_position=0,
        expected_candidate=1,
        expected_competitor=3,
        random_direction_count=1,
        sampled_coordinate_count=1,
        steps=(1.0e-4, 1.0e-5),
        new_experiment_head=head,
    )
    return repository, work, config, dependency_sha


def _api(module, work: Path, dependency_sha: str, *, authorize_science=False, reject_dependencies=False):
    dependency = {
        "relative_path": (
            f"experiments/{module.WORK_DIRECTORY_NAME}/src/genuine_suffix_vjp.py"
        ),
        "content_sha256": dependency_sha,
    }
    triad = {
        "source_parent_commit": module.SOURCE_PARENT_COMMIT,
        "source_experiment_head": module.SOURCE_EXPERIMENT_HEAD,
        "new_experiment_head": "a" * 40,
        "parent_source_merge_base": module.SOURCE_PARENT_COMMIT,
        "parent_source_ahead_by": 1,
        "parent_source_behind_by": 0,
        "new_source_merge_base": module.SOURCE_EXPERIMENT_HEAD,
        "new_experiment_ahead_by": 1,
        "new_experiment_behind_by": 0,
    }
    harness = _FakeResult(
        {
            "schema": "fake-sealed-harness",
            "factory_kind": module.GENUINE_FACTORY_KIND,
            "evidence_grade": module.PINNED_EVIDENCE_GRADE,
            "blocker": module.PINNED_BLOCKER,
            "scientific_use_authorized": bool(authorize_science),
            "gate_a_replay_agreement_passed": False,
            "vjp_validation_thresholds_enabled": False,
            "empirical_gate_a_reuse_authorized": False,
            "validation_thresholds": {"enabled": False},
        }
    )
    margin = _FakeResult(
        {
            "schema": "fake-margin",
            "candidate": 1,
            "competitor": 3,
            "harness_binding_sha256": "c" * 64,
            "harness_factory_kind": module.GENUINE_FACTORY_KIND,
            "evidence_grade": module.PINNED_EVIDENCE_GRADE,
            "blocker": module.PINNED_BLOCKER,
            "scientific_use_authorized": False,
            "gate_a_replay_agreement_passed": False,
        }
    )
    audit = _FakeResult(
        {
            "schema": "fake-audit",
            "candidate": 1,
            "competitor": 3,
            "evidence_grade": module.PINNED_EVIDENCE_GRADE,
            "scientific_use_authorized": False,
            "gate_a_replay_agreement_passed": False,
            "thresholds_enabled": False,
            "pass_status": "not_evaluated_thresholds_disabled",
            # The genuine dataclass serializes this field as a tuple.  Keep the
            # fixture faithful so the CSV writer cannot regress to list-only.
            "step_records": (
                {
                    "operation": "suffix_l38_output_to_margin",
                    "check_kind": "random_direction",
                    "sample_index": 0,
                    "coordinate": None,
                    "step": 1.0e-4,
                    "numeric_derivative": 0.25,
                    "analytic_derivative": 0.25,
                    "absolute_error": 0.0,
                    "true_relative_error": 0.0,
                    "true_relative_defined": True,
                    "selected_best_step": True,
                    "selected_worst_step": True,
                    "step_sensitivity_absolute": 0.0,
                },
            ),
        }
    )

    class Reader:
        def __init__(self, index):
            self.index = index

    def validate_dependencies(dependencies, actual_triad):
        if reject_dependencies:
            raise RuntimeError("uncommitted dependency bytes")
        assert tuple(dependencies) == (dependency,)
        assert actual_triad == triad

    return SimpleNamespace(
        authenticate_commit_triad=lambda head: triad,
        transitive_dependencies=lambda: (dependency,),
        validate_committed_dependencies=validate_dependencies,
        assemble_raw_capture=lambda *args, **kwargs: _FakeCapture(module),
        read_gguf_index=lambda path: SimpleNamespace(path=path),
        reader_class=Reader,
        authenticate_model_reader=lambda reader: SimpleNamespace(
            sha256=module.MODEL_SHA256
        ),
        build_harness=lambda *args, **kwargs: harness,
        reverse_margin=lambda *args, **kwargs: margin,
        audit_vjp=lambda *args, **kwargs: audit,
        genuine_factory_kind=module.GENUINE_FACTORY_KIND,
        evidence_grade=module.PINNED_EVIDENCE_GRADE,
        blocker=module.PINNED_BLOCKER,
        model_sha256=module.MODEL_SHA256,
        graph_sha256=module.GRAPH_SHA256,
        capture_map_sha256=module.CAPTURE_MAP_SHA256,
        llama_cpp_commit=module.LLAMA_CPP_COMMIT,
        final_logits_ordinal=module.FINAL_LOGITS_ORDINAL,
        vocabulary_rows=4,
    )


def test_diagnostic_writes_only_pre_gate_a_non_scientific_outputs(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script()
    _, work, config, dependency_sha = _fixture(tmp_path, module, monkeypatch)
    secret_marker = "must-not-be-serialized-94f6"
    monkeypatch.setenv("RUNPOD_API_KEY", secret_marker)
    code, result = module.run_entrypoint(
        config, api=_api(module, work, dependency_sha)
    )
    assert code == 0
    assert result["status"] == module.SUCCESS_STATUS
    assert result["candidate"] == 1
    assert result["competitor"] == 3
    assert result["scientific_use_authorized"] is False
    assert result["gate_a_replay_agreement_passed"] is False
    assert result["thresholds_enabled"] is False
    assert result["audit_pass_decision"] is None
    assert result["certificate_claimed"] is False
    assert result["stage_gate_claimed"] is False

    expected = {
        "resolved_config.json",
        "provenance.json",
        "harness.json",
        "margin_vjp.json",
        "audit.json",
        "summary.json",
        "STATUS.md",
        "REPORT.md",
        "tables",
        "plots",
        "checkpoints",
        "logs",
        "failures",
    }
    assert {path.name for path in config.output_directory.iterdir()} == expected
    table = config.output_directory / "tables" / "vjp_finite_difference_audit.csv"
    assert table.is_file()
    combined = b"".join(
        path.read_bytes()
        for path in config.output_directory.rglob("*")
        if path.is_file()
    )
    assert secret_marker.encode("ascii") not in combined
    assert b'"scientific_use_authorized": true' not in combined
    assert b'"gate_a_replay_agreement_passed": true' not in combined


def test_diagnostic_rejects_any_science_authorization_and_records_blocker(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script()
    _, work, config, dependency_sha = _fixture(tmp_path, module, monkeypatch)
    code, result = module.run_entrypoint(
        config,
        api=_api(module, work, dependency_sha, authorize_science=True),
    )
    assert code == 2
    assert "attempted to authorize scientific_use_authorized" in result["reason"]
    failure = json.loads(
        (config.output_directory / "failures" / "failure.json").read_text(
            encoding="utf-8"
        )
    )
    summary = json.loads(
        (config.output_directory / "summary.json").read_text(encoding="utf-8")
    )
    assert failure["scientific_use_authorized"] is False
    assert failure["gate_a_replay_agreement_passed"] is False
    assert summary["status"] == module.BLOCKED_STATUS
    assert not (config.output_directory / "harness.json").exists()


def test_diagnostic_refuses_uncommitted_dependencies_before_creating_run(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script()
    _, work, config, dependency_sha = _fixture(tmp_path, module, monkeypatch)
    code, result = module.run_entrypoint(
        config,
        api=_api(module, work, dependency_sha, reject_dependencies=True),
    )
    assert code == 2
    assert "uncommitted dependency bytes" in result["reason"]
    assert not config.output_directory.exists()


def test_diagnostic_refuses_authorizing_freeze_before_loading_science(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script()
    _, work, config, dependency_sha = _fixture(tmp_path, module, monkeypatch)
    freeze = json.loads(config.implementation_freeze.read_text(encoding="utf-8"))
    freeze["scientific_use_authorized"] = True
    config.implementation_freeze.write_text(
        json.dumps(freeze, sort_keys=True) + "\n", encoding="utf-8"
    )
    code, result = module.run_entrypoint(
        config, api=_api(module, work, dependency_sha)
    )
    assert code == 2
    assert "freeze attempted to authorize scientific_use_authorized" in result["reason"]
    assert not config.output_directory.exists()
