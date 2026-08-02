from __future__ import annotations

from dataclasses import replace
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
MODULE_PATH = WORK_DIR / "src" / "input_verification.py"
SPEC = importlib.util.spec_from_file_location("rankbounds_k2_input_verification_test", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
verification = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = verification
SPEC.loader.exec_module(verification)


def run_git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def initialize_repo(path: Path) -> None:
    path.mkdir(parents=True)
    run_git(path, "init", "-q")
    run_git(path, "config", "user.name", "Provenance Test")
    run_git(path, "config", "user.email", "provenance@example.invalid")


def test_inventory_binds_tracked_files_and_records_auxiliary(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    initialize_repo(repo)
    source = repo / "scientific"
    source.mkdir()
    (source / "input.txt").write_text("fixed\n", encoding="utf-8")
    run_git(repo, "add", "scientific/input.txt")
    run_git(repo, "commit", "-qm", "scientific input")
    (source / "cache.tmp").write_text("auxiliary\n", encoding="utf-8")

    manifest = verification.inventory_tree(
        repo, "scientific", label="source", phase="before"
    )

    assert manifest["scientific_status"] == "pass"
    assert manifest["tracked_file_count"] == 1
    assert manifest["auxiliary_file_count"] == 1
    assert manifest["tracked_files"][0]["relative_path"] == "scientific/input.txt"
    assert manifest["auxiliary_files"][0]["relative_path"] == "scientific/cache.tmp"


def test_tree_comparison_fails_closed_on_tracked_change() -> None:
    before = {
        "prefix": "source",
        "tracked_file_count": 1,
        "tracked_total_bytes": 5,
        "tracked_aggregate_sha256": "a",
        "auxiliary_file_count": 1,
        "auxiliary_total_bytes": 2,
        "auxiliary_aggregate_sha256": "x",
        "enumeration_errors": [],
    }
    after = dict(before, tracked_aggregate_sha256="b")
    failures, warnings = verification.compare_tree_manifests(before, after, "source")
    assert failures == ["source tracked_aggregate_sha256 changed: 'a' -> 'b'"]
    assert warnings == []


def test_tree_comparison_records_auxiliary_change_without_scientific_failure() -> None:
    before = {
        "prefix": "source",
        "tracked_file_count": 1,
        "tracked_total_bytes": 5,
        "tracked_aggregate_sha256": "a",
        "auxiliary_file_count": 1,
        "auxiliary_total_bytes": 2,
        "auxiliary_aggregate_sha256": "x",
        "enumeration_errors": [],
    }
    after = dict(before, auxiliary_aggregate_sha256="y")
    failures, warnings = verification.compare_tree_manifests(before, after, "source")
    assert failures == []
    assert warnings == ["source non-scientific auxiliary_aggregate_sha256 changed"]


def test_known_untracked_roots_are_tolerated_and_hashed() -> None:
    first = verification.summarize_untracked(
        ["infra/state/a.json", "experiments/rankbounds_nvme_sealing_v1/cache.bin"],
        ("infra", "experiments/rankbounds_nvme_sealing_v1"),
    )
    second = verification.summarize_untracked(
        ["experiments/rankbounds_nvme_sealing_v1/cache.bin", "infra/state/a.json"],
        ("infra", "experiments/rankbounds_nvme_sealing_v1"),
    )
    assert first == second
    assert first["unexpected_file_count"] == 0
    assert [row["file_count"] for row in first["allowed_groups"]] == [1, 1]


class FakeTensor:
    def __init__(self, name: str, dimensions: tuple[int, ...], type_name: str = "Q8_0"):
        self.name = name
        self.dimensions = dimensions
        self.type_name = type_name


def fake_gguf(*, wrong_gate: bool = False) -> SimpleNamespace:
    tensors = []
    for layer in range(40):
        for projection in ("gate", "up", "down"):
            dimensions = (
                (2048, 512, 256)
                if projection in {"gate", "up"}
                else (512, 2048, 256)
            )
            if wrong_gate and layer == 38 and projection == "gate":
                dimensions = (2048, 511, 256)
            tensors.append(FakeTensor(f"blk.{layer}.ffn_{projection}_exps.weight", dimensions))
    tensors.append(FakeTensor("output.weight", (2048, 248320)))
    return SimpleNamespace(
        version=3,
        metadata=dict(verification.DEFAULT_SPEC.expected_metadata),
        tensors=tensors,
    )


@pytest.mark.parametrize("wrong_gate,expected_status", [(False, "verified"), (True, "blocked")])
def test_model_geometry_is_checked_independently(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wrong_gate: bool,
    expected_status: str,
) -> None:
    repo = tmp_path / "repo"
    parser_path = repo / "experiments/rankbounds_token_certification_v1/src/rankbounds_nvme/gguf.py"
    parser_path.parent.mkdir(parents=True)
    parser_path.write_text("# parser placeholder\n", encoding="utf-8")
    model = repo / "model.gguf"
    model.write_bytes(b"synthetic-model")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    spec = replace(
        verification.DEFAULT_SPEC,
        model_relative="model.gguf",
        model_sha256=digest,
        model_bytes=model.stat().st_size,
    )
    monkeypatch.setattr(
        verification,
        "_load_module",
        lambda _path: SimpleNamespace(read_gguf=lambda _model, validate=False: fake_gguf(wrong_gate=wrong_gate)),
    )

    result = verification.verify_model(repo, spec, phase="before")

    assert result["status"] == expected_status
    assert result["sha256_observed"] == digest
    assert result["geometry"]["routed_tensor_count"] == 120
    if wrong_gate:
        assert any("blk.38.ffn_gate_exps.weight" in item for item in result["failures"])
    else:
        assert result["failures"] == []


def test_declared_inputs_fail_closed_when_missing() -> None:
    manifests = {
        "source": {"tracked_files": [], "auxiliary_files": []},
        "final_down_source": {"tracked_files": [], "auxiliary_files": []},
        "trace_source": {"tracked_files": [], "auxiliary_files": []},
    }
    model = {"bytes_observed": 1, "sha256_observed": "0" * 64}
    spec = replace(
        verification.DEFAULT_SPEC,
        declared_files=(("missing", "source/missing.json"),),
        trace_corpus_relative="trace",
    )
    result = verification.declared_inputs_manifest(
        manifests, model, spec, phase="before"
    )
    assert result["status"] == "blocked"
    assert result["failures"] == [
        "declared input missing from inventories: source/missing.json",
        "declared trace corpus inventory is empty",
    ]


def test_trace_corpus_binds_only_tracked_payloads() -> None:
    tracked = {
        "relative_path": "trace/corpus/token_000.npz",
        "bytes": 7,
        "sha256": "1" * 64,
    }
    auxiliary = {
        "relative_path": "trace/corpus/cache.tmp",
        "bytes": 9,
        "sha256": "2" * 64,
    }
    manifests = {
        "source": {"tracked_files": [], "auxiliary_files": []},
        "final_down_source": {"tracked_files": [], "auxiliary_files": []},
        "trace_source": {
            "tracked_files": [tracked],
            "auxiliary_files": [auxiliary],
        },
    }
    model = {"bytes_observed": 1, "sha256_observed": "0" * 64}
    spec = replace(
        verification.DEFAULT_SPEC,
        declared_files=(("trace_payload", "trace/corpus/token_000.npz"),),
        trace_corpus_relative="trace/corpus",
    )
    result = verification.declared_inputs_manifest(
        manifests, model, spec, phase="before"
    )
    assert result["status"] == "pass"
    assert result["trace_corpus"]["file_count"] == 1
    assert result["trace_corpus"]["files"] == [tracked]
