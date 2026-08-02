"""Deterministic tests for the implementation-only freeze entrypoint."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
SCRIPT = WORK_DIR / "scripts" / "freeze_implementation.py"


def _load_script():
    name = "rankbounds_test_freeze_implementation_entrypoint"
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _git(repository: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", *arguments],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return completed.stdout.strip()


def _commit(repository: Path, message: str) -> str:
    _git(repository, "add", "--all")
    _git(repository, "commit", "-m", message)
    return _git(repository, "rev-parse", "HEAD")


def _repository_fixture(tmp_path: Path, module, monkeypatch):
    repository = tmp_path / "repository"
    repository.mkdir()
    _git(repository, "init")
    _git(repository, "config", "user.name", "Rankbounds Test")
    _git(repository, "config", "user.email", "rankbounds-test@example.invalid")
    _git(repository, "config", "core.autocrlf", "false")
    (repository / "parent.txt").write_bytes(b"parent\n")
    parent = _commit(repository, "parent")
    (repository / "source.txt").write_bytes(b"source experiment\n")
    source = _commit(repository, "source experiment")
    monkeypatch.setattr(module, "SOURCE_PARENT_COMMIT", parent)
    monkeypatch.setattr(module, "SOURCE_EXPERIMENT_HEAD", source)

    work = repository / "experiments" / module.WORK_DIRECTORY_NAME
    for directory in ("src", "scripts", "tests", "config", "provenance"):
        (work / directory).mkdir(parents=True, exist_ok=True)
    for index, relative in enumerate(module.SEALED_VJP_DEPENDENCIES):
        target = work / Path(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(f"dependency-{index}\n".encode("ascii"))
    (work / "scripts" / "entrypoint.py").write_bytes(b"print('entrypoint')\n")
    (work / "tests" / "test_marker.py").write_bytes(b"def test_marker(): assert True\n")
    (work / "config" / "experiment.json").write_bytes(b"{\"stage\":\"pre-gate-a\"}\n")
    new_head = _commit(repository, "new experiment implementation")
    return repository, work, parent, source, new_head


def test_freeze_hashes_clean_committed_bytes_and_records_commit_triad(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_script()
    repository, work, parent, source, new_head = _repository_fixture(
        tmp_path, module, monkeypatch
    )
    payload = module.build_freeze_manifest(work, requested_head=new_head)

    assert payload["source_parent_commit"] == parent
    assert payload["source_experiment_head"] == source
    assert payload["new_experiment_head"] == new_head
    assert payload["parent_source_ahead_by"] == 1
    assert payload["parent_source_behind_by"] == 0
    assert payload["new_experiment_ahead_by"] == 1
    assert payload["new_experiment_behind_by"] == 0
    assert payload["status"] == "implementation_frozen_only_no_operating_point"
    assert payload["operating_point_frozen"] is False
    assert payload["heldout_authorized"] is False
    assert payload["heldout_opened"] is False
    assert payload["gate_a_replay_agreement_passed"] is False
    assert payload["scientific_use_authorized"] is False

    records = {item["relative_path"]: item for item in payload["implementation_files"]}
    assert set(module.SEALED_VJP_DEPENDENCIES) <= set(records)
    for relative, record in records.items():
        committed = subprocess.run(
            ["git", "show", f"HEAD:experiments/{module.WORK_DIRECTORY_NAME}/{relative}"],
            cwd=repository,
            check=True,
            capture_output=True,
        ).stdout
        assert record["bytes"] == len(committed)
        assert record["sha256"] == hashlib.sha256(committed).hexdigest()
    assert payload["sealed_vjp_dependency_sha256"] == {
        relative: records[relative]["sha256"]
        for relative in module.SEALED_VJP_DEPENDENCIES
    }

    output = work / "provenance" / "implementation_freeze.json"
    module.write_freeze(output, payload, work)
    serialized = json.loads(output.read_text(encoding="utf-8"))
    assert serialized["code_tree_sha256"] == payload["code_tree_sha256"]
    assert serialized["operating_point_frozen"] is False


def test_freeze_refuses_dirty_implementation_bytes(tmp_path: Path, monkeypatch) -> None:
    module = _load_script()
    _, work, _, _, new_head = _repository_fixture(tmp_path, module, monkeypatch)
    dirty = work / module.SEALED_VJP_DEPENDENCIES[0]
    dirty.write_bytes(dirty.read_bytes() + b"uncommitted\n")
    with pytest.raises(module.FreezeError, match="not clean"):
        module.build_freeze_manifest(work, requested_head=new_head)


def test_freeze_refuses_untracked_implementation_file(tmp_path: Path, monkeypatch) -> None:
    module = _load_script()
    _, work, _, _, new_head = _repository_fixture(tmp_path, module, monkeypatch)
    (work / "src" / "uncommitted_dependency.py").write_bytes(b"uncommitted = True\n")
    with pytest.raises(module.FreezeError, match="not clean"):
        module.build_freeze_manifest(work, requested_head=new_head)


def test_freeze_refuses_path_escape_and_overwrite(tmp_path: Path, monkeypatch) -> None:
    module = _load_script()
    _, work, _, _, new_head = _repository_fixture(tmp_path, module, monkeypatch)
    payload = module.build_freeze_manifest(work, requested_head=new_head)
    with pytest.raises(module.FreezeError, match="must be exactly"):
        module.write_freeze(tmp_path / "escaped.json", payload, work)

    output = work / "provenance" / "implementation_freeze.json"
    module.write_freeze(output, payload, work)
    with pytest.raises(module.FreezeError, match="refusing to overwrite"):
        module.write_freeze(output, payload, work)
