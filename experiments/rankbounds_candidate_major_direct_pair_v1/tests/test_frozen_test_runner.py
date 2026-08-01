from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
SRC = WORK_DIR / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import frozen_test_runner as runner  # noqa: E402


def test_preflight_is_read_only_and_reports_zero_test_payload_reads() -> None:
    before = (WORK_DIR / "config/test_access.json").read_bytes()
    result = runner.preflight(WORK_DIR)
    after = (WORK_DIR / "config/test_access.json").read_bytes()
    assert result["ready"] is True
    assert result["test_payload_reads"] == 0
    assert before == after


def test_scientific_runner_rejects_closed_test_before_loading_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    touched = False

    def forbidden(**kwargs):
        nonlocal touched
        touched = True
        raise AssertionError("test loader must not run before a valid one-time claim")

    monkeypatch.setattr(runner, "load_genuine_test_inputs", forbidden)
    with pytest.raises(runner.FrozenTestFailure, match="claim|inconsistent"):
        runner.run_frozen(WORK_DIR)
    assert not touched


def test_fixed_test_sequence_allowlist_is_complete_and_non_validation() -> None:
    from genuine_inputs import TEST_SEQUENCE_IDS

    assert TEST_SEQUENCE_IDS == (
        "code_test_01",
        "technical_test_01",
        "dialogue_test_01",
        "long_context_test_01",
    )
    assert len(set(TEST_SEQUENCE_IDS)) == 4
    assert all("_test_" in value and "_val_" not in value for value in TEST_SEQUENCE_IDS)


def test_current_access_state_remains_closed() -> None:
    access = json.loads((WORK_DIR / "config/test_access.json").read_text(encoding="utf-8"))
    assert access["test_authorized"] is False
    assert access["test_opened"] is False
    assert access["test_payload_files_read"] == 0
