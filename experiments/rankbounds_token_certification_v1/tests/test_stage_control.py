from __future__ import annotations

from pathlib import Path

import pytest

import stage_control


def test_safe_run_dir_rejects_escape() -> None:
    with pytest.raises(ValueError):
        stage_control._safe_run_dir("../outside")


def test_gap_is_fail_closed() -> None:
    path, value = stage_control._read_gap()
    assert path.is_file()
    assert value["whole_suffix_grade_c_authorized"] is False
    assert value["status"] == "blocked"


def test_canonical_json_is_deterministic() -> None:
    left = stage_control._canonical_bytes({"b": 2, "a": 1})
    right = stage_control._canonical_bytes({"a": 1, "b": 2})
    assert left == right
