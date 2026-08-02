from __future__ import annotations

import csv
from pathlib import Path

from scripts.normalize_run_layout import (
    REQUIRED_DIRECTORIES,
    REQUIRED_FILES,
    normalize_run,
)


def test_normalizer_creates_missing_layout_without_overwrite(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    native = run / "candidate_agreement.csv"
    native.write_text("rank,value\n0,1\n", encoding="utf-8")
    summary = run / "summary.json"
    summary.write_text('{"status":"native"}\n', encoding="utf-8")

    result = normalize_run(run)
    assert result["actions"]
    assert summary.read_text(encoding="utf-8") == '{"status":"native"}\n'
    assert (run / "tables" / native.name).read_bytes() == native.read_bytes()
    for name in REQUIRED_DIRECTORIES:
        assert (run / name).is_dir()
    for name in REQUIRED_FILES:
        assert (run / name).is_file()

    second = normalize_run(run)
    assert second["actions"] == []
