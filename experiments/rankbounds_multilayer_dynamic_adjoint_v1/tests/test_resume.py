from __future__ import annotations

import json
from pathlib import Path

from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.resume import inspect


def test_resume_inspection_is_deterministic_and_does_not_execute(tmp_path: Path) -> None:
    run = tmp_path / "runs" / "baseline_reproduction"
    run.mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps({"status": "pass"}), encoding="utf-8")
    first = inspect(tmp_path)
    second = inspect(tmp_path)
    assert first == second
    assert first["automatic_heavy_execution"] is False
    assert first["next_unstarted_run"] == "trace_capability_audit"
