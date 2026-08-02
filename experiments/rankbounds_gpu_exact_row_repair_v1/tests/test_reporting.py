from __future__ import annotations

import csv
import json

from src.reporting import (
    COMMON_COLUMNS,
    TABLE_EXTRA_COLUMNS,
    generate_system_accounting_artifacts,
    scaffold_required_tables,
)


def test_every_required_table_gets_honest_unavailable_row(tmp_path) -> None:
    written = scaffold_required_tables(tmp_path)
    assert len(written) == len(TABLE_EXTRA_COLUMNS) == 38
    for path in written:
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 1
        row = rows[0]
        assert set(COMMON_COLUMNS).issubset(row)
        assert row["status"] == "UNAVAILABLE_NOT_RUN"
        assert row["unavailable_reason"] == "stage_not_executed"
        assert row["heldout_opened"] == "false"
        for key, value in row.items():
            if key not in COMMON_COLUMNS:
                assert value == ""


def test_generator_writes_only_contract_and_geometry_claims(tmp_path) -> None:
    summary = generate_system_accounting_artifacts(tmp_path)
    assert summary["scientific_result_claimed"] is False
    assert summary["gpu_proof_of_concept_executed"] is False
    assert summary["gpu_execution_contract_valid"] is True
    saved = json.loads((tmp_path / "artifacts" / "systems_accounting_summary.json").read_text(encoding="utf-8"))
    assert saved == summary
    baseline = json.loads((tmp_path / "artifacts" / "traffic_baselines.json").read_text(encoding="utf-8"))
    assert baseline["per_layer"]["complete_six_bit_residual_per_layer_bytes"] == 6_291_520
