from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from storage_study import (
    COMMON_COLUMNS,
    DIRECT_D_K,
    EXPECTED_MODEL_SHA256,
    PRECISION_BITS,
    build_rows,
    build_scenarios,
    run_storage_study,
)


TRACE_SHA = "f" * 64


def _row(rows: list[dict[str, object]], scenario_id: str) -> dict[str, object]:
    return next(row for row in rows if row["scenario_id"] == scenario_id)


def test_scenario_inventory_covers_every_required_geometry() -> None:
    scenarios = build_scenarios()
    assert len(scenarios) == 44
    identifiers = {scenario.scenario_id for scenario in scenarios}
    for bits in PRECISION_BITS:
        assert f"complete_T_{bits}bit" in identifiers
        for k in DIRECT_D_K:
            assert f"complete_direct_D_K{k}_{bits}bit" in identifiers
    assert "complete_T_exact_binary64_endpoints" in identifiers
    for k in DIRECT_D_K:
        assert (
            f"complete_direct_D_K{k}_exact_binary64_endpoints"
            in identifiers
        )
    assert sum(identifier.startswith("scalar_") for identifier in identifiers) == 6
    assert "pilot_atlas_placeholder_64_cells" in identifiers
    assert "full_binary_vocabulary_tree_placeholder" in identifiers


def test_rows_have_exact_geometry_assumptions_and_no_observed_io() -> None:
    rows = build_rows(
        run_id="storage_accounting_test",
        model_sha=EXPECTED_MODEL_SHA256,
        trace_sha=TRACE_SHA,
    )
    assert len(rows) == 44
    assert all(set(COMMON_COLUMNS) <= set(row) for row in rows)
    assert all(row["model_sha"] == EXPECTED_MODEL_SHA256 for row in rows)
    assert all(row["trace_sha"] == TRACE_SHA for row in rows)
    assert all(row["record_alignment_bytes"] == 4_096 for row in rows)
    assert all(row["observed_logical_bytes"] == "" for row in rows)
    assert all(row["observed_physical_bytes"] == "" for row in rows)
    assert all(row["observed_pages"] == "" for row in rows)
    assert all(
        row["observed_io_status"] == "not_measured_projection_only"
        for row in rows
    )
    assert all(
        "not_measurements" in row["sequential_write_rate_status"]
        for row in rows
    )

    complete_t = _row(rows, "complete_T_4bit")
    assert complete_t["record_count"] == 256 * 248_320
    assert complete_t["values_stored"] == 256 * 248_320 * 512
    assert complete_t["bits_per_value"] == 4
    assert complete_t["build_macs"] == 256 * 248_320 * 512 * 2_048
    assert complete_t["total_static_bytes"] > complete_t["raw_bytes"]
    assert complete_t["stored_bytes"] == complete_t["total_static_bytes"]
    assert complete_t["raw_gib_exact"]
    assert complete_t["raw_tib_exact"]
    assert complete_t["stored_gib_exact"] == complete_t["total_gib_exact"]
    assert complete_t["stored_tib_exact"] == complete_t["total_tib_exact"]
    assert complete_t["runtime_records_read_per_token"] == 72

    exact = _row(rows, "complete_T_exact_binary64_endpoints")
    assert exact["bits_per_value"] == 128
    assert exact["representation"] == "binary64_lower_upper_endpoints"
    assert exact["total_static_bytes"] > complete_t["total_static_bytes"]

    direct_k128 = _row(rows, "complete_direct_D_K128_8bit")
    direct_k2 = _row(rows, "complete_direct_D_K2_8bit")
    assert direct_k128["record_count"] == direct_k2["record_count"] * 64
    assert direct_k128["runtime_records_read_per_token"] == 8 * 128
    tree = _row(rows, "full_binary_vocabulary_tree_placeholder")
    assert tree["build_macs"] == ""
    assert tree["build_flops_two_per_mac"] == ""
    assert tree["parameter_status"].startswith("pilot_placeholder")


def test_run_writes_required_layout_hashes_and_is_resume_deterministic(
    tmp_path: Path,
) -> None:
    summary = run_storage_study(
        work_dir=tmp_path,
        run_id="storage_accounting",
        model_sha=EXPECTED_MODEL_SHA256,
        trace_sha=TRACE_SHA,
    )
    repeated = run_storage_study(
        work_dir=tmp_path,
        run_id="storage_accounting",
        model_sha=EXPECTED_MODEL_SHA256,
        trace_sha=TRACE_SHA,
    )
    assert summary == repeated
    run_dir = tmp_path / "runs" / "storage_accounting"
    for directory in ("tables", "plots", "checkpoints", "logs", "failures"):
        assert (run_dir / directory).is_dir()
    required = (
        "resolved_config.json",
        "provenance.json",
        "summary.json",
        "STATUS.md",
        "REPORT.md",
        "tables/storage_accounting.csv",
        "tables/dual_storage_projection.csv",
        "tables/database_build_cost.csv",
        "plots/storage_size_vs_runtime_pages.svg",
    )
    for relative in required:
        assert (run_dir / relative).is_file()
    assert summary["scenario_rows"] == 44
    assert summary["dual_projection_rows"] == 36
    assert summary["placeholder_rows"] == 2
    assert summary["observed_io_status"] == "not_measured_projection_only"

    for relative, expected_hash in summary["outputs"].items():
        actual = hashlib.sha256((run_dir / relative).read_bytes()).hexdigest()
        assert actual == expected_hash
    with (run_dir / "tables" / "storage_accounting.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == 44
    assert all(records[0].get(column) is not None for column in COMMON_COLUMNS)
    assert all(record["observed_logical_bytes"] == "" for record in records)
    storage_header = (
        run_dir / "tables" / "storage_accounting.csv"
    ).read_text(encoding="utf-8").splitlines()[0]
    build_header = (
        run_dir / "tables" / "database_build_cost.csv"
    ).read_text(encoding="utf-8").splitlines()[0]
    assert storage_header != build_header
    assert "raw_gib_exact" in storage_header
    assert "build_macs" in build_header
    assert "observed_pages" not in build_header
    resolved = json.loads((run_dir / "resolved_config.json").read_text())
    assert resolved["new_method_test_opened"] is False
    assert resolved["sequential_write_assumption_status"] == "not_measured"
