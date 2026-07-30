from __future__ import annotations

import csv
from pathlib import Path

import pytest

from accounting import account_exact_repairs, account_shared_affine_core
from final_statistics import (
    BOOTSTRAP_REPLICATES,
    clustered_bootstrap_interval,
    generate_final_analysis,
    read_existing_table,
)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        fields.extend(field for field in row if field not in fields)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _common(sequence: str) -> dict[str, object]:
    return {
        "run_id": "source_run",
        "source_commit": "a" * 40,
        "model_sha": "b" * 64,
        "trace_sha": "c" * 64,
        "split": "validation",
        "sequence": sequence,
        "sequence_id": sequence,
        "token_position": 0,
        "evidence_grade": "nominal_affine_geometry",
        "basis_method": "activation_pca",
        "right_rank": 4,
        "output_rank": 4,
        "block_size": 512,
        "generator_count": 16,
        "coefficient_precision": "exact_float64",
        "method": "source_method",
        "oracle_deployable_status": "offline_geometry_oracle",
    }


def _make_input_tables(root: Path) -> None:
    gap_rows = []
    basis_pair_rows = []
    block_pair_rows = []
    affine_pair_rows = []
    for sequence, offset in (("seq_a", 0.0), ("seq_b", 1.0)):
        for pair in range(2):
            common = _common(sequence)
            gap_rows.append(
                {
                    **common,
                    "B_cs": 2.0 + offset + pair,
                    "A_expert": 1.0 + offset,
                    "G_cs": 2.0,
                    "G_cancel": 3.0,
                    "G_total": 6.0,
                    "abs_backend_residual": 0.1,
                }
            )
            basis_pair_rows.append(
                {
                    **common,
                    "nominal_pair_clear": pair == 0,
                    "nominal_slack": offset - pair,
                    "nominal_bound": 4.0,
                    "bound_over_actual_linear_error": 8.0,
                }
            )
            block_pair_rows.append(
                {
                    **common,
                    "nominal_pair_clear": pair == 0,
                    "nominal_slack": offset - pair,
                    "bound": 3.0,
                    "bound_reduction_factor": 2.0,
                }
            )
            affine_pair_rows.append(
                {
                    **common,
                    "nominal_pair_clear": False,
                    "nominal_slack": -10.0,
                    "total_cross_radius": 15.0,
                    "cross_input_radius": 1.0,
                    "cross_output_radius": 2.0,
                    "cross_bilinear_radius": 12.0,
                }
            )
    _write_csv(
        root
        / "runs/gap_decomposition/tables/token_gap_decomposition.csv",
        gap_rows,
    )
    _write_csv(
        root / "runs/basis_screen/tables/basis_pair_results.csv",
        basis_pair_rows,
    )
    _write_csv(
        root / "runs/blockwise_screen/tables/blockwise_pair_results.csv",
        block_pair_rows,
    )
    _write_csv(
        root
        / "runs/affine_core_screen/tables/shared_affine_core_pair_results.csv",
        affine_pair_rows,
    )
    _write_csv(
        root / "runs/basis_screen/tables/basis_comparison.csv",
        [
            {
                **_common(""),
                "right_rank": 4,
                "output_rank": 0,
            }
        ],
    )
    _write_csv(
        root
        / "runs/affine_core_screen/tables/affine_generator_results.csv",
        [{**_common(""), "right_rank": 4, "output_rank": 4}],
    )


def test_cluster_bootstrap_equal_weights_sequences_not_nested_pairs() -> None:
    observations = [("many_pairs", 0.0)] * 100 + [("one_pair", 1.0)]
    first = clustered_bootstrap_interval(observations, seed=17)
    second = clustered_bootstrap_interval(observations, seed=17)
    assert first == second
    assert first.estimate == 0.5
    assert first.sequence_count == 2
    assert first.nested_observation_count == 101
    assert first.replicates == 2_000
    assert (first.lower, first.upper) == (0.0, 1.0)


def test_table_reader_rejects_trace_paths(tmp_path: Path) -> None:
    trace_table = tmp_path / "traces" / "tables" / "forbidden.csv"
    _write_csv(trace_table, [{"sequence": "x", "value": 1}])
    with pytest.raises(ValueError, match="trace paths are forbidden"):
        read_existing_table(trace_table)


def test_missing_sequence_fails_closed(tmp_path: Path) -> None:
    _make_input_tables(tmp_path)
    path = (
        tmp_path
        / "runs/gap_decomposition/tables/token_gap_decomposition.csv"
    )
    rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
    rows[0]["sequence"] = ""
    rows[0]["sequence_id"] = ""
    _write_csv(path, rows)
    with pytest.raises(ValueError, match="without a sequence ID"):
        generate_final_analysis(tmp_path)


def test_clustered_bootstrap_median_resamples_whole_sequences() -> None:
    observations = [
        ("a", 1.0),
        ("a", 2.0),
        ("b", 100.0),
        ("b", 200.0),
    ]
    first = clustered_bootstrap_interval(
        observations, statistic="median", seed=7, replicates=200
    )
    second = clustered_bootstrap_interval(
        observations, statistic="median", seed=7, replicates=200
    )
    assert first == second
    assert first.estimate == 51.0
    assert first.sequence_count == 2
    assert first.nested_observation_count == 4


def test_generator_writes_required_tables_with_honest_states(
    tmp_path: Path,
) -> None:
    _make_input_tables(tmp_path)
    counts = generate_final_analysis(tmp_path)
    required = {
        "confidence_intervals.csv",
        "storage_accounting.csv",
        "token_cost.csv",
        "memory_footprint.csv",
        "resource_usage.csv",
        "nvme_io.csv",
        "exact_scalar_baseline.csv",
        "exact_projection_baseline.csv",
    }
    assert set(counts) == required
    table_dir = tmp_path / "runs/final_analysis/tables"
    assert all((table_dir / filename).is_file() for filename in required)

    confidence = list(
        csv.DictReader(
            (table_dir / "confidence_intervals.csv").open(
                encoding="utf-8", newline=""
            )
        )
    )
    assert confidence
    assert {row["bootstrap_replicates"] for row in confidence} == {
        str(BOOTSTRAP_REPLICATES)
    }
    assert {row["cluster_unit"] for row in confidence} == {
        "whole_sequence"
    }
    assert {row["sequence_count"] for row in confidence} == {"2"}

    storage = list(
        csv.DictReader(
            (table_dir / "storage_accounting.csv").open(
                encoding="utf-8", newline=""
            )
        )
    )
    expected = account_shared_affine_core(
        right_rank=4,
        output_rank=4,
        residency_scenario="all_expert_data_resident",
    )
    resident = next(
        row
        for row in storage
        if row["representation"] == "shared_affine_core"
        and row["residency_scenario"] == "all_expert_data_resident"
    )
    assert int(resident["modeled_static_storage_bytes"]) == (
        expected.static_bytes_per_layer
    )
    assert resident["measured_elapsed_seconds"] == ""
    assert resident["measured_physical_nvme_bytes"] == ""

    exact = account_exact_repairs()
    scalar = list(
        csv.DictReader(
            (table_dir / "exact_scalar_baseline.csv").open(
                encoding="utf-8", newline=""
            )
        )
    )
    q8 = next(
        row
        for row in scalar
        if row["repair_encoding"] == "authoritative_q8_projection"
    )
    assert int(q8["logical_bytes"]) == exact.q8_bytes_per_token
    assert q8["physical_nvme_bytes"] == ""
    assert q8["cpu_seconds"] == ""
    assert q8["physical_nvme_state"] == "unavailable_not_measured"
