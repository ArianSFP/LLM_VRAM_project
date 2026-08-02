from __future__ import annotations

import csv
import json
from pathlib import Path


WORK = Path(__file__).resolve().parents[1]


def rows(relative: str) -> list[dict[str, str]]:
    with (WORK / relative).open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_authenticated_storage_capacity_outputs() -> None:
    summary = json.loads(
        (WORK / "runs/storage_budget_sweep/summary.json").read_text(encoding="utf-8")
    )
    assert summary["rank256_fits_one_model_extra_budget"] is True
    assert summary["rank_storage_bytes"]["256"] == 24_225_559_680
    assert summary["runtime_pareto_available"] is False
    inventory = rows("runs/storage_budget_sweep/tables/expert_projection_storage.csv")
    rank256 = [row for row in inventory if row["rank"] == "256"]
    assert {row["projection"] for row in rank256} == {"gate", "up", "down"}
    assert sum(int(row["rtb_coefficients"]) for row in rank256) == 40 * 256 * 4608 * 256
    budgets = rows("runs/storage_budget_sweep/tables/storage_budget_pareto.csv")
    assert [int(row["budget_multiple"]) for row in budgets] == [1, 3, 10, 30, 100]
    assert all(row["status"] == "capacity_only_not_pareto_evidence" for row in budgets)
    assert all(row["validation_proof_bytes"].startswith("unavailable") for row in budgets)


def test_suffix_blockers_are_explicit_and_not_numeric_zero() -> None:
    oracle = rows("runs/exact_activation_oracle/tables/exact_activation_oracle_by_depth.csv")
    assert len(oracle) == 12
    assert all(row["status"].startswith("blocked") for row in oracle if int(row["suffix_depth"]) >= 2)
    assert all(
        row["proof_bytes"].startswith("unavailable")
        for row in oracle
        if int(row["suffix_depth"]) >= 2
    )
    for run_id, table_name in (
        ("down_only_suffix", "down_suffix_certification.csv"),
        ("complete_moe_suffix", "full_moe_suffix_certification.csv"),
    ):
        suffix = rows(f"runs/{run_id}/tables/{table_name}")
        summary = json.loads(
            (WORK / f"runs/{run_id}/summary.json").read_text(encoding="utf-8")
        )
        assert suffix[0]["capability_available"] == "True"
        assert all(row["capability_available"] == "False" for row in suffix[1:])
        assert all(
            row["conditional_certification"].startswith("unavailable")
            for row in suffix[1:]
        )
        if summary.get("numeric_results") is True:
            assert not suffix[0]["conditional_certification"].startswith("unavailable")
            assert suffix[0]["evidence_grade"] == (
                "GRADE_B2_deployable_continuous_suffix_certificate"
            )
        else:
            assert suffix[0]["conditional_certification"].startswith("unavailable")


def test_state_and_router_results_remain_deferred() -> None:
    state = rows("runs/state_continuity/tables/state_continuity.csv")
    assert [int(row["chain_depth"]) for row in state] == [1, 2, 4, 8, 16]
    assert all(row["hidden_state_radius"].startswith("unavailable") for row in state)
    router = rows("runs/router_stability/tables/router_stability.csv")
    assert router[0]["status"] == "deferred_until_fixed_route_suffix_passes"
    assert all(row["router_certificate_rate"].startswith("unavailable") for row in router)


def test_adjoint_outputs_do_not_claim_training() -> None:
    bases = json.loads((WORK / "runs/adjoint_bases/summary.json").read_text(encoding="utf-8"))
    landmarks = json.loads(
        (WORK / "runs/adjoint_landmarks/summary.json").read_text(encoding="utf-8")
    )
    assert bases["status"] == "blocked_missing_genuine_adjoint_samples"
    assert landmarks["status"] == "blocked_missing_genuine_adjoint_samples"
    assert bases["numeric_validation_results"] is False
    assert landmarks["numeric_validation_results"] is False
