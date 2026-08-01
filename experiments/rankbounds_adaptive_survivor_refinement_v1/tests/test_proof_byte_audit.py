from pathlib import Path
import csv
import json
import sys


WORK = Path(__file__).resolve().parents[1]
REPO = WORK.parents[1]
SRC = WORK / "src"
sys.path.insert(0, str(SRC))

import baseline_loader  # noqa: E402
import proof_byte_audit as p  # noqa: E402


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_source_byte_rows_reproduce_all_positions() -> None:
    path = (
        REPO
        / "experiments"
        / "rankbounds_candidate_major_direct_pair_v1"
        / "runs"
        / "validation"
        / "tables"
        / "runtime_traffic.csv"
    )
    rows = p.read_csv_authenticated(path, p.RUNTIME_TRAFFIC_SHA256)
    audit = p.build_accounting_rows(rows)
    totals = {int(row["starting_width"]): row for row in audit if row["component"] == "TOTAL_SOURCE_ACCOUNTING"}
    assert totals[512]["source_charged_bytes"] == 11_919_328
    assert totals[512]["corrected_proof_database_bytes"] == 7_946_208
    assert totals[32]["source_charged_bytes"] == 131_112_448
    assert totals[32]["corrected_proof_database_bytes"] == 127_139_328


def test_exact_baselines_bind_gguf_inventory() -> None:
    path = (
        REPO
        / "experiments"
        / "rankbounds_candidate_major_direct_pair_v1"
        / "artifacts"
        / "gguf_tensor_inventory.csv"
    )
    rows = p.read_csv_authenticated(path, p.GGUF_INVENTORY_SHA256)
    baselines = {row["economic_baseline"]: row for row in p.exact_baselines(rows)}
    assert baselines["complete_q8_0_final_down"]["logical_bytes"] == 8_912_896
    assert baselines["complete_q8_0_final_down"]["coefficient_payload_bytes"] == 8_388_608
    assert baselines["complete_q8_0_final_down"]["scale_bytes"] == 524_288
    assert baselines["complete_six_bit_final_down_residual"]["logical_bytes"] == 6_291_520
    assert baselines["complete_six_bit_final_down_residual"]["expert_major_page_bytes"] == 6_324_224
    assert baselines["D4_all_survivors_per_survivor"]["produces_state_repair"] is False
    assert baselines["D4_all_survivors_per_survivor"]["coefficient_payload_bytes"] == 2_048
    assert baselines["D4_all_survivors_per_survivor"]["scale_bytes"] == 64


def test_end_to_end_audit(tmp_path: Path) -> None:
    destination = tmp_path / "audit_work"
    destination.mkdir()
    baseline_loader.run(REPO, destination)
    result = p.run(REPO, destination)
    assert result["status"] == "complete"
    assert result["corrected_width_512_proof_bytes"] == 7_946_208
    assert result["complete_q8_0_final_down_logical_bytes"] == 8_912_896
    assert result["test_opened"] is False
    summary = json.loads((destination / "runs" / "proof_byte_audit" / "summary.json").read_text())
    assert summary["accounting_identity_failures"] == 0
    tables = destination / "runs" / "proof_byte_audit" / "tables"
    assert _csv(tables / "proof_byte_accounting.csv")
    assert _csv(tables / "exact_repair_baselines.csv")
