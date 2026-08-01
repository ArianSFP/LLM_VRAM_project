from __future__ import annotations

import csv
import json
from pathlib import Path


WORK = Path(__file__).resolve().parents[1]


def rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def test_all_five_genuine_fixed_widths_completed_soundly() -> None:
    summary = json.loads((WORK / "runs" / "fixed_widths" / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "complete"
    assert summary["test_opened"] is False
    assert summary["containment_failures"] == 0
    assert summary["false_certificates"] == 0
    by_width = {int(item["starting_width"]): item for item in summary["width_summaries"]}
    assert set(by_width) == {512, 256, 128, 64, 32}
    assert all(item["conditional_final_rate"] == 1.0 for item in by_width.values())
    assert all(item["unresolved_correct_candidates"] == 0 for item in by_width.values())
    assert by_width[512]["first_certified_D4"] == 27
    assert by_width[512]["first_certified_D6"] == 2


def test_survivor_reconstruction_covered_every_validation_token_and_width() -> None:
    data = rows(WORK / "runs" / "fixed_widths" / "tables" / "fixed_width_survivors.csv")
    assert len(data) == 32 * 10
    assert {int(row["starting_width"]) for row in data} == {512, 256, 128, 64, 32, 16, 8, 4, 2, 1}
    assert all(row["complete_vocabulary_status"] == "complete_0_through_248319_exactly_once" for row in data)
    width32 = [row for row in data if int(row["starting_width"]) == 32]
    assert all(row["source_width32_survivor_ids_matched"] == "True" for row in width32)


def test_deployment_path_did_not_receive_hidden_correction_or_target() -> None:
    data = rows(WORK / "runs" / "fixed_widths" / "tables" / "deployment_input_audit.csv")
    assert data
    for row in data:
        assert row["route_centres_read_by_deployment"] == "False"
        assert row["route_errors_read_by_deployment"] == "False"
        assert row["full_hidden_read"] == "False"
        assert row["correction_hidden_read"] == "False"
        assert row["target_or_target_logits_read"] == "False"


def test_selected_combined_cascade_passed_research_gate_but_test_stayed_closed() -> None:
    summary = json.loads((WORK / "runs" / "combined_cascade" / "summary.json").read_text(encoding="utf-8"))
    assert summary["research_gate_passed"] is True
    assert summary["test_opened"] is False
    assert summary["conditional_certification"] == 1.0
    assert summary["unconditional_certification"] == 31 / 32
    assert summary["containment_failures"] == 0
    assert summary["false_certificates"] == 0

