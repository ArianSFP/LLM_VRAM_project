from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest


WORK = Path(__file__).resolve().parents[1]


def load(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, WORK / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_baseline_artifact_is_authenticated_without_trace_payload() -> None:
    payload = json.loads((WORK / "artifacts" / "baseline_reproduction.json").read_text(encoding="utf-8"))
    assert payload["status"] == "pass"
    assert payload["facts_failed"] == 0
    assert payload["trace_payloads_deserialised"] == 0
    assert payload["test_payloads_deserialised"] == 0
    facts = {row["metric"]: row for row in payload["facts"]}
    assert facts["validation_candidate_agreement"]["observed"]["correct"] == 31
    assert facts["float32_width512_complete_cascade"]["observed"]["first_D4"] == 27
    assert facts["float16_upward_one_token_pilot"]["observed"]["decoded_underestimates"] == 0
    assert facts["source_frozen_heldout_attempt"]["observed"]["test_positions_evaluated"] == 0


def test_baseline_fact_fails_closed() -> None:
    module = load("rb_multilayer_baseline_test", "src/baseline_loader.py")
    with pytest.raises(module.BaselineAuthenticationError):
        module._fact("adversarial_mismatch", 1, 0, "synthetic")


def test_trace_metadata_reader_rejects_test_directory(tmp_path: Path) -> None:
    module = load("rb_multilayer_trace_guard_test", "src/trace_capability.py")
    trace = tmp_path / "trace"
    directory = trace / "prose_test_01__offset_000"
    directory.mkdir(parents=True)
    (directory / "manifest.json").write_text("{}", encoding="utf-8")
    reader = module.MetadataReader(trace)
    with pytest.raises(module.TraceCapabilityError):
        reader.json(directory / "manifest.json")
    assert reader.opened == []


def test_trace_capability_is_final_layer_only_and_test_closed() -> None:
    summary = json.loads(
        (WORK / "runs" / "trace_capability_audit" / "summary.json").read_text(encoding="utf-8")
    )
    assert summary["train"] == {"sequences": 8, "positions": 64}
    assert summary["validation"] == {"sequences": 4, "positions": 32}
    assert summary["captured_operator_layers"] == [39]
    assert summary["all_model_layers_covered"] is False
    assert summary["test_metadata_files_opened"] == 0
    assert summary["test_payload_files_opened"] == 0
    assert summary["trace_payloads_deserialised"] == 0

    matrix = WORK / "runs" / "trace_capability_audit" / "tables" / "trace_capability_matrix.csv"
    with matrix.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 * 18
    assert all(row["all_40_layers_covered"] == "False" for row in rows)
    attention = [row for row in rows if row["capability"] == "attention_or_gdn_input"]
    assert len(attention) == 2
    assert all(row["capability_status"] == "partial_final_scope" for row in attention)

