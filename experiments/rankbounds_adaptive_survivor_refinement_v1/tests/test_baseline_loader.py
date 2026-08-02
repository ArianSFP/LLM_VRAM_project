from pathlib import Path
import json
import sys

import pytest


WORK = Path(__file__).resolve().parents[1]
REPO = WORK.parents[1]
SRC = WORK / "src"
sys.path.insert(0, str(SRC))

import baseline_loader as b  # noqa: E402


def test_authenticated_source_facts_reproduce() -> None:
    source = REPO / b.SOURCE_RELATIVE
    values, provenance = b.load_inputs(source)
    facts = b.reproduce(values)
    assert len(facts) == 14
    assert all(row["status"] == "pass" for row in facts)
    assert len(provenance) == 5
    assert all(not row["test_payload"] for row in provenance)


def test_end_to_end_baseline_writes_only_destination(tmp_path: Path) -> None:
    destination = tmp_path / "baseline_work"
    destination.mkdir()
    result = b.run(REPO, destination)
    assert result["status"] == "pass"
    assert result["facts_passed"] == 14
    assert result["test"] == {
        "sequences": 4,
        "positions": 32,
        "opened": False,
        "payload_reads": 0,
    }
    artifact = json.loads((destination / "artifacts" / "baseline_reproduction.json").read_text())
    assert artifact["source_commit"] == b.SOURCE_COMMIT
    assert artifact["test"]["payload_reads"] == 0


def test_hash_mismatch_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    source = REPO / b.SOURCE_RELATIVE
    original = b.INPUTS["split"]
    monkeypatch.setitem(b.INPUTS, "split", (original[0], "0" * 64))
    with pytest.raises(b.BaselineAuthenticationError, match="source hash differs"):
        b.load_inputs(source)


def test_target_or_trace_payload_is_not_in_allowlist() -> None:
    relatives = {relative for relative, _ in b.INPUTS.values()}
    forbidden_fragments = {"target", "logit", "full_hidden", "correction_hidden", "traces/"}
    assert not any(fragment in relative.lower() for relative in relatives for fragment in forbidden_fragments)

