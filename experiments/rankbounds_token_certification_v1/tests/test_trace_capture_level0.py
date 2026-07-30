from __future__ import annotations

import array
import copy
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
EXPECTED_MODEL_SHA256 = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_validation_module():
    path = WORK_DIR / "scripts" / "trace_capture_validation.py"
    spec = importlib.util.spec_from_file_location("trace_capture_validation", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_corpus_is_16_whole_sequences_with_frozen_8_4_4_split() -> None:
    corpus_path = WORK_DIR / "corpus" / "teacher_forced_sequences.jsonl"
    records = [
        json.loads(line)
        for line in corpus_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 16
    sequence_ids = [record["sequence_id"] for record in records]
    assert len(set(sequence_ids)) == 16
    assert Counter(record["split"] for record in records) == {
        "train": 8,
        "validation": 4,
        "test": 4,
    }
    assert set(Counter(record["prompt_domain"] for record in records).values()) == {2}
    assert all(record["requested_committed_positions"] >= 8 for record in records)

    manifest = json.loads(
        (WORK_DIR / "corpus" / "split_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["corpus_sha256"] == _sha256(corpus_path)
    split_sets = []
    for split, expected_count in (("train", 8), ("validation", 4), ("test", 4)):
        entry = manifest["splits"][split]
        list_path = WORK_DIR / "corpus" / entry["file"]
        ids = list_path.read_text(encoding="utf-8").splitlines()
        assert len(ids) == expected_count
        assert len(set(ids)) == expected_count
        assert entry["sha256"] == _sha256(list_path)
        split_sets.append(set(ids))
    assert not (split_sets[0] & split_sets[1])
    assert not (split_sets[0] & split_sets[2])
    assert not (split_sets[1] & split_sets[2])


def test_capture_map_names_are_unique_and_match_authenticated_graph_exactly() -> None:
    capture_map = json.loads(
        (
            WORK_DIR
            / "config"
            / "token_certificate_final_block_capture_map.json"
        ).read_text(encoding="utf-8")
    )
    graph_path = (
        WORK_DIR / "provenance" / "authenticated_graph" / "graph.jsonl"
    )
    graph_records = [
        json.loads(line)
        for line in graph_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_name: dict[str, list[dict]] = {}
    for record in graph_records:
        by_name.setdefault(record["name"], []).append(record)

    assert capture_map["model_sha256"] == EXPECTED_MODEL_SHA256
    assert capture_map["graph_sha256"] == _sha256(graph_path)
    assert len(capture_map["captures"]) == 28
    assert len({entry["name"] for entry in capture_map["captures"]}) == 28
    assert len({entry["ordinal"] for entry in capture_map["captures"]}) == 28
    for entry in capture_map["captures"]:
        matches = by_name[entry["name"]]
        assert len(matches) == 1
        record = matches[0]
        assert record["operation"] == entry["operation"]
        assert record["dtype"] == entry["dtype"]
        assert record["shape"] == entry["shape"]


def test_copied_backend_and_enumeration_are_byte_authenticated() -> None:
    reuse = json.loads(
        (WORK_DIR / "provenance" / "trace_backend_reuse.json").read_text(
            encoding="utf-8"
        )
    )
    repository_root = WORK_DIR.parents[1]
    for entry in reuse["files"]:
        destination = repository_root / entry["destination"]
        assert destination.is_file()
        assert not destination.is_symlink()
        assert destination.stat().st_size == entry["bytes"]
        assert _sha256(destination) == entry["sha256"]
    assert reuse["destination_hashes_match"] is True
    assert reuse["backend_self_test"]["result"] == "PASS"


def test_greedy_tie_uses_lowest_token_id_and_strict_margin_contract() -> None:
    validation = _load_validation_module()
    values = array.array("f", [0.0]) * validation.VOCABULARY_SIZE
    values[5] = 3.0
    values[7] = 3.0
    values[11] = 2.5
    summary = validation.greedy_summary(values.tobytes())
    assert summary["exact_target_token_id"] == 5
    assert summary["exact_runner_up_token_id"] == 7
    assert summary["exact_top1_top2_margin_f64"] == 0.0
    assert summary["exact_top_logit_tie_count"] == 2
    assert summary["exact_top_logit_tied_token_ids"] == [5, 7]


def test_completed_legacy_smoke_has_full_level0_payload_coverage() -> None:
    validation = _load_validation_module()
    trace_dir = WORK_DIR / "traces" / "smoke_level0_prose_train_01_20260730"
    if not trace_dir.exists():
        return
    result = validation.validate_capture(
        trace_dir,
        WORK_DIR / "config" / "token_certificate_final_block_capture_map.json",
        write_outputs=False,
    )
    assert result["status"] == "pass"
    assert result["soundness_failures"] == 0
    assert result["capture_names"] == 28
    assert result["payload_checksums_verified"] == 29
    assert result["callback_result_output_matches_exported_logits"] is True


def test_q8_contract_map_and_executable_are_separately_authenticated() -> None:
    capture_map_path = (
        WORK_DIR
        / "config"
        / "token_certificate_final_block_capture_map_q8_contract_v1.json"
    )
    capture_map = json.loads(capture_map_path.read_text(encoding="utf-8"))
    executable = (
        WORK_DIR
        / "build"
        / "llama-ranktrace-q8-contract"
        / "bin"
        / "llama-ranktrace.exe"
    )
    assert capture_map["schema"].endswith("q8-contract-v1")
    assert capture_map["backend_variant"] == "q8_avx2_rne_single_thread_v1"
    assert capture_map["required_cli_arguments"] == [
        "--threads",
        "1",
        "--enforce-q8-avx2-contract",
    ]
    contract = capture_map["required_arithmetic_contract"]
    assert (
        contract["contract_id"]
        == "llama.cpp-0e4a036-q8_0xq8_0-avx2-fma-rne-single-thread-v1"
    )
    assert contract["single_thread_execution"] is True
    assert contract["cpu_repack_disabled_at_build"] is True
    assert executable.is_file() and not executable.is_symlink()
    assert _sha256(executable) == capture_map["backend_executable_sha256"]


def test_completed_q8_callback_and_legacy_target_are_byte_equivalent() -> None:
    validation = _load_validation_module()
    callback_root = (
        WORK_DIR
        / "traces"
        / "callback_equivalence_q8_contract_prose_train_01_20260730"
    )
    legacy = WORK_DIR / "traces" / "smoke_level0_prose_train_01_20260730"
    if not callback_root.exists() or not legacy.exists():
        return
    enabled = callback_root / "callback_enabled"
    q8_result = validation.validate_capture(
        enabled,
        WORK_DIR
        / "config"
        / "token_certificate_final_block_capture_map_q8_contract_v1.json",
        write_outputs=False,
    )
    assert q8_result["status"] == "pass"
    assert q8_result["backend_arithmetic_contract"]["single_thread_execution"]
    callback = validation.compare_logits(
        callback_root / "callback_disabled",
        enabled,
    )
    assert callback["status"] == "pass"
    assert callback["exact_byte_match"] is True
    pair = validation.compare_logit_pair(
        legacy,
        enabled,
        left_label="legacy",
        right_label="q8_contract",
    )
    assert pair["status"] == "pass"
    assert pair["values_compared"] == validation.VOCABULARY_SIZE
    assert pair["maximum_ulp"] == 0


def test_q8_contract_rejects_mxcsr_ftz_or_daz_bits() -> None:
    validation = _load_validation_module()
    enabled_manifest = (
        WORK_DIR
        / "traces"
        / "callback_equivalence_q8_contract_prose_train_01_20260730"
        / "callback_enabled"
        / "manifest.json"
    )
    if not enabled_manifest.exists():
        return
    manifest = json.loads(enabled_manifest.read_text(encoding="utf-8"))
    bad = copy.deepcopy(manifest)
    bad["q8_avx2_arithmetic_contract"]["floating_point_environment"][
        "mxcsr_final"
    ] = "0x00009fbb"
    with pytest.raises(ValueError, match="FTZ=0/DAZ=0"):
        validation.validate_q8_avx2_arithmetic_contract(bad)


def test_completed_pilot_has_128_authenticated_whole_sequence_positions() -> None:
    root = WORK_DIR / "traces" / "pilot_128_q8_contract_20260730"
    capture_set_path = root / "capture_set.json"
    if not capture_set_path.exists():
        return
    capture_set = json.loads(capture_set_path.read_text(encoding="utf-8"))
    assert capture_set["run_status"] == "complete"
    assert capture_set["committed_positions_observed"] == 128
    parts = capture_set["immutable_parts"]
    assert len(parts) == 16
    assert Counter(part["split"] for part in parts) == {
        "train": 8,
        "validation": 4,
        "test": 4,
    }
    for part in parts:
        assert part["committed_token_count"] == 8
        part_dir = Path(part["part_directory"])
        manifest = part_dir / "manifest.json"
        level0 = part_dir / "level0_validation.json"
        assert _sha256(manifest) == part["manifest_sha256"]
        assert _sha256(level0) == part["level0_validation_sha256"]
