from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from k2_trace_adapter import (  # noqa: E402
    TraceSchemaError,
    freeze_ordinal_capture_map,
    ordinal_capture_map_tsv,
    parse_tensor_metadata,
    read_and_validate_graph_jsonl,
    read_and_validate_jsonl_metadata,
    validate_ordinal_capture_map,
    validate_tensor_metadata_records,
)


def metadata_record(
    *,
    token_position: int,
    callback_ask_ordinal: int,
    name: str,
    payload_offset: int,
) -> dict[str, object]:
    """Return metadata-only fixture data; it contains no activation values."""

    return {
        "sequence_id": "fixture-sequence",
        "token_position": token_position,
        "callback_ask_ordinal": callback_ask_ordinal,
        "semantic_role": "fixture_metadata_only",
        "name": name,
        "operation": "ADD",
        "dtype": "f32",
        "shape": [4, 1, 1, 1],
        "byte_strides": [4, 16, 16, 16],
        "byte_count": 16,
        "layer": 38,
        "source_tensors": [
            {
                "name": "source",
                "operation": "VIEW",
                "dtype": "f32",
                "shape": [4, 1, 1, 1],
                "byte_strides": [4, 16, 16, 16],
            }
        ],
        "payload_file": "not-created.bin",
        "payload_offset": payload_offset,
        "payload_length": 16,
        "payload_sha256": "0" * 64,
    }


def test_duplicate_names_are_valid_when_ordinals_differ() -> None:
    records = [
        metadata_record(token_position=0, callback_ask_ordinal=10, name="norm-38", payload_offset=0),
        metadata_record(token_position=0, callback_ask_ordinal=11, name="norm-38", payload_offset=16),
    ]
    result = validate_tensor_metadata_records(records, graph_node_count=100)
    assert result.record_count == 2
    assert result.duplicate_names_disambiguated == 1
    assert result.local_graph_ordinals == (10, 11)
    assert result.payload_files_opened == ()


def test_exact_ordinal_qualified_duplicate_is_rejected() -> None:
    record = metadata_record(token_position=0, callback_ask_ordinal=10, name="norm-38", payload_offset=0)
    with pytest.raises(TraceSchemaError, match="duplicate ordinal-qualified"):
        validate_tensor_metadata_records([record, dict(record)], graph_node_count=100)


def test_local_graph_identity_must_repeat_across_tokens() -> None:
    records = [
        metadata_record(token_position=0, callback_ask_ordinal=10, name="a", payload_offset=0),
        metadata_record(token_position=0, callback_ask_ordinal=11, name="b", payload_offset=16),
        metadata_record(token_position=1, callback_ask_ordinal=110, name="a", payload_offset=32),
        metadata_record(token_position=1, callback_ask_ordinal=111, name="b", payload_offset=48),
    ]
    result = validate_tensor_metadata_records(records, graph_node_count=100)
    assert result.stable_graph_signature is True
    assert result.records_per_token == ((0, 2), (1, 2))


def test_changed_graph_identity_fails_closed() -> None:
    records = [
        metadata_record(token_position=0, callback_ask_ordinal=10, name="a", payload_offset=0),
        metadata_record(token_position=1, callback_ask_ordinal=111, name="a", payload_offset=16),
    ]
    with pytest.raises(TraceSchemaError, match="graph signature differs"):
        validate_tensor_metadata_records(records, graph_node_count=100)


def test_schema_does_not_fill_missing_source_arrays() -> None:
    record = metadata_record(token_position=0, callback_ask_ordinal=10, name="a", payload_offset=0)
    del record["source_tensors"]
    with pytest.raises(TraceSchemaError, match="source_tensors"):
        parse_tensor_metadata(record, graph_node_count=100)


def test_metadata_reader_never_requires_or_opens_payload(tmp_path: Path) -> None:
    path = tmp_path / "tensors.jsonl"
    records = [
        metadata_record(token_position=0, callback_ask_ordinal=10, name="a", payload_offset=0),
        metadata_record(token_position=0, callback_ask_ordinal=11, name="b", payload_offset=16),
    ]
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    assert not (tmp_path / "not-created.bin").exists()
    result = read_and_validate_jsonl_metadata(path, graph_node_count=100)
    assert result.record_count == 2
    assert result.payload_files_opened == ()
    assert result.to_dict()["payload_values_read"] == 0


def test_payload_length_mismatch_is_rejected() -> None:
    record = metadata_record(token_position=0, callback_ask_ordinal=10, name="a", payload_offset=0)
    record["payload_length"] = 8
    with pytest.raises(TraceSchemaError, match="differs from byte_count"):
        parse_tensor_metadata(record, graph_node_count=100)


def graph_record(*, ordinal: int, name: str, operation: str = "ADD") -> dict[str, object]:
    record = metadata_record(
        token_position=0,
        callback_ask_ordinal=ordinal,
        name=name,
        payload_offset=ordinal * 16,
    )
    record["operation"] = operation
    for field in (
        "sequence_id",
        "token_position",
        "semantic_role",
        "payload_file",
        "payload_offset",
        "payload_length",
        "payload_sha256",
    ):
        record.pop(field)
    return record


def write_graph(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(record, separators=(",", ":")) + "\n" for record in records),
        encoding="utf-8",
    )


def test_graph_enumeration_preserves_duplicate_names_by_ordinal(tmp_path: Path) -> None:
    graph_path = tmp_path / "graph.jsonl"
    write_graph(
        graph_path,
        [
            graph_record(ordinal=0, name="norm-38"),
            graph_record(ordinal=1, name="norm-38", operation="MUL"),
        ],
    )
    graph = read_and_validate_graph_jsonl(graph_path)
    assert graph.graph_node_count == 2
    assert dict(graph.duplicate_name_multiplicities)["norm-38"] == 2
    assert graph.records[0].graph_identity_sha256 != graph.records[1].graph_identity_sha256
    assert graph.payload_values_read == 0


def test_zero_extent_graph_view_is_inventoried_but_cannot_be_captured(
    tmp_path: Path,
) -> None:
    """Empty KV-cache views are graph facts, not activation payloads."""

    graph_path = tmp_path / "graph.jsonl"
    empty_view = graph_record(ordinal=0, name="cache_r_l0 (reshaped) (view)", operation="VIEW")
    empty_view["shape"] = [0, 1, 1, 1]
    empty_view["byte_strides"] = [4, 0, 0, 0]
    empty_view["byte_count"] = 0
    write_graph(graph_path, [empty_view])

    graph = read_and_validate_graph_jsonl(graph_path)
    assert graph.graph_node_count == 1
    assert graph.records[0].shape == (0, 1, 1, 1)
    assert graph.records[0].byte_count == 0
    selection = {
        "schema": "rankbounds-k2-capture-selection-v1",
        "graph_sha256": graph.graph_sha256,
        "entries": [
            {
                "local_graph_ordinal": 0,
                "graph_identity_sha256": graph.records[0].graph_identity_sha256,
                "semantic_role": "empty_cache_view",
            }
        ],
    }
    with pytest.raises(TraceSchemaError, match="empty tensor payload"):
        freeze_ordinal_capture_map(
            graph,
            selection,
            model_sha256="d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59",
            llama_cpp_commit="0e4a0362239713ea95a6864a17a8de4b0ad90d62",
        )


def test_graph_ordinals_must_be_consecutive(tmp_path: Path) -> None:
    graph_path = tmp_path / "graph.jsonl"
    write_graph(graph_path, [graph_record(ordinal=1, name="a")])
    with pytest.raises(TraceSchemaError, match="consecutive from zero"):
        read_and_validate_graph_jsonl(graph_path)


def test_freeze_map_requires_ordinal_and_full_identity_hash(tmp_path: Path) -> None:
    graph_path = tmp_path / "graph.jsonl"
    write_graph(
        graph_path,
        [
            graph_record(ordinal=0, name="norm-38"),
            graph_record(ordinal=1, name="norm-38", operation="MUL"),
        ],
    )
    graph = read_and_validate_graph_jsonl(graph_path)
    selection = {
        "schema": "rankbounds-k2-capture-selection-v1",
        "graph_sha256": graph.graph_sha256,
        "entries": [
            {
                "local_graph_ordinal": identity.local_graph_ordinal,
                "graph_identity_sha256": identity.graph_identity_sha256,
                "semantic_role": f"fixture_{identity.local_graph_ordinal}",
            }
            for identity in graph.records
        ],
    }
    capture_map = freeze_ordinal_capture_map(
        graph,
        selection,
        model_sha256="d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59",
        llama_cpp_commit="0e4a0362239713ea95a6864a17a8de4b0ad90d62",
    )
    validate_ordinal_capture_map(graph, capture_map)
    assert capture_map["name_only_selection"] is False
    assert [entry["expected_name_multiplicity"] for entry in capture_map["entries"]] == [2, 2]
    tsv = ordinal_capture_map_tsv(capture_map)
    assert "#graph_node_count\t2\n" in tsv
    assert "#replay_input_schema\t" not in tsv
    assert tsv.count("norm-38") == 2
    assert "sources_identity_sha256" in tsv

    missing_replay_specs = dict(capture_map)
    missing_replay_specs["suffix_contract"] = {
        "schema": "rankbounds-k2-complete-suffix-selection-v1"
    }
    with pytest.raises(TraceSchemaError, match="missing callback-invisible"):
        validate_ordinal_capture_map(graph, missing_replay_specs)
    with pytest.raises(TraceSchemaError, match="missing callback-invisible"):
        ordinal_capture_map_tsv(missing_replay_specs)

    name_only_selection = {
        "schema": "rankbounds-k2-capture-selection-v1",
        "graph_sha256": graph.graph_sha256,
        "entries": [
            {"local_graph_ordinal": 0, "semantic_role": "unsafe_name_only"}
        ],
    }
    with pytest.raises(TraceSchemaError, match="identity SHA-256 mismatch"):
        freeze_ordinal_capture_map(
            graph,
            name_only_selection,
            model_sha256="d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59",
            llama_cpp_commit="0e4a0362239713ea95a6864a17a8de4b0ad90d62",
        )


def test_capture_map_identity_tamper_fails_closed(tmp_path: Path) -> None:
    graph_path = tmp_path / "graph.jsonl"
    write_graph(graph_path, [graph_record(ordinal=0, name="a")])
    graph = read_and_validate_graph_jsonl(graph_path)
    selection = {
        "schema": "rankbounds-k2-capture-selection-v1",
        "graph_sha256": graph.graph_sha256,
        "entries": [
            {
                "local_graph_ordinal": 0,
                "graph_identity_sha256": graph.records[0].graph_identity_sha256,
                "semantic_role": "layer_input",
            }
        ],
    }
    capture_map = freeze_ordinal_capture_map(
        graph,
        selection,
        model_sha256="d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59",
        llama_cpp_commit="0e4a0362239713ea95a6864a17a8de4b0ad90d62",
    )
    capture_map["entries"][0]["operation"] = "MUL"
    with pytest.raises(TraceSchemaError, match="field operation"):
        validate_ordinal_capture_map(graph, capture_map)
