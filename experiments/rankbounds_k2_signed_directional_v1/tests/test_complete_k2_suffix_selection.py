from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from graph_enumeration import (  # noqa: E402
    CALLBACK_INVISIBLE_REPLAY_INPUT_ROLES,
    EQUIVALENCE_ROLES,
    EnumerationError,
    freeze_complete_k2_suffix,
    main,
)
from k2_trace_adapter import (  # noqa: E402
    TraceSchemaError,
    ordinal_capture_map_tsv,
    read_and_validate_graph_jsonl,
    validate_ordinal_capture_map,
)


def _layout(shape: tuple[int, int, int, int]) -> tuple[list[int], int]:
    if 0 in shape:
        return [4, 0, 0, 0], 0
    strides = [4]
    for dimension in shape[:3]:
        strides.append(strides[-1] * dimension)
    return strides, strides[-1] * shape[3]


def _source(
    name: str,
    *,
    operation: str = "VIEW",
    shape: tuple[int, int, int, int] = (1, 1, 1, 1),
) -> dict[str, object]:
    strides, _ = _layout(shape)
    return {
        "name": name,
        "operation": operation,
        "dtype": "f32",
        "shape": list(shape),
        "byte_strides": strides,
    }


def _fixture_graph(*, include_empty_history: bool = True) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []

    def add(
        name: str,
        operation: str,
        *,
        shape: tuple[int, int, int, int] = (2048, 1, 1, 1),
        sources: tuple[str, ...] = (),
        source_records: tuple[dict[str, object], ...] | None = None,
        layer: int | None = None,
        byte_count: int | None = None,
    ) -> None:
        strides, inferred_bytes = _layout(shape)
        records.append(
            {
                "callback_ask_ordinal": len(records),
                "name": name,
                "operation": operation,
                "dtype": "f32",
                "shape": list(shape),
                "byte_strides": strides,
                "byte_count": inferred_bytes if byte_count is None else byte_count,
                "layer": layer,
                "source_tensors": (
                    list(source_records)
                    if source_records is not None
                    else [_source(source) for source in sources]
                ),
            }
        )

    hidden = (2048, 1, 1, 1)
    add("prefix", "VIEW", shape=(1, 1, 1, 1), sources=("leaf",))
    add("l_out-37", "ADD", shape=hidden, sources=("ffn_out-37", "attn_residual-37"), layer=37)
    add("norm-38", "RMS_NORM", shape=hidden, sources=("l_out-37",), layer=38)

    if include_empty_history:
        for family, width in (("cache_r_l38", 24576), ("cache_s_l38", 524288)):
            add(
                f"{family} (reshaped) (view)",
                "VIEW",
                shape=(0, 1, 1, 1),
                sources=(f"{family} (reshaped)",),
            )
            add(
                f"{family} (reshaped) (view) (view)",
                "SCALE",
                shape=(0, 1, 1, 1),
                sources=(f"{family} (reshaped) (view)",),
            )
            gather_name = f"node_empty_{family}"
            add(
                gather_name,
                "GET_ROWS",
                shape=(width, 0, 1, 1),
                sources=(f"{family} (reshaped)", "(view)"),
            )
            add(
                f"{family} (view)",
                "VIEW",
                shape=(width, 0, 1, 1),
                sources=(family,),
            )
            add(
                f"{family} (view) (copy of )",
                "CPY",
                shape=(width, 0, 1, 1),
                sources=(gather_name, f"{family} (view)"),
            )

    add(
        "state_predelta-38",
        "RESHAPE",
        shape=(128, 128, 32, 1),
        sources=("state-gather-38",),
        layer=38,
    )
    add(
        "node_gdn_38",
        "GATED_DELTA_NET",
        shape=(4096, 129, 1, 1),
        sources=(
            "q_conv_predelta-38",
            "k_conv_predelta-38",
            "v_conv_predelta-38",
            "gate-38 (reshaped)",
            "beta_sigmoid-38",
            "state_predelta-38",
        ),
        layer=38,
        byte_count=2_113_536,
    )
    add(
        "new_state-38",
        "VIEW",
        shape=(128, 128, 32, 1),
        sources=("node_gdn_38",),
        layer=38,
    )
    add(
        "cache_s_l38 (view) (copy of new_state-38)",
        "CPY",
        shape=(524288, 1, 1, 1),
        sources=("new_state-38", "cache_s_l38 (view)"),
        layer=38,
    )
    add(
        "ffn_moe_out-38",
        "ADD",
        shape=hidden,
        sources=("node_routed_38", "ffn_moe_weighted-38 (view)"),
        layer=38,
    )
    add(
        "l_out-38",
        "ADD",
        shape=hidden,
        sources=("ffn_out-38", "attn_residual-38"),
        layer=38,
    )
    add("norm-39", "RMS_NORM", shape=hidden, sources=("l_out-38",), layer=39)
    add("attn_norm-39", "MUL", shape=hidden, sources=("norm-39",), layer=39)
    add("Qcur_full-39", "MUL_MAT", sources=("q-weight", "attn_norm-39"), layer=39)
    rope_position = {
        "name": "leaf_70",
        "operation": "NONE",
        "dtype": "i32",
        "shape": [4, 1, 1, 1],
        "byte_strides": [4, 16, 16, 16],
    }
    add(
        "Qcur-39",
        "ROPE",
        shape=(256, 16, 1, 1),
        source_records=(
            _source("Qcur_normed-39", shape=(256, 16, 1, 1)),
            rope_position,
        ),
        layer=39,
    )
    add("Vcur-39", "MUL_MAT", shape=(512, 1, 1, 1), sources=("v-weight", "attn_norm-39"), layer=39)
    add("Kcur-39", "MUL_MAT", shape=(512, 1, 1, 1), sources=("k-weight", "attn_norm-39"), layer=39)
    add(
        "Kcur-39",
        "ROPE",
        shape=(256, 2, 1, 1),
        source_records=(
            _source("Kcur_normed-39", shape=(256, 2, 1, 1)),
            dict(rope_position),
        ),
        layer=39,
    )
    add(
        "cache_k_l39 (view)",
        "SET_ROWS",
        shape=(512, 256, 1, 1),
        source_records=(
            _source("Kcur-39 (view)", shape=(512, 1, 1, 1)),
            {
                "name": "leaf_74",
                "operation": "NONE",
                "dtype": "i64",
                "shape": [1, 1, 1, 1],
                "byte_strides": [8, 8, 8, 8],
            },
            _source("cache_k_l39", shape=(512, 256, 1, 1)),
        ),
    )
    add(
        "cache_v_l39 (reshaped) (view)",
        "SET_ROWS",
        shape=(1, 131072, 1, 1),
        source_records=(
            _source("Vcur-39 (reshaped)", shape=(1, 512, 1, 1)),
            {
                "name": "leaf_76",
                "operation": "NONE",
                "dtype": "i64",
                "shape": [512, 1, 1, 1],
                "byte_strides": [8, 4096, 4096, 4096],
            },
            _source("cache_v_l39 (reshaped)", shape=(1, 131072, 1, 1)),
        ),
    )
    add("kq-39", "MUL_MAT", shape=(256, 1, 16, 1), sources=("cache_k_l39", "Qcur-39"), layer=39)
    add(
        "kq_soft_max-39",
        "SOFT_MAX",
        shape=(256, 1, 16, 1),
        source_records=(
            _source("kq-39", operation="MUL_MAT", shape=(256, 1, 16, 1)),
            {
                "name": "attn_inp_kq_mask",
                "operation": "NONE",
                "dtype": "f32",
                "shape": [256, 1, 1, 1],
                "byte_strides": [4, 1024, 1024, 1024],
            },
        ),
        layer=39,
    )
    add("kqv-39", "MUL_MAT", shape=(256, 1, 16, 1), sources=("cache_v_l39", "kq_soft_max-39"), layer=39)
    add("attn_output-39", "MUL_MAT", shape=hidden, sources=("attn-output-weight", "kqv-39"), layer=39)
    add("attn_residual-39", "ADD", shape=hidden, sources=("attn_output-39", "l_out-38"), layer=39)
    add(
        "ffn_moe_out-39",
        "ADD",
        shape=hidden,
        sources=("node_routed_39", "ffn_moe_weighted-39 (view)"),
        layer=39,
    )
    add("l_out-39", "ADD", shape=hidden, sources=("ffn_out-39", "attn_residual-39"), layer=39)
    add("norm", "RMS_NORM", shape=hidden, sources=("l_out-39",), layer=39)
    add("h_nextn", "MUL", shape=hidden, sources=("norm", "output_norm.weight"))
    add("result_norm", "GET_ROWS", shape=hidden, sources=("h_nextn", "row"))
    add(
        "result_output",
        "MUL_MAT",
        shape=(248320, 1, 1, 1),
        sources=("output.weight", "result_norm"),
    )
    return records


def _write_graph(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(record, separators=(",", ":")) + "\n" for record in records),
        encoding="utf-8",
    )


def test_complete_suffix_map_records_span_and_excludes_only_empty_history(
    tmp_path: Path,
) -> None:
    records = _fixture_graph()
    graph_path = tmp_path / "fresh-graph.jsonl"
    output_json = tmp_path / "capture-map.json"
    output_tsv = tmp_path / "capture-map.tsv"
    _write_graph(graph_path, records)

    result = freeze_complete_k2_suffix(
        graph_path=graph_path,
        output_json=output_json,
        output_tsv=output_tsv,
        max_tensor_bytes=8 * 1024 * 1024,
    )
    graph = read_and_validate_graph_jsonl(graph_path)
    capture_map = json.loads(output_json.read_text(encoding="utf-8"))
    validate_ordinal_capture_map(graph, capture_map)

    entrance = next(index for index, record in enumerate(records) if record["name"] == "l_out-37")
    span_count = len(records) - entrance
    assert result["graph_node_count"] == len(records)
    assert result["ordinal_span_node_count"] == span_count
    assert result["captured_payload_node_count"] == span_count - 10
    assert result["max_tensor_bytes_observed"] == 2_113_536
    assert result["payload_selection_contiguous"] is False
    assert result["excluded_empty_node_count"] == 10
    assert len(capture_map["entries"]) == span_count - 10
    assert Counter(entry["semantic_role"] for entry in capture_map["entries"])["raw"] == span_count - 16
    assert {
        entry["semantic_role"]
        for entry in capture_map["entries"]
        if entry["semantic_role"] != "raw"
    } == set(EQUIVALENCE_ROLES)
    contract = capture_map["suffix_contract"]
    assert contract["ordinal_span_contiguous"] is True
    assert contract["payload_selection_contiguous"] is False
    assert len(contract["excluded_empty_nodes"]) == 10
    assert all(
        node["reason"] == "zero_extent_cache_history_has_no_activation_payload"
        for node in contract["excluded_empty_nodes"]
    )
    invisible = contract["callback_invisible_replay_inputs"]
    assert invisible["replay_readiness"] == "blocked"
    assert invisible["capture_status"] == "blocked_missing_backend_payloads"
    assert invisible["metadata_position_or_shape_inference_allowed"] is False
    assert tuple(invisible["required_semantic_roles"]) == CALLBACK_INVISIBLE_REPLAY_INPUT_ROLES
    assert invisible["map_metadata_schema"] == "rankbounds-k2-replay-input-capture-map-v1"
    assert invisible["records_per_token"] == 5
    assert invisible["payload_bytes_per_token"] == 5152
    requirements = {
        row["semantic_role"]: row for row in invisible["requirements"]
    }
    assert requirements["rope_position_input"]["source_tensor"]["name"] == "leaf_70"
    assert requirements["k_cache_write_indices"]["source_tensor"]["dtype"] == "i64"
    assert requirements["v_cache_write_indices"]["source_tensor"]["shape"] == [512, 1, 1, 1]
    assert requirements["attention_kq_mask"]["source_tensor"]["name"] == "attn_inp_kq_mask"
    assert requirements["context_length"]["source_tensor"] is None
    assert all(
        requirements[role]["source_index"] == 1
        for role in CALLBACK_INVISIBLE_REPLAY_INPUT_ROLES[:-1]
    )
    assert requirements["rope_position_input"]["consumer_ordinal"] != requirements[
        "rope_position_input"
    ]["verifier_consumer_ordinal"]
    assert requirements["rope_position_input"]["source_tensor"]["byte_count"] == 16
    assert requirements["k_cache_write_indices"]["source_tensor"]["byte_count"] == 8
    assert requirements["v_cache_write_indices"]["source_tensor"]["byte_count"] == 4096
    assert requirements["attention_kq_mask"]["source_tensor"]["byte_count"] == 1024
    context = requirements["context_length"]
    assert context["encoding"] == "little_endian_i64"
    assert context["definition"] == (
        "one_past_text_rope_position_for_single_sequence_teacher_forced_batch1"
    )
    assert context["attention_kv_extent"] == 256
    assert context["byte_count"] == 8
    assert all(row["capture_status"] == "blocked" for row in requirements.values())
    tsv = output_tsv.read_text(encoding="utf-8")
    assert tsv == ordinal_capture_map_tsv(capture_map)
    assert "#replay_input_records_per_token\t5\n" in tsv
    assert "#replay_input_payload_bytes_per_token\t5152\n" in tsv
    assert "#replay_input_rope_position_input_source_index\t1\n" in tsv
    assert "#replay_input_rope_position_input_verifier_consumer_ordinal\t" in tsv
    assert "#replay_input_context_length_encoding\tlittle_endian_i64\n" in tsv
    assert (
        "#replay_input_context_length_attention_kv_extent_definition\t"
        "allocated_attention_mask_and_kv_cache_extent_not_logical_context_length\n"
    ) in tsv
    metadata_keys = [
        line.partition("\t")[0][1:]
        for line in tsv.splitlines()
        if line.startswith("#")
    ]
    assert len(metadata_keys) == len(set(metadata_keys))
    assert len(records) != 3777  # The selector derives graph size from the fresh file.


def test_complete_suffix_replay_specs_reject_missing_duplicate_or_changed_fields(
    tmp_path: Path,
) -> None:
    graph_path = tmp_path / "fresh-graph.jsonl"
    output_json = tmp_path / "capture-map.json"
    _write_graph(graph_path, _fixture_graph())
    freeze_complete_k2_suffix(
        graph_path=graph_path,
        output_json=output_json,
        output_tsv=tmp_path / "capture-map.tsv",
        max_tensor_bytes=8 * 1024 * 1024,
    )
    graph = read_and_validate_graph_jsonl(graph_path)
    capture_map = json.loads(output_json.read_text(encoding="utf-8"))
    replay = capture_map["suffix_contract"]["callback_invisible_replay_inputs"]

    changed_maps: list[tuple[str, dict[str, object]]] = []

    missing = deepcopy(capture_map)
    missing_replay = missing["suffix_contract"]["callback_invisible_replay_inputs"]
    missing_replay["requirements"].pop()
    changed_maps.append(("missing", missing))

    duplicate = deepcopy(capture_map)
    duplicate_replay = duplicate["suffix_contract"]["callback_invisible_replay_inputs"]
    duplicate_replay["requirements"].append(
        deepcopy(duplicate_replay["requirements"][0])
    )
    changed_maps.append(("duplicate", duplicate))

    wrong_source_index = deepcopy(capture_map)
    wrong_source_index["suffix_contract"]["callback_invisible_replay_inputs"][
        "requirements"
    ][0]["source_index"] = 0
    changed_maps.append(("source_index", wrong_source_index))

    wrong_source_bytes = deepcopy(capture_map)
    wrong_source_bytes["suffix_contract"]["callback_invisible_replay_inputs"][
        "requirements"
    ][1]["source_tensor"]["byte_count"] = 16
    changed_maps.append(("source_bytes", wrong_source_bytes))

    wrong_consumer = deepcopy(capture_map)
    wrong_consumer["suffix_contract"]["callback_invisible_replay_inputs"][
        "requirements"
    ][2]["consumer_identity_sha256"] = "0" * 64
    changed_maps.append(("consumer_identity", wrong_consumer))

    missing_verifier = deepcopy(capture_map)
    missing_verifier["suffix_contract"]["callback_invisible_replay_inputs"][
        "requirements"
    ][0].pop("verifier_consumer_ordinal")
    changed_maps.append(("rope_verifier", missing_verifier))

    wrong_context_encoding = deepcopy(capture_map)
    wrong_context_encoding["suffix_contract"]["callback_invisible_replay_inputs"][
        "requirements"
    ][4]["encoding"] = "native_i64"
    changed_maps.append(("context_encoding", wrong_context_encoding))

    wrong_context_definition = deepcopy(capture_map)
    wrong_context_definition["suffix_contract"]["callback_invisible_replay_inputs"][
        "requirements"
    ][4]["definition"] = "guessed_from_shape"
    changed_maps.append(("context_definition", wrong_context_definition))

    wrong_payload_total = deepcopy(capture_map)
    wrong_payload_total["suffix_contract"]["callback_invisible_replay_inputs"][
        "payload_bytes_per_token"
    ] = 5151
    changed_maps.append(("payload_total", wrong_payload_total))

    assert replay["requirements"]  # The baseline remains untouched by deep copies.
    for label, changed in changed_maps:
        with pytest.raises(TraceSchemaError, match="replay|ROPE|context|source|consumer"):
            validate_ordinal_capture_map(graph, changed)
        with pytest.raises(TraceSchemaError, match="replay|ROPE|context|source|consumer"):
            ordinal_capture_map_tsv(changed)


def test_suffix_cli_is_exposed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    graph_path = tmp_path / "fresh-graph.jsonl"
    output_json = tmp_path / "capture-map.json"
    output_tsv = tmp_path / "capture-map.tsv"
    _write_graph(graph_path, _fixture_graph())
    code = main(
        [
            "freeze-k2-suffix",
            "--graph",
            str(graph_path),
            "--output-json",
            str(output_json),
            "--output-tsv",
            str(output_tsv),
        ]
    )
    assert code == 0
    assert json.loads(capsys.readouterr().out)["scientific_capture_launched"] is False


def test_suffix_fails_on_unexpected_empty_node_multiplicity(tmp_path: Path) -> None:
    records = _fixture_graph()
    empty = next(record for record in records if record["name"] == "cache_r_l38 (view)")
    empty["operation"] = "MUL"
    graph_path = tmp_path / "fresh-graph.jsonl"
    _write_graph(graph_path, records)
    with pytest.raises(EnumerationError, match="history operations differ"):
        freeze_complete_k2_suffix(
            graph_path=graph_path,
            output_json=tmp_path / "map.json",
            output_tsv=tmp_path / "map.tsv",
            max_tensor_bytes=8 * 1024 * 1024,
        )


def test_suffix_fails_on_changed_boundary_multiplicity(tmp_path: Path) -> None:
    records = _fixture_graph()
    records[0].update(
        {"name": "l_out-37", "operation": "ADD", "shape": [2048, 1, 1, 1], "byte_count": 8192}
    )
    graph_path = tmp_path / "fresh-graph.jsonl"
    _write_graph(graph_path, records)
    with pytest.raises(EnumerationError, match="exactly one layer-38 entrance"):
        freeze_complete_k2_suffix(
            graph_path=graph_path,
            output_json=tmp_path / "map.json",
            output_tsv=tmp_path / "map.tsv",
            max_tensor_bytes=8 * 1024 * 1024,
        )


def test_suffix_fails_on_changed_gdn_or_kv_source_path(tmp_path: Path) -> None:
    records = _fixture_graph()
    gdn = next(record for record in records if record["operation"] == "GATED_DELTA_NET")
    gdn["source_tensors"] = [
        source for source in gdn["source_tensors"] if source["name"] != "state_predelta-38"
    ]
    graph_path = tmp_path / "broken-gdn.jsonl"
    _write_graph(graph_path, records)
    with pytest.raises(EnumerationError, match="missing authenticated source"):
        freeze_complete_k2_suffix(
            graph_path=graph_path,
            output_json=tmp_path / "map.json",
            output_tsv=tmp_path / "map.tsv",
            max_tensor_bytes=8 * 1024 * 1024,
        )

    records = _fixture_graph()
    update = next(
        record
        for record in records
        if record["operation"] == "SET_ROWS"
        and any(source["name"] == "cache_k_l39" for source in record["source_tensors"])
    )
    update["source_tensors"] = [
        source for source in update["source_tensors"] if source["name"] != "cache_k_l39"
    ]
    graph_path = tmp_path / "broken-kv.jsonl"
    _write_graph(graph_path, records)
    with pytest.raises(EnumerationError, match="layer-39 K-cache update"):
        freeze_complete_k2_suffix(
            graph_path=graph_path,
            output_json=tmp_path / "map2.json",
            output_tsv=tmp_path / "map2.tsv",
            max_tensor_bytes=8 * 1024 * 1024,
        )


@pytest.mark.parametrize(
    ("consumer_operation", "source_name"),
    [
        ("ROPE", "leaf_70"),
        ("SET_ROWS", "leaf_74"),
        ("SET_ROWS", "leaf_76"),
        ("SOFT_MAX", "attn_inp_kq_mask"),
    ],
)
def test_suffix_fails_if_callback_invisible_input_identity_changes(
    tmp_path: Path,
    consumer_operation: str,
    source_name: str,
) -> None:
    records = _fixture_graph()
    consumer = next(
        record
        for record in records
        if record["operation"] == consumer_operation
        and any(source["name"] == source_name for source in record["source_tensors"])
    )
    source = next(
        source for source in consumer["source_tensors"] if source["name"] == source_name
    )
    source["shape"] = [2, 1, 1, 1]
    graph_path = tmp_path / f"broken-{source_name}.jsonl"
    _write_graph(graph_path, records)
    with pytest.raises(EnumerationError, match="callback-invisible"):
        freeze_complete_k2_suffix(
            graph_path=graph_path,
            output_json=tmp_path / "map.json",
            output_tsv=tmp_path / "map.tsv",
            max_tensor_bytes=8 * 1024 * 1024,
        )


def test_suffix_fails_on_tensor_limit_or_nonfinal_logits(tmp_path: Path) -> None:
    records = _fixture_graph()
    next(record for record in records if record["operation"] == "GATED_DELTA_NET")[
        "byte_count"
    ] = 4_500_000
    graph_path = tmp_path / "fresh-graph.jsonl"
    _write_graph(graph_path, records)
    with pytest.raises(EnumerationError, match="exceeds max_tensor_bytes"):
        freeze_complete_k2_suffix(
            graph_path=graph_path,
            output_json=tmp_path / "map.json",
            output_tsv=tmp_path / "map.tsv",
            max_tensor_bytes=4 * 1024 * 1024,
        )

    records.append(
        {
            "callback_ask_ordinal": len(records),
            "name": "unexpected-tail",
            "operation": "VIEW",
            "dtype": "f32",
            "shape": [1, 1, 1, 1],
            "byte_strides": [4, 4, 4, 4],
            "byte_count": 4,
            "layer": None,
            "source_tensors": [_source("result_output")],
        }
    )
    graph_path = tmp_path / "tailed-graph.jsonl"
    _write_graph(graph_path, records)
    with pytest.raises(EnumerationError, match="not the final enumerated"):
        freeze_complete_k2_suffix(
            graph_path=graph_path,
            output_json=tmp_path / "map3.json",
            output_tsv=tmp_path / "map3.tsv",
            max_tensor_bytes=8 * 1024 * 1024,
        )


def test_freeze_helper_is_non_capture_and_fail_closed() -> None:
    helper = (WORK_DIR / "scripts" / "freeze_k2_capture_map.ps1").read_text(
        encoding="utf-8"
    )
    assert "freeze-k2-suffix" in helper
    assert "validate-map" in helper
    assert "test ! -e \"$map_json\"" in helper
    assert "test ! -e \"$map_tsv\"" in helper
    assert "--mode capture" not in helper
    assert "tmux new-session" not in helper
