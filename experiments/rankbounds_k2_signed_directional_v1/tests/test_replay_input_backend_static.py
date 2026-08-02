from __future__ import annotations

import json
from pathlib import Path


WORK_DIR = Path(__file__).resolve().parents[1]
BACKEND = WORK_DIR / "src" / "llama_ranktrace_k2"
CANONICAL_MAP = (
    WORK_DIR
    / "runs"
    / "graph_enumeration"
    / "replay-input-map-20260802-01"
    / "tables"
    / "k2_suffix_capture_map.tsv"
)


def test_backend_consumes_exact_frozen_replay_map_and_sources() -> None:
    source = (BACKEND / "llama-ranktrace.cpp").read_text(encoding="utf-8")
    capture_map = CANONICAL_MAP.read_text(encoding="utf-8")
    assert "rankbounds-k2-replay-input-capture-map-v1" in capture_map
    assert "#replay_input_records_per_token\t5" in capture_map
    assert "#replay_input_payload_bytes_per_token\t5152" in capture_map
    for role in (
        "rope_position_input",
        "k_cache_write_indices",
        "v_cache_write_indices",
        "attention_kq_mask",
        "context_length",
    ):
        assert role in source
        assert role in capture_map
    for name in ("leaf_70", "leaf_74", "leaf_76", "attn_inp_kq_mask"):
        assert name in source
        assert name in capture_map
    assert "parse_replay_input_contract" in source
    assert "metadata_order != expected_order" in source
    assert "replay_singleton_source_identity_sha256" in source
    assert "graph_identity_sha256(consumer_snapshot" in source


def test_backend_reads_owned_sources_at_ask_and_verifies_rope_context() -> None:
    source = (BACKEND / "llama-ranktrace.cpp").read_text(encoding="utf-8")
    assert "capture_replay_input_at_ask" in source
    assert "consumer->src[matched_input->source_index]" in source
    assert "ggml_backend_tensor_get(source, payload.data(), 0, payload.size())" in source
    assert "state.pending_rope_payload != payload" in source
    assert "the two independently read ROPE replay sources are not identical" in source
    assert "decode_little_endian_i32" in source
    assert "encode_little_endian_i64" in source
    assert "ROPE/context cross-check failed" in source
    assert "context_attention_kv_extent" in source
    assert "exceeds " in source
    assert "the frozen attention KV extent" in source
    assert "replay-input multiplicity/cross-check failure" in source


def test_replay_writer_is_atomic_exact_and_manifest_authenticated() -> None:
    header = (BACKEND / "trace-writer.h").read_text(encoding="utf-8")
    writer = (BACKEND / "trace-writer.cpp").read_text(encoding="utf-8")
    source = (BACKEND / "llama-ranktrace.cpp").read_text(encoding="utf-8")
    assert "replay_inputs" in header
    assert "replay_inputs.jsonl.partial" in writer
    assert "replay_inputs.bin.partial" in writer
    assert "rankbounds-k2-replay-input-record-v1" in writer
    assert '\\"attention_kv_extent\\"' in writer
    assert "item.payload = std::move(payload)" in source
    assert "replay_input_stats.dropped_record_count != 0" in source
    assert "replay_input_capture" in source
    assert "rankbounds-k2-replay-input-capture-v1" in source
    assert '"replay_inputs.jsonl", "replay_inputs.bin"' in source
    assert source.count("require_no_partial_files(opts.output_directory)") == 2


def test_manifest_exact_schema_matches_fail_closed_assembler() -> None:
    assembler = (WORK_DIR / "src" / "raw_capture_assembler.py").read_text(
        encoding="utf-8"
    )
    source = (BACKEND / "llama-ranktrace.cpp").read_text(encoding="utf-8")
    required_manifest_fields = (
        "records_per_token",
        "record_count",
        "payload_bytes_per_token",
        "total_payload_bytes",
        "semantic_roles",
        "jsonl_file",
        "jsonl_sha256",
        "jsonl_byte_count",
        "payload_file",
        "payload_sha256",
        "payload_byte_count",
        "context_encoding",
        "context_definition",
        "attention_kv_extent",
        "attention_kv_extent_definition",
        "rope_verifier_equality",
    )
    for field in required_manifest_fields:
        assert f'\\"{field}\\"' in source
        assert f'"{field}"' in assembler
    assert "set(contract) == _REPLAY_INPUT_CAPTURE_KEYS" in assembler
    assert "set(mapping) == _REPLAY_INPUT_RECORD_KEYS" in assembler


def test_build_provenance_records_replay_backend_contract() -> None:
    script = (WORK_DIR / "scripts" / "build_trace_backend.ps1").read_text(
        encoding="utf-8"
    )
    assert "rankbounds-k2-linux-trace-backend-build-v3" in script
    assert '"replay_input_capture_backend": true' in script
    assert '"replay_input_records_per_token": 5' in script
    assert '"replay_input_payload_bytes_per_token": 5152' in script
    assert '"replay_input_owned_payload_buffers": true' in script
