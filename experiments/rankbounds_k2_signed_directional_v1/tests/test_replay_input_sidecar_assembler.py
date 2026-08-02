from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK_DIR / "src"))
sys.path.insert(0, str(TESTS_DIR))

from k2_trace_adapter import (  # noqa: E402
    GraphTensorIdentity,
    SourceIdentity,
    source_identity_sha256,
)
from raw_capture_assembler import (  # noqa: E402
    CALLBACK_INVISIBLE_REPLAY_INPUT_ROLES,
    REPLAY_INPUT_BYTES_PER_TOKEN,
    RawCaptureAssemblyError,
)
from test_raw_capture_assembler import (  # noqa: E402
    CAPTURE_MAP_SHA,
    GRAPH_SHA,
    Fixture,
    _assemble,
    _sha,
)


CONTEXT_DEFINITION = (
    "one_past_text_rope_position_for_single_sequence_teacher_forced_batch1"
)
EXTENT_DEFINITION = (
    "allocated_attention_mask_and_kv_cache_extent_not_logical_context_length"
)


def _source(
    name: str,
    dtype: str,
    shape: list[int],
    byte_strides: list[int],
    *,
    operation: str = "NONE",
) -> dict[str, Any]:
    return {
        "name": name,
        "operation": operation,
        "dtype": dtype,
        "shape": shape,
        "byte_strides": byte_strides,
    }


def _graph_identity(record: dict[str, Any]) -> str:
    identity = GraphTensorIdentity(
        local_graph_ordinal=int(record["callback_ask_ordinal"]),
        name=str(record["name"]),
        operation=str(record["operation"]),
        dtype=str(record["dtype"]),
        shape=tuple(record["shape"]),
        byte_strides=tuple(record["byte_strides"]),
        sources=tuple(
            SourceIdentity.from_mapping(source, "controlled consumer source")
            for source in record["source_tensors"]
        ),
        byte_count=int(record["byte_count"]),
        layer=record["layer"],
    )
    return identity.graph_identity_sha256


class ReplaySidecarFixture:
    def __init__(self, root: Path) -> None:
        self.base = Fixture(root)
        self._append_consumers()
        self.payload, self.records = self._replay_payload_and_records()
        self.rope_verifier_equality = True

    def _append_consumers(self) -> None:
        scalar = _source("controlled_input", "f32", [1, 1, 1, 1], [4, 4, 4, 4])
        rope = _source("leaf_70", "i32", [4, 1, 1, 1], [4, 16, 16, 16])
        k_indices = _source("leaf_74", "i64", [1, 1, 1, 1], [8, 8, 8, 8])
        v_indices = _source("leaf_76", "i64", [512, 1, 1, 1], [8, 4096, 4096, 4096])
        mask = _source("attn_inp_kq_mask", "f32", [256, 1, 1, 1], [4, 1024, 1024, 1024])
        cache = _source("controlled_cache", "f16", [1, 1, 1, 1], [2, 2, 2, 2])
        definitions = (
            (0, "Qcur-39", "ROPE", [scalar, rope]),
            (1, "Kcur-39", "ROPE", [scalar, rope]),
            (3, "cache_k_l39 (view)", "SET_ROWS", [scalar, k_indices, cache]),
            (5, "cache_v_l39 (reshaped) (view)", "SET_ROWS", [scalar, v_indices, cache]),
            (6, "kq_soft_max-39", "SOFT_MAX", [scalar, mask]),
        )
        payload = bytearray(self.base.payload)
        for ordinal, name, operation, sources in definitions:
            offset = len(payload)
            encoded = np.asarray([ordinal + 0.25], dtype="<f4").tobytes()
            payload += encoded
            role = f"controlled_consumer_{ordinal}"
            record = {
                "sample_id": "sample-a",
                "sequence_id": "sequence-a",
                "prompt_domain": "controlled_unit_test",
                "token_position": 0,
                "absolute_position": 2,
                "context_length": 3,
                "token_id": 42,
                "semantic_role": role,
                "callback_ask_ordinal": ordinal,
                "name": name,
                "operation": operation,
                "operation_description": operation,
                "dtype": "f32",
                "shape": [1, 1, 1, 1],
                "byte_strides": [4, 4, 4, 4],
                "byte_count": 4,
                "flags": 0,
                "layer": 39,
                "source_tensors": sources,
                "payload_file": "tensors.bin",
                "payload_offset": offset,
                "payload_length": 4,
                "payload_sha256": _sha(encoded),
            }
            self.base.records.append(record)
            self.base.manifest["capture_specs"].append(
                {
                    "local_graph_ordinal": ordinal,
                    "tensor_name": name,
                    "operation": operation,
                    "dtype": "f32",
                    "shape": [1, 1, 1, 1],
                    "byte_strides": [4, 4, 4, 4],
                    "sources_identity_sha256": source_identity_sha256(
                        tuple(
                            SourceIdentity.from_mapping(source, "controlled source")
                            for source in sources
                        )
                    ),
                    "semantic_role": role,
                    "expected_per_token": 1,
                    "expected_name_multiplicity": 1,
                    "matched_count": 1,
                }
            )
        self.base.payload = bytes(payload)
        self.base.manifest["records_written"] = len(self.base.records)
        self.base.manifest["payload_bytes_written"] = len(self.base.payload)

    def _consumer_record(self, ordinal: int) -> dict[str, Any]:
        return next(
            record
            for record in self.base.records
            if record["callback_ask_ordinal"] == ordinal
        )

    def _replay_payload_and_records(self) -> tuple[bytes, list[dict[str, Any]]]:
        role_payloads = {
            "rope_position_input": np.asarray([2, 2, 2, 0], dtype="<i4").tobytes(),
            "k_cache_write_indices": np.asarray([2], dtype="<i8").tobytes(),
            "v_cache_write_indices": np.arange(512, dtype="<i8").tobytes(),
            "attention_kq_mask": np.concatenate(
                (
                    np.zeros(3, dtype="<f4"),
                    np.full(253, -np.inf, dtype="<f4"),
                )
            ).tobytes(),
            "context_length": np.asarray([3], dtype="<i8").tobytes(),
        }
        role_sources = {
            "rope_position_input": ("leaf_70", "NONE", "i32", [4, 1, 1, 1], [4, 16, 16, 16], 16),
            "k_cache_write_indices": ("leaf_74", "NONE", "i64", [1, 1, 1, 1], [8, 8, 8, 8], 8),
            "v_cache_write_indices": ("leaf_76", "NONE", "i64", [512, 1, 1, 1], [8, 4096, 4096, 4096], 4096),
            "attention_kq_mask": ("attn_inp_kq_mask", "NONE", "f32", [256, 1, 1, 1], [4, 1024, 1024, 1024], 1024),
            "context_length": ("ranktrace_context_length", "BACKEND_SCALAR", "i64", [1, 1, 1, 1], [8, 8, 8, 8], 8),
        }
        role_consumers = {
            "rope_position_input": [0, 1],
            "k_cache_write_indices": [3],
            "v_cache_write_indices": [5],
            "attention_kq_mask": [6],
            "context_length": [3, 5, 6],
        }
        payload = bytearray()
        records: list[dict[str, Any]] = []
        for role in CALLBACK_INVISIBLE_REPLAY_INPUT_ROLES:
            encoded = role_payloads[role]
            offset = len(payload)
            payload += encoded
            name, operation, dtype, shape, strides, byte_count = role_sources[role]
            source = _source(name, dtype, shape, strides, operation=operation)
            consumers = role_consumers[role]
            context = role == "context_length"
            records.append(
                {
                    "schema": "rankbounds-k2-replay-input-record-v1",
                    "sample_id": "sample-a",
                    "sequence_id": "sequence-a",
                    "prompt_domain": "controlled_unit_test",
                    "token_position": 0,
                    "absolute_position": 2,
                    "context_length": 3,
                    "attention_kv_extent": 256,
                    "token_id": 42,
                    "semantic_role": role,
                    "record_kind": "context_scalar" if context else "tensor_graph_input",
                    "consumer_ordinals": consumers,
                    "consumer_identities_sha256": [
                        {
                            "local_graph_ordinal": ordinal,
                            "graph_identity_sha256": _graph_identity(
                                self._consumer_record(ordinal)
                            ),
                        }
                        for ordinal in consumers
                    ],
                    "source_index": None if context else 1,
                    "source_name": name,
                    "source_operation": operation,
                    "source_dtype": dtype,
                    "source_shape": shape,
                    "source_byte_strides": strides,
                    "source_byte_count": byte_count,
                    "source_identity_sha256": None
                    if context
                    else source_identity_sha256(
                        (SourceIdentity.from_mapping(source, "replay source"),)
                    ),
                    "encoding": "little_endian_i64" if context else "raw_tensor_bytes",
                    "definition": CONTEXT_DEFINITION if context else None,
                    "expected_per_token": 1,
                    "payload_file": "replay_inputs.bin",
                    "payload_offset": offset,
                    "payload_length": len(encoded),
                    "payload_sha256": _sha(encoded),
                    "graph_sha256": GRAPH_SHA,
                    "capture_map_sha256": CAPTURE_MAP_SHA,
                }
            )
        assert len(payload) == REPLAY_INPUT_BYTES_PER_TOKEN
        return bytes(payload), records

    def commit(self) -> str:
        self.base.commit()
        jsonl = b"".join(
            json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
            + b"\n"
            for record in self.records
        )
        (self.base.root / "replay_inputs.jsonl").write_bytes(jsonl)
        (self.base.root / "replay_inputs.bin").write_bytes(self.payload)
        self.base.manifest["raw_files"].extend(
            (
                {
                    "path": "replay_inputs.jsonl",
                    "bytes": len(jsonl),
                    "sha256": _sha(jsonl),
                },
                {
                    "path": "replay_inputs.bin",
                    "bytes": len(self.payload),
                    "sha256": _sha(self.payload),
                },
            )
        )
        self.base.manifest["replay_input_capture"] = {
            "schema": "rankbounds-k2-replay-input-capture-v1",
            "records_per_token": 5,
            "record_count": len(self.records),
            "payload_bytes_per_token": REPLAY_INPUT_BYTES_PER_TOKEN,
            "total_payload_bytes": len(self.payload),
            "semantic_roles": list(CALLBACK_INVISIBLE_REPLAY_INPUT_ROLES),
            "jsonl_file": "replay_inputs.jsonl",
            "jsonl_sha256": _sha(jsonl),
            "jsonl_byte_count": len(jsonl),
            "payload_file": "replay_inputs.bin",
            "payload_sha256": _sha(self.payload),
            "payload_byte_count": len(self.payload),
            "context_encoding": "little_endian_i64",
            "context_definition": CONTEXT_DEFINITION,
            "attention_kv_extent": 256,
            "attention_kv_extent_definition": EXTENT_DEFINITION,
            "rope_verifier_equality": self.rope_verifier_equality,
        }
        manifest_bytes = (
            json.dumps(
                self.base.manifest, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            + b"\n"
        )
        (self.base.root / "manifest.json").write_bytes(manifest_bytes)
        return _sha(manifest_bytes)


def _fixture(tmp_path: Path) -> ReplaySidecarFixture:
    fixture = ReplaySidecarFixture(tmp_path / "capture")
    fixture.commit()
    return fixture


def _assemble_replay(fixture: ReplaySidecarFixture, manifest_sha: str | None = None):
    if manifest_sha is None:
        manifest_sha = _sha((fixture.base.root / "manifest.json").read_bytes())
    return _assemble(fixture.base, manifest_sha)


def _record(fixture: ReplaySidecarFixture, role: str) -> dict[str, Any]:
    return next(record for record in fixture.records if record["semantic_role"] == role)


def test_authenticated_replay_sidecars_are_ready_and_mask_allows_negative_infinity(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    capture = _assemble_replay(fixture)
    assert capture.replay_readiness == "ready"
    assert capture.replay_block_reason == ""
    assert capture.missing_replay_inputs == ()
    assert len(capture.replay_inputs) == 5
    assert capture.require_replay_input(0, "context_length").load_context_length() == 3
    mask = capture.load_replay_input(0, "attention_kq_mask")
    assert mask.shape == (256, 1, 1, 1)
    assert np.isneginf(mask.reshape(-1)[-1])
    assert not mask.flags.writeable


def test_replay_sidecar_outer_and_per_record_hashes_are_independently_checked(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    payload_path = fixture.base.root / "replay_inputs.bin"
    tampered = bytearray(payload_path.read_bytes())
    tampered[0] ^= 1
    payload_path.write_bytes(tampered)
    with pytest.raises(RawCaptureAssemblyError, match="raw file SHA-256 differs"):
        _assemble_replay(fixture)

    fixture = ReplaySidecarFixture(tmp_path / "capture-record")
    tampered = bytearray(fixture.payload)
    tampered[0] ^= 1
    fixture.payload = bytes(tampered)
    trusted_sha = fixture.commit()
    with pytest.raises(RawCaptureAssemblyError, match="replay-input payload SHA-256 differs"):
        _assemble_replay(fixture, trusted_sha)


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("overlap", "overlapping replay-input payload"),
        ("gap", "unauthenticated gap"),
        ("out_of_bounds", "out of bounds"),
    ),
)
def test_replay_sidecar_spans_reject_overlap_gap_and_out_of_bounds(
    tmp_path: Path, mutation: str, message: str
) -> None:
    fixture = ReplaySidecarFixture(tmp_path / mutation)
    second = fixture.records[1]
    if mutation == "overlap":
        second["payload_offset"] -= 1
    elif mutation == "gap":
        second["payload_offset"] += 1
    else:
        second["payload_offset"] = len(fixture.payload)
    if mutation != "out_of_bounds":
        offset = int(second["payload_offset"])
        length = int(second["payload_length"])
        second["payload_sha256"] = _sha(fixture.payload[offset : offset + length])
    trusted_sha = fixture.commit()
    with pytest.raises(RawCaptureAssemblyError, match=message):
        _assemble_replay(fixture, trusted_sha)


def test_replay_sidecar_exact_roles_bytes_and_identities_are_fail_closed(
    tmp_path: Path,
) -> None:
    fixture = ReplaySidecarFixture(tmp_path / "roles")
    fixture.records[1]["semantic_role"] = "not_an_exact_role"
    trusted_sha = fixture.commit()
    with pytest.raises(RawCaptureAssemblyError, match="five-role order"):
        _assemble_replay(fixture, trusted_sha)

    fixture = ReplaySidecarFixture(tmp_path / "consumer")
    _record(fixture, "attention_kq_mask")["consumer_identities_sha256"][0][
        "graph_identity_sha256"
    ] = "0" * 64
    trusted_sha = fixture.commit()
    with pytest.raises(RawCaptureAssemblyError, match="consumer full identity"):
        _assemble_replay(fixture, trusted_sha)

    fixture = ReplaySidecarFixture(tmp_path / "source")
    _record(fixture, "k_cache_write_indices")["source_identity_sha256"] = "0" * 64
    trusted_sha = fixture.commit()
    with pytest.raises(RawCaptureAssemblyError, match="source identity SHA-256"):
        _assemble_replay(fixture, trusted_sha)

    fixture = ReplaySidecarFixture(tmp_path / "bytes")
    fixture.base.manifest["replay_input_capture"] = {}
    fixture.payload += b"\x00"
    trusted_sha = fixture.commit()
    with pytest.raises(
        RawCaptureAssemblyError,
        match="total_payload_bytes is inconsistent|5152 per token",
    ):
        _assemble_replay(fixture, trusted_sha)


@pytest.mark.parametrize("bad_value", (np.nan, np.inf))
def test_replay_sidecar_mask_rejects_nan_and_positive_infinity(
    tmp_path: Path, bad_value: float
) -> None:
    fixture = ReplaySidecarFixture(tmp_path / f"mask-{str(bad_value)}")
    record = _record(fixture, "attention_kq_mask")
    payload = bytearray(fixture.payload)
    offset = int(record["payload_offset"])
    payload[offset : offset + 4] = np.asarray([bad_value], dtype="<f4").tobytes()
    fixture.payload = bytes(payload)
    record["payload_sha256"] = _sha(
        fixture.payload[offset : offset + int(record["payload_length"])]
    )
    trusted_sha = fixture.commit()
    with pytest.raises(RawCaptureAssemblyError, match=r"NaN or \+inf"):
        _assemble_replay(fixture, trusted_sha)


def test_replay_sidecar_rope_verifier_context_and_extent_cross_checks(
    tmp_path: Path,
) -> None:
    fixture = ReplaySidecarFixture(tmp_path / "rope-verifier")
    fixture.rope_verifier_equality = False
    trusted_sha = fixture.commit()
    with pytest.raises(RawCaptureAssemblyError, match="ROPE verifier equality"):
        _assemble_replay(fixture, trusted_sha)

    fixture = ReplaySidecarFixture(tmp_path / "context")
    record = _record(fixture, "context_length")
    payload = bytearray(fixture.payload)
    offset = int(record["payload_offset"])
    payload[offset : offset + 8] = np.asarray([4], dtype="<i8").tobytes()
    fixture.payload = bytes(payload)
    record["payload_sha256"] = _sha(fixture.payload[offset : offset + 8])
    trusted_sha = fixture.commit()
    with pytest.raises(RawCaptureAssemblyError, match="context-length payload cross-check"):
        _assemble_replay(fixture, trusted_sha)

    fixture = ReplaySidecarFixture(tmp_path / "extent")
    _record(fixture, "context_length")["attention_kv_extent"] = 255
    trusted_sha = fixture.commit()
    with pytest.raises(RawCaptureAssemblyError, match="attention_kv_extent differs"):
        _assemble_replay(fixture, trusted_sha)
