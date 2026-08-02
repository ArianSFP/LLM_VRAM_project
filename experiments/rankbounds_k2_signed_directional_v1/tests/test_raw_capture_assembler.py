from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import sys
from typing import Any

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from k2_trace_adapter import SourceIdentity, source_identity_sha256  # noqa: E402
from raw_capture_assembler import (  # noqa: E402
    CALLBACK_INVISIBLE_REPLAY_INPUT_ROLES,
    RawCaptureAssemblyError,
    assemble_raw_capture,
)


MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
LLAMA_COMMIT = "0e4a0362239713ea95a6864a17a8de4b0ad90d62"
GRAPH_SHA = "1" * 64
CAPTURE_MAP_SHA = "2" * 64


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source() -> dict[str, Any]:
    return {
        "name": "source",
        "operation": "NONE",
        "dtype": "f32",
        "shape": [2, 2, 1, 1],
        "byte_strides": [4, 8, 16, 16],
    }


def _source_sha(source: dict[str, Any]) -> str:
    return source_identity_sha256((SourceIdentity.from_mapping(source, "source"),))


class Fixture:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir()

        # Four logical f32 values with an eight-byte hole between ne1 rows.
        first = bytearray(24)
        struct.pack_into("<f", first, 0, 1.0)
        struct.pack_into("<f", first, 4, 2.0)
        struct.pack_into("<f", first, 16, 3.0)
        struct.pack_into("<f", first, 20, 4.0)
        second = np.asarray([7, 8, 9], dtype="<i4").tobytes()
        self.payload = bytes(first) + second

        source = _source()
        self.records: list[dict[str, Any]] = [
            {
                "sample_id": "sample-a",
                "sequence_id": "sequence-a",
                "prompt_domain": "controlled_unit_test",
                "token_position": 0,
                "absolute_position": 2,
                "context_length": 3,
                "token_id": 42,
                "semantic_role": "view_with_padding",
                "callback_ask_ordinal": 2,
                "name": "padded-view",
                "operation": "VIEW",
                "operation_description": "VIEW",
                "dtype": "f32",
                "shape": [2, 2, 1, 1],
                "byte_strides": [4, 16, 32, 32],
                "byte_count": 24,
                "flags": 0,
                "layer": 39,
                "source_tensors": [source],
                "payload_file": "tensors.bin",
                "payload_offset": 0,
                "payload_length": 24,
                "payload_sha256": _sha(self.payload[:24]),
            },
            {
                "sample_id": "sample-a",
                "sequence_id": "sequence-a",
                "prompt_domain": "controlled_unit_test",
                "token_position": 0,
                "absolute_position": 2,
                "context_length": 3,
                "token_id": 42,
                "semantic_role": "indices",
                "callback_ask_ordinal": 4,
                "name": "indices",
                "operation": "GET_ROWS",
                "operation_description": "GET_ROWS",
                "dtype": "i32",
                "shape": [3, 1, 1, 1],
                "byte_strides": [4, 12, 12, 12],
                "byte_count": 12,
                "flags": 0,
                "layer": 39,
                "source_tensors": [source],
                "payload_file": "tensors.bin",
                "payload_offset": 24,
                "payload_length": 12,
                "payload_sha256": _sha(self.payload[24:36]),
            },
        ]
        source_sha = _source_sha(source)
        self.manifest: dict[str, Any] = {
            "format": "llama-ranktrace-raw-v1",
            "scientific_trace_format": False,
            "conversion_required": "rankbounds-qwen-trace-v2 assembler and semantic validator",
            "mode": "capture",
            "run_status": "complete",
            "used_for_timing": False,
            "llama_cpp_commit": LLAMA_COMMIT,
            "capture_selection": {
                "policy": "ordinal_name_op_dtype_shape_strides_sources",
                "name_only_selection": False,
                "capture_map_path": "capture.tsv",
                "capture_map_sha256": CAPTURE_MAP_SHA,
                "graph_sha256": GRAPH_SHA,
                "graph_node_count": 10,
            },
            "expected_model_sha256": MODEL_SHA,
            "observed_model_sha256": MODEL_SHA,
            "model_sha256_verified_by_tool": True,
            "model_open_policy": {"read_only": True, "mmap": True, "mlock": False},
            "execution": {
                "teacher_forced": True,
                "free_generation": False,
                "warmup": False,
                "n_batch": 1,
                "n_ubatch": 1,
            },
            "sample_id": "sample-a",
            "sequence_id": "sequence-a",
            "prompt_domain": "controlled_unit_test",
            "prompt_token_ids": [10, 11],
            "resume_replay_token_ids": [],
            "capture_token_offset": 0,
            "planned_committed_token_ids": [42],
            "committed_token_ids": [42],
            "committed_token_count": 1,
            "capture_specs": [
                {
                    "local_graph_ordinal": 2,
                    "tensor_name": "padded-view",
                    "operation": "VIEW",
                    "dtype": "f32",
                    "shape": [2, 2, 1, 1],
                    "byte_strides": [4, 16, 32, 32],
                    "sources_identity_sha256": source_sha,
                    "semantic_role": "view_with_padding",
                    "expected_per_token": 1,
                    "expected_name_multiplicity": 1,
                    "matched_count": 1,
                },
                {
                    "local_graph_ordinal": 4,
                    "tensor_name": "indices",
                    "operation": "GET_ROWS",
                    "dtype": "i32",
                    "shape": [3, 1, 1, 1],
                    "byte_strides": [4, 12, 12, 12],
                    "sources_identity_sha256": source_sha,
                    "semantic_role": "indices",
                    "expected_per_token": 1,
                    "expected_name_multiplicity": 1,
                    "matched_count": 1,
                },
            ],
            "strict_ask_filter": True,
            "ordinal_qualified_capture": True,
            "capture_copy_owned_before_callback_return": True,
            "queue": {"dropped_record_count": 0},
            "records_written": 2,
            "payload_bytes_written": 36,
            "raw_files": [],
        }

    def commit(self) -> str:
        tensor_path = self.root / "tensors.bin"
        metadata_path = self.root / "tensors.jsonl"
        tensor_path.write_bytes(self.payload)
        metadata_bytes = b"".join(
            json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
            for record in self.records
        )
        metadata_path.write_bytes(metadata_bytes)
        self.manifest["raw_files"] = [
            {"path": "tensors.jsonl", "bytes": len(metadata_bytes), "sha256": _sha(metadata_bytes)},
            {"path": "tensors.bin", "bytes": len(self.payload), "sha256": _sha(self.payload)},
        ]
        manifest_bytes = (
            json.dumps(self.manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
            + b"\n"
        )
        (self.root / "manifest.json").write_bytes(manifest_bytes)
        return _sha(manifest_bytes)


def _fixture(tmp_path: Path) -> Fixture:
    fixture = Fixture(tmp_path / "capture")
    fixture.commit()
    return fixture


def _assemble(fixture: Fixture, manifest_sha: str | None = None):
    if manifest_sha is None:
        manifest_sha = _sha((fixture.root / "manifest.json").read_bytes())
    return assemble_raw_capture(
        fixture.root,
        expected_manifest_sha256=manifest_sha,
        expected_capture_map_sha256=CAPTURE_MAP_SHA,
        expected_graph_sha256=GRAPH_SHA,
    )


def test_stride_aware_assembly_exposes_ordinal_and_role_arrays(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    capture = _assemble(fixture)

    by_ordinal = capture.load_ordinal(0, 2)
    by_role = capture.load_role(0, "view_with_padding")
    assert by_ordinal.shape == (2, 2, 1, 1)
    assert np.array_equal(by_ordinal, by_role)
    assert by_ordinal[:, :, 0, 0].tolist() == [[1.0, 3.0], [2.0, 4.0]]
    assert capture.load_role(0, "indices")[:, 0, 0, 0].tolist() == [7, 8, 9]
    assert capture.require_ordinal(0, 2).axis_order == (
        "ggml_ne0",
        "ggml_ne1",
        "ggml_ne2",
        "ggml_ne3",
    )
    assert by_ordinal.flags.writeable is False
    with pytest.raises(ValueError):
        by_ordinal[0, 0, 0, 0] = 99.0

    assert capture.replay_readiness == "blocked"
    assert capture.missing_replay_inputs == CALLBACK_INVISIBLE_REPLAY_INPUT_ROLES
    assert "ROPE" in capture.replay_block_reason


def test_manifest_requires_external_untampered_trust_anchor(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    trusted_sha = _sha((fixture.root / "manifest.json").read_bytes())
    manifest_path = fixture.root / "manifest.json"
    tampered = manifest_path.read_bytes().replace(b"sample-a", b"sample-b", 1)
    manifest_path.write_bytes(tampered)
    with pytest.raises(RawCaptureAssemblyError, match="external trust anchor"):
        _assemble(fixture, trusted_sha)


def test_declared_raw_file_tamper_is_rejected(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    trusted_sha = _sha((fixture.root / "manifest.json").read_bytes())
    tensor_path = fixture.root / "tensors.bin"
    tampered = bytearray(tensor_path.read_bytes())
    tampered[-1] ^= 0x01
    tensor_path.write_bytes(tampered)
    with pytest.raises(RawCaptureAssemblyError, match="raw file SHA-256 differs"):
        _assemble(fixture, trusted_sha)


def test_per_payload_sha_is_checked_after_raw_file_authentication(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    tampered = bytearray(fixture.payload)
    tampered[0] ^= 0x01
    fixture.payload = bytes(tampered)
    # Keep the old record-level payload hash, but authentically update the
    # enclosing raw-file hash and the external manifest anchor.
    trusted_sha = fixture.commit()
    with pytest.raises(RawCaptureAssemblyError, match="tensor payload SHA-256 differs"):
        _assemble(fixture, trusted_sha)


def test_overlapping_payload_intervals_are_rejected(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    fixture.records[1]["payload_offset"] = 20
    fixture.records[1]["payload_sha256"] = _sha(fixture.payload[20:32])
    trusted_sha = fixture.commit()
    with pytest.raises(RawCaptureAssemblyError, match="overlapping payload"):
        _assemble(fixture, trusted_sha)


def test_out_of_bounds_payload_interval_is_rejected(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    fixture.records[1]["payload_offset"] = 32
    fixture.records[1]["payload_sha256"] = "0" * 64
    trusted_sha = fixture.commit()
    with pytest.raises(RawCaptureAssemblyError, match="out of bounds"):
        _assemble(fixture, trusted_sha)


def test_overlapping_tensor_byte_strides_are_rejected(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    fixture.records[0]["byte_strides"] = [4, 4, 16, 16]
    fixture.manifest["capture_specs"][0]["byte_strides"] = [4, 4, 16, 16]
    trusted_sha = fixture.commit()
    with pytest.raises(RawCaptureAssemblyError, match="overlapping/non-affine byte-stride"):
        _assemble(fixture, trusted_sha)


def test_unsupported_dtype_is_rejected_without_guessing(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    fixture.records[0]["dtype"] = "bf16"
    fixture.manifest["capture_specs"][0]["dtype"] = "bf16"
    trusted_sha = fixture.commit()
    with pytest.raises(RawCaptureAssemblyError, match="unsupported raw tensor dtype"):
        _assemble(fixture, trusted_sha)


def test_missing_or_ambiguous_semantic_roles_fail_closed(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    capture = _assemble(fixture)
    with pytest.raises(RawCaptureAssemblyError, match="missing or ambiguous"):
        capture.require_role(0, "never_captured")

    fixture.records[1]["semantic_role"] = "view_with_padding"
    fixture.manifest["capture_specs"][1]["semantic_role"] = "view_with_padding"
    trusted_sha = fixture.commit()
    capture = _assemble(fixture, trusted_sha)
    with pytest.raises(RawCaptureAssemblyError, match="2 matches"):
        capture.require_role(0, "view_with_padding")


def test_symlinked_capture_root_is_rejected_when_supported(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    trusted_sha = _sha((fixture.root / "manifest.json").read_bytes())
    alias = tmp_path / "capture-alias"
    try:
        os.symlink(fixture.root, alias, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this Windows account cannot create a test symlink")
    with pytest.raises(RawCaptureAssemblyError, match="symlink/reparse"):
        assemble_raw_capture(alias, expected_manifest_sha256=trusted_sha)
