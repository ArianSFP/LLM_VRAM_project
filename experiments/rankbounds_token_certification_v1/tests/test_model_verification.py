from __future__ import annotations

import hashlib
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from model_verification.gguf_model_verifier import (  # noqa: E402
    GGUFError,
    GeometryExpectations,
    _windows_process_counters,
    parse_gguf_index,
    stream_sha256,
    verify_model_geometry,
)


def _gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _metadata_string(key: str, value: str) -> bytes:
    return _gguf_string(key) + struct.pack("<I", 8) + _gguf_string(value)


def _metadata_u32(key: str, value: int) -> bytes:
    return _gguf_string(key) + struct.pack("<II", 4, value)


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _write_fixture(
    path: Path,
    *,
    selected_experts: int = 2,
    overlapping_offsets: bool = False,
) -> None:
    architecture = "fixturemoe"
    layers = 2
    hidden = 64
    expert_width = 32
    experts = 4
    alignment = 32
    metadata = [
        _metadata_string("general.architecture", architecture),
        _metadata_u32("general.alignment", alignment),
        _metadata_u32(f"{architecture}.block_count", layers),
        _metadata_u32(f"{architecture}.embedding_length", hidden),
        _metadata_u32(f"{architecture}.expert_count", experts),
        _metadata_u32(
            f"{architecture}.expert_used_count", selected_experts
        ),
        _metadata_u32(
            f"{architecture}.expert_feed_forward_length", expert_width
        ),
    ]
    raw_tensors: list[tuple[str, tuple[int, ...], int]] = []
    for layer in range(layers):
        raw_tensors.extend(
            [
                (
                    f"blk.{layer}.ffn_down_exps.weight",
                    (expert_width, hidden, experts),
                    8,
                ),
                (
                    f"blk.{layer}.ffn_gate_exps.weight",
                    (hidden, expert_width, experts),
                    8,
                ),
                (
                    f"blk.{layer}.ffn_up_exps.weight",
                    (hidden, expert_width, experts),
                    8,
                ),
            ]
        )

    tensor_bytes = hidden * expert_width * experts // 32 * 34
    relative_offsets: list[int] = []
    cursor = 0
    for tensor_index in range(len(raw_tensors)):
        relative_offsets.append(
            0 if overlapping_offsets and tensor_index == 1 else cursor
        )
        cursor += _align_up(tensor_bytes, alignment)

    tensor_table = bytearray()
    for (name, dimensions, type_id), offset in zip(
        raw_tensors, relative_offsets
    ):
        tensor_table += _gguf_string(name)
        tensor_table += struct.pack("<I", len(dimensions))
        tensor_table += b"".join(
            struct.pack("<Q", dimension) for dimension in dimensions
        )
        tensor_table += struct.pack("<IQ", type_id, offset)

    header = bytearray(b"GGUF")
    header += struct.pack("<IQQ", 3, len(raw_tensors), len(metadata))
    header += b"".join(metadata)
    header += tensor_table
    data_offset = _align_up(len(header), alignment)
    header += b"\x00" * (data_offset - len(header))
    header += b"\x00" * cursor
    path.write_bytes(header)


class ModelVerificationTests(unittest.TestCase):
    def setUp(self) -> None:
        temp_root = WORK_DIR / "tmp"
        temp_root.mkdir(parents=True, exist_ok=True)
        self._temporary = tempfile.TemporaryDirectory(
            prefix="model_verify_test_", dir=temp_root
        )
        self.temp_dir = Path(self._temporary.name)

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def test_readonly_mmap_index_and_logical_shapes(self) -> None:
        model = self.temp_dir / "fixture.gguf"
        _write_fixture(model)
        index = parse_gguf_index(model)
        geometry, routed = verify_model_geometry(
            index,
            GeometryExpectations(
                layers=2,
                experts=4,
                selected_experts=2,
                residual_width=64,
                expert_intermediate_width=32,
            ),
        )
        self.assertEqual(index.access_mode, "read_only_file_backed_mmap")
        self.assertEqual(index.version, 3)
        self.assertEqual(len(routed), 6)
        self.assertEqual(geometry["routed_tensor_type_counts"], {"Q8_0": 6})
        gate = next(row for row in routed if row.projection == "gate")
        down = next(row for row in routed if row.projection == "down")
        self.assertEqual(gate.ggml_dimensions, (64, 32, 4))
        self.assertEqual(gate.logical_expert_shape, (32, 64))
        self.assertEqual(down.ggml_dimensions, (32, 64, 4))
        self.assertEqual(down.logical_expert_shape, (64, 32))
        self.assertEqual(gate.expert_encoded_bytes, 2176)

    def test_selected_expert_metadata_mismatch_is_rejected(self) -> None:
        model = self.temp_dir / "wrong_selected.gguf"
        _write_fixture(model, selected_experts=3)
        index = parse_gguf_index(model)
        with self.assertRaisesRegex(GGUFError, "expert_used_count"):
            verify_model_geometry(
                index,
                GeometryExpectations(
                    layers=2,
                    experts=4,
                    selected_experts=2,
                    residual_width=64,
                    expert_intermediate_width=32,
                ),
            )

    def test_overlapping_payload_ranges_are_rejected(self) -> None:
        model = self.temp_dir / "overlap.gguf"
        _write_fixture(model, overlapping_offsets=True)
        with self.assertRaisesRegex(GGUFError, "tensor overlap"):
            parse_gguf_index(model)

    def test_streaming_sha256_hashes_exact_file(self) -> None:
        model = self.temp_dir / "hash.bin"
        payload = bytes(range(251)) * 37
        model.write_bytes(payload)
        digest, count = stream_sha256(model, chunk_bytes=97)
        self.assertEqual(digest, hashlib.sha256(payload).hexdigest())
        self.assertEqual(count, len(payload))

    def test_source_fixture_is_not_modified(self) -> None:
        model = self.temp_dir / "immutable.gguf"
        _write_fixture(model)
        before = hashlib.sha256(model.read_bytes()).digest()
        parse_gguf_index(model)
        after = hashlib.sha256(model.read_bytes()).digest()
        self.assertEqual(after, before)

    @unittest.skipUnless(os.name == "nt", "Windows process counters")
    def test_windows_resource_counters_are_available(self) -> None:
        counters = _windows_process_counters()
        self.assertIsNotNone(counters)
        assert counters is not None
        self.assertGreater(counters["working_set_bytes"], 0)
        self.assertGreaterEqual(counters["page_fault_count"], 0)
        self.assertGreaterEqual(counters["read_transfer_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
