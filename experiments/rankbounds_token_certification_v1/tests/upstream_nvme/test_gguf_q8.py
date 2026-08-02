from __future__ import annotations

from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from rankbounds_nvme.gguf import (
    GGMLType,
    GGUFArray,
    GGUFFormatError,
    GGUFValueType,
    ROUTED_INVENTORY_FIELDS,
    T01_INVENTORY_FIELDS,
    discover_routed_expert_tensors,
    read_gguf,
    routed_inventory_rows,
    t01_tensor_inventory_rows,
)
from rankbounds_nvme.q8_store import Q8_0_DTYPE, Q8Store


_ALIGNMENT = 32
_HIDDEN = 64
_EXPERT_SIZE = 32
_EXPERTS = 2
_SCALE_BITS = (0x3400, 0x3800, 0x3C00, 0x4000)
_PROJECTIONS = ("gate", "up", "down")


def _string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _metadata(key: str, value_type: GGUFValueType, value: object) -> bytes:
    encoded = bytearray(_string(key))
    encoded += struct.pack("<I", int(value_type))
    if value_type == GGUFValueType.STRING:
        encoded += _string(str(value))
    elif value_type == GGUFValueType.UINT32:
        encoded += struct.pack("<I", int(value))
    elif value_type == GGUFValueType.ARRAY:
        element_type, values = value
        encoded += struct.pack("<IQ", int(element_type), len(values))
        if element_type != GGUFValueType.STRING:
            raise AssertionError("test writer only needs string arrays")
        for item in values:
            encoded += _string(str(item))
    else:
        raise AssertionError(f"unsupported test metadata type {value_type}")
    return bytes(encoded)


def _block_values(
    projection_index: int, expert: int, row: int, block: int
) -> tuple[int, np.ndarray]:
    scale_bits = _SCALE_BITS[
        (projection_index + expert + row + block) % len(_SCALE_BITS)
    ]
    codes = np.asarray(
        [
            ((projection_index * 17 + expert * 11 + row * 3 + block * 5 + i)
             % 63)
            - 31
            for i in range(32)
        ],
        dtype=np.int8,
    )
    return scale_bits, codes


def _tensor_payload(
    projection_index: int, dimensions: tuple[int, int, int]
) -> bytes:
    input_size, output_size, experts = dimensions
    blocks_per_row = input_size // 32
    result = bytearray()
    for expert in range(experts):
        for row in range(output_size):
            for block in range(blocks_per_row):
                scale_bits, codes = _block_values(
                    projection_index, expert, row, block
                )
                result += struct.pack("<H", scale_bits)
                result += codes.tobytes()
    return bytes(result)


def _write_test_gguf(path: Path, *, version: int = 3) -> None:
    metadata = [
        _metadata(
            "general.architecture", GGUFValueType.STRING, "testmoe"
        ),
        _metadata("general.alignment", GGUFValueType.UINT32, _ALIGNMENT),
        _metadata("testmoe.block_count", GGUFValueType.UINT32, 1),
        _metadata(
            "testmoe.embedding_length", GGUFValueType.UINT32, _HIDDEN
        ),
        _metadata(
            "testmoe.expert_count", GGUFValueType.UINT32, _EXPERTS
        ),
        _metadata(
            "testmoe.expert_feed_forward_length",
            GGUFValueType.UINT32,
            _EXPERT_SIZE,
        ),
        _metadata(
            "general.tags",
            GGUFValueType.ARRAY,
            (GGUFValueType.STRING, ("one", "two", "three")),
        ),
    ]
    tensor_defs = []
    relative_offset = 0
    for projection_index, projection in enumerate(_PROJECTIONS):
        dimensions = (
            (_HIDDEN, _EXPERT_SIZE, _EXPERTS)
            if projection in ("gate", "up")
            else (_EXPERT_SIZE, _HIDDEN, _EXPERTS)
        )
        payload = _tensor_payload(projection_index, dimensions)
        tensor_defs.append(
            (
                f"blk.0.ffn_{projection}_exps.weight",
                dimensions,
                relative_offset,
                payload,
            )
        )
        relative_offset += len(payload)
        assert relative_offset % _ALIGNMENT == 0

    header = bytearray(b"GGUF")
    header += struct.pack("<IQQ", version, len(tensor_defs), len(metadata))
    for item in metadata:
        header += item
    for name, dimensions, offset, _payload in tensor_defs:
        header += _string(name)
        header += struct.pack("<I", len(dimensions))
        header += struct.pack("<" + "Q" * len(dimensions), *dimensions)
        header += struct.pack("<IQ", int(GGMLType.Q8_0), offset)
    header += b"\x00" * (-len(header) % _ALIGNMENT)
    with path.open("wb") as file_obj:
        file_obj.write(header)
        for _name, _dimensions, _offset, payload in tensor_defs:
            file_obj.write(payload)


class GGUFQ8Tests(unittest.TestCase):
    def test_parse_v2_v3_discovery_and_inventory(self) -> None:
        for version in (2, 3):
            with self.subTest(version=version), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / f"tiny-v{version}.gguf"
                _write_test_gguf(path, version=version)
                gguf = read_gguf(path)

                self.assertEqual(gguf.version, version)
                self.assertEqual(gguf.tensor_count, 3)
                self.assertEqual(gguf.data_offset % _ALIGNMENT, 0)
                self.assertEqual(gguf.metadata["general.architecture"], "testmoe")
                tags = gguf.metadata["general.tags"]
                self.assertIsInstance(tags, GGUFArray)
                self.assertEqual(tags.values, ("one", "two", "three"))

                routed = discover_routed_expert_tensors(gguf)
                self.assertEqual(
                    [(item.layer, item.projection) for item in routed],
                    [(0, "gate"), (0, "up"), (0, "down")],
                )
                self.assertEqual(routed[0].input_size, _HIDDEN)
                self.assertEqual(routed[0].output_size, _EXPERT_SIZE)
                self.assertEqual(routed[2].input_size, _EXPERT_SIZE)
                self.assertEqual(routed[2].output_size, _HIDDEN)

                rows = list(routed_inventory_rows(gguf, routed))
                self.assertEqual(len(rows), 3)
                self.assertEqual(tuple(rows[0]), ROUTED_INVENTORY_FIELDS)
                self.assertEqual(rows[0]["ggml_type"], "Q8_0")
                self.assertEqual(rows[0]["bits_per_weight"], 8.5)
                self.assertEqual(rows[0]["row_encoded_bytes"], 68)
                self.assertEqual(rows[0]["expert_encoded_bytes"], 2176)
                self.assertEqual(rows[0]["tensor_encoded_bytes"], 4352)

                t01_rows = list(t01_tensor_inventory_rows(gguf, routed))
                self.assertEqual(len(t01_rows), 3 * _EXPERTS)
                self.assertEqual(tuple(t01_rows[0]), T01_INVENTORY_FIELDS)
                self.assertEqual(t01_rows[0]["expert"], 0)
                self.assertEqual(t01_rows[1]["expert"], 1)
                self.assertEqual(t01_rows[0]["output_dim"], _EXPERT_SIZE)
                self.assertEqual(t01_rows[0]["input_dim"], _HIDDEN)
                self.assertEqual(t01_rows[0]["encoded_bytes"], 2176)
                self.assertEqual(
                    t01_rows[1]["file_offset"],
                    t01_rows[0]["file_offset"] + 2176,
                )

    def test_large_metadata_array_is_safely_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.gguf"
            _write_test_gguf(path)
            gguf = read_gguf(path, max_materialized_array_elements=1)
            tags = gguf.metadata["general.tags"]
            self.assertIsInstance(tags, GGUFArray)
            self.assertEqual(tags.length, 3)
            self.assertIsNone(tags.values)
            self.assertEqual(gguf.tensor_count, 3)

    def test_source_bits_codes_and_dequantization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.gguf"
            _write_test_gguf(path)
            store = Q8Store(path)
            self.assertEqual(Q8_0_DTYPE.itemsize, 34)

            with store.expert(
                "blk.0.ffn_gate_exps.weight", expert_id=1
            ) as expert:
                self.assertEqual(expert.raw_blocks.shape, (_EXPERT_SIZE, 2))
                self.assertFalse(expert.raw_blocks.flags.writeable)
                for row in (0, 7):
                    for block in (0, 1):
                        expected_bits, expected_codes = _block_values(
                            0, 1, row, block
                        )
                        self.assertEqual(
                            int(expert.scale_bits[row, block]), expected_bits
                        )
                        np.testing.assert_array_equal(
                            expert.codes[row, block], expected_codes
                        )

                actual = expert.dequantize_rows(0, 2, dtype=np.float64)
                expected_rows = []
                for row in range(2):
                    expected_row = []
                    for block in range(2):
                        bits, codes = _block_values(0, 1, row, block)
                        scale = np.asarray(
                            [bits], dtype="<u2"
                        ).view("<f2")[0]
                        expected_row.extend(
                            codes.astype(np.float64) * float(scale)
                        )
                    expected_rows.append(expected_row)
                np.testing.assert_array_equal(
                    actual, np.asarray(expected_rows, dtype=np.float64)
                )

            down = store.routed_tensor(0, "down")
            self.assertEqual(down.input_size, _EXPERT_SIZE)
            self.assertEqual(down.output_size, _HIDDEN)
            self.assertEqual(
                down.expert_absolute_offset(1),
                down.tensor.absolute_offset + down.expert_nbytes,
            )

            metadata = store.tensor_metadata(0, 1, "gate")
            self.assertEqual(metadata["logical_shape"], (_EXPERT_SIZE, _HIDDEN))
            scale_bits, codes = store.raw_codes_and_scales(0, 1, "gate")
            self.assertEqual(scale_bits.dtype, np.dtype("<u2"))
            self.assertEqual(codes.dtype, np.dtype("i1"))
            source = store.dequantized_matrix(0, 1, "gate", np.float64)
            base, residual = store.base_and_residual(
                0, 1, "gate", "high2_centered"
            )
            np.testing.assert_array_equal(base + residual, source)

    def test_rejects_unsupported_version_and_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.gguf"
            _write_test_gguf(path)
            contents = bytearray(path.read_bytes())

            unsupported = Path(tmp) / "unsupported.gguf"
            bad_version = bytearray(contents)
            bad_version[4:8] = struct.pack("<I", 1)
            unsupported.write_bytes(bad_version)
            with self.assertRaises(GGUFFormatError):
                read_gguf(unsupported)

            truncated = Path(tmp) / "truncated.gguf"
            truncated.write_bytes(contents[:-10])
            with self.assertRaises(GGUFFormatError):
                read_gguf(truncated)


if __name__ == "__main__":
    unittest.main()
