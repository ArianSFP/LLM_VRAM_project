"""Streaming full-vocabulary folded-row tree and conservative runtime pilot.

The tree is built over every folded output row

    g_j = output.weight[j] * output_norm.weight

without materialising the full ``[248320, 2048]`` matrix.  Source Q8_0 rows
are read one 256-row leaf at a time.  Every node stores one actual member row
as its centre plus 64 outward block-L2 radii for 32-coordinate blocks.
Parents are combined from already-contained children with an outward
triangle-inequality construction.

Runtime bounds use the contained high2-centred ``h0`` state built by
``dual_pilot.build_token_states``.  The unknown final-down residual update is
bounded blockwise from stored, checksummed per-expert residual Frobenius
metadata.  Candidate residual terms use authenticated stored ``T_candidate``
records when available.  Unresolved leaves are refined to exact folded rows
with the same conservative residual tail.  No direct-D survivor row is
created by this module, and an unresolved competitor always yields an
incomplete result rather than a certificate.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import struct
import sys
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from dual_database import PAGE_BYTES as DUAL_PAGE_BYTES, read_dual_row
from dual_pilot import (
    CODEC,
    TokenState,
    _token_key,
    build_token_states,
    load_top129,
)
from dual_reference import (
    IntervalVector,
    MIN_SUBNORMAL,
    adjacent_rounding_radius,
    gamma as fp_gamma,
)
from folded_head import (
    FINAL_LAYER,
    MODEL_SHA256,
    RESIDUAL_WIDTH,
    VOCABULARY_ROWS,
    _source_api,
    _validate_model_verification,
    load_allowed_train_validation,
    output_bias_tensor_names,
    sha256_file,
)
from pair_difference import (
    bilinear_dot_interval,
    scalar_interval_sum,
)


SCHEMA = "rankbounds-signed-dual-full-vocabulary-g-tree-pilot-v1"
TREE_SCHEMA = "rankbounds-immutable-streaming-g-tree-v1"
RESIDUAL_SCHEMA = "rankbounds-final-down-residual-frobenius-v1"
BLOCK_SIZE = 32
LEAF_SIZE = 256
BLOCK_COUNT = RESIDUAL_WIDTH // BLOCK_SIZE
PAGE_BYTES = 4096
NODE_MAGIC = b"GTNODE1\n"
RESIDUAL_MAGIC = b"GTFROB1\n"
TREE_MANIFEST_NAME = "tree_manifest.json"
NODE_FILE_NAME = "vocabulary_tree_nodes.bin"
RESIDUAL_MANIFEST_NAME = "residual_frobenius_manifest.json"
RESIDUAL_FILE_NAME = "residual_frobenius.bin"
INCOMPLETE_GRADE = "grade_b_contained_full_vocab_search_incomplete"
COMPLETE_GRADE = "grade_b2_contained_full_vocab_elimination"
TIE_CONVENTION = (
    "strict candidate lower > competitor upper; overlap, including an exact "
    "tie, survives; nominal argmax construction uses lowest token ID"
)


class TreePilotError(RuntimeError):
    """Base class for fail-closed pilot errors."""


class ImmutableDatabaseConflict(TreePilotError):
    """An existing immutable database differs from the requested contract."""


class RecordChecksumError(TreePilotError):
    """A page-aligned database record failed authentication."""


@dataclass(frozen=True)
class TreeNodeRecord:
    node_id: int
    level: int
    depth: int
    token_start: int
    token_stop: int
    center_token_id: int
    left_child: int | None
    right_child: int | None
    center: np.ndarray
    block_radii: np.ndarray
    record_offset: int = 0
    record_bytes: int = 0
    record_checksum_sha256: str = ""
    header_page_sha256: str = ""
    center_sha256: str = ""
    block_radii_sha256: str = ""

    @property
    def token_count(self) -> int:
        return self.token_stop - self.token_start

    @property
    def is_leaf(self) -> bool:
        return self.left_child is None and self.right_child is None


@dataclass(frozen=True)
class ResidualFrobeniusRecord:
    expert_id: int
    source_expert_sha256: str
    reconstruction_equal: bool
    block_frobenius_upper: np.ndarray
    record_index: int
    record_offset: int
    record_bytes: int
    record_checksum_sha256: str
    header_page_sha256: str
    payload_sha256: str


@dataclass(frozen=True)
class RuntimeToken:
    token_key: str
    split: str
    sequence_id: str
    token_position: int
    candidate_id: int
    h0: IntervalVector
    h0_block_abs_upper: np.ndarray
    residual_tail_blocks: np.ndarray
    candidate_interval_center: float
    candidate_interval_radius: float
    candidate_lower: float
    candidate_t_records: int
    candidate_t_missing: int
    candidate_t_pages_4k: int
    residual_metadata_records: int
    residual_metadata_pages_4k: int
    output_candidate_pages_4k: int
    route_signature: str
    candidate_nominal_score: float = 0.0
    candidate_nominal_contained: bool = True
    direct_residual_tail_contained: bool = True


@dataclass
class MutableSearchResult:
    visited_nodes: int = 0
    nodes_eliminated: int = 0
    tokens_eliminated_by_nodes: int = 0
    leaves_refined: int = 0
    exact_rows_refined: int = 0
    tokens_eliminated_by_exact_rows: int = 0
    tree_node_pages_4k: int = 0
    output_leaf_pages_4k: int = 0
    survivor_count: int = 0
    survivors: list[dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        if self.survivors is None:
            self.survivors = []


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _aligned_size(length: int, alignment: int = PAGE_BYTES) -> int:
    if length < 0 or alignment <= 0:
        raise ValueError("invalid alignment request")
    return ((length + alignment - 1) // alignment) * alignment


def _encode_header_page(magic: bytes, header: Mapping[str, Any]) -> bytes:
    payload = _canonical_json_bytes(dict(header))
    prefix = magic + struct.pack("<I", len(payload))
    if len(prefix) + len(payload) > PAGE_BYTES:
        raise ValueError("record header exceeds one 4-KiB page")
    return prefix + payload + b"\0" * (PAGE_BYTES - len(prefix) - len(payload))


def _decode_header_page(page: bytes, magic: bytes) -> dict[str, Any]:
    if len(page) != PAGE_BYTES or not page.startswith(magic):
        raise RecordChecksumError("record header magic/page size differs")
    offset = len(magic)
    payload_length = struct.unpack("<I", page[offset : offset + 4])[0]
    start = offset + 4
    stop = start + payload_length
    if stop > PAGE_BYTES or any(page[stop:]):
        raise RecordChecksumError("record header padding/length is invalid")
    value = json.loads(page[start:stop].decode("utf-8"))
    if not isinstance(value, dict):
        raise RecordChecksumError("record header is not a JSON object")
    return value


def _immutable_vector(value: np.ndarray, *, length: int, name: str) -> np.ndarray:
    result = np.array(value, dtype=np.float64, copy=True)
    if result.shape != (length,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} is not finite float64[{length}]")
    result.flags.writeable = False
    return result


def _outward_add_nonnegative(*terms: np.ndarray) -> np.ndarray:
    if not terms:
        raise ValueError("nonnegative addition needs at least one term")
    result = np.zeros_like(np.asarray(terms[0], dtype=np.float64))
    for term in terms:
        value = np.asarray(term, dtype=np.float64)
        if (
            value.shape != result.shape
            or np.any(value < 0.0)
            or not np.all(np.isfinite(value))
        ):
            raise ValueError("nonnegative terms differ or are invalid")
        exact_zero = (result == 0.0) & (value == 0.0)
        result = np.nextafter(result + value, np.inf)
        result = np.where(exact_zero, 0.0, result)
    return result


def _nonnegative_sum_upper(values: np.ndarray, axis: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if np.any(array < 0.0) or not np.all(np.isfinite(array)):
        raise ValueError("expected finite nonnegative values")
    count = array.shape[axis]
    nominal = np.sum(array, axis=axis, dtype=np.float64)
    reduction = fp_gamma(max(count - 1, 0))
    upper = np.nextafter(nominal / (1.0 - reduction), np.inf)
    upper = np.nextafter(upper + count * MIN_SUBNORMAL, np.inf)
    return np.where(np.all(array == 0.0, axis=axis), 0.0, upper)


def _nonnegative_matmul_upper(
    left: np.ndarray,
    right: np.ndarray,
) -> np.ndarray:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if (
        a.ndim != 2
        or b.ndim != 2
        or a.shape[1] != b.shape[0]
        or np.any(a < 0.0)
        or np.any(b < 0.0)
        or not np.all(np.isfinite(a))
        or not np.all(np.isfinite(b))
    ):
        raise ValueError("invalid nonnegative matrix product")
    nominal = np.asarray(a @ b, dtype=np.float64)
    factor = fp_gamma(2 * a.shape[1] + 1)
    upper = np.nextafter(nominal / (1.0 - factor), np.inf)
    upper = np.nextafter(
        upper + (2 * a.shape[1] + 1) * MIN_SUBNORMAL,
        np.inf,
    )
    # Retaining the tiny underflow allowance for exact-zero dots is harmless
    # and avoids a second integer matrix product solely to recover zeros.
    return upper


def _l2_upper_last_axis(values: np.ndarray) -> np.ndarray:
    """Outward Euclidean norm along the last axis of a finite array."""

    array = np.asarray(values, dtype=np.float64)
    if array.ndim < 1 or not np.all(np.isfinite(array)):
        raise ValueError("L2 input must be finite and non-scalar")
    absolute = np.abs(array)
    scale = np.max(absolute, axis=-1)
    result = np.zeros(scale.shape, dtype=np.float64)
    nonzero = scale > 0.0
    if np.any(nonzero):
        normalized = np.nextafter(
            absolute[nonzero] / scale[nonzero, None],
            np.inf,
        )
        normalized = np.where(
            absolute[nonzero] == 0.0,
            0.0,
            normalized,
        )
        squares = np.nextafter(normalized * normalized, np.inf)
        squares = np.where(normalized == 0.0, 0.0, squares)
        summed = _nonnegative_sum_upper(squares, axis=-1)
        norm = np.nextafter(np.sqrt(summed), np.inf)
        result[nonzero] = np.nextafter(scale[nonzero] * norm, np.inf)
    return result


def _subtraction_abs_upper(
    left: np.ndarray,
    right: np.ndarray,
) -> np.ndarray:
    a, b = np.broadcast_arrays(
        np.asarray(left, dtype=np.float64),
        np.asarray(right, dtype=np.float64),
    )
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("invalid exact-binary subtraction")
    center = np.asarray(a - b, dtype=np.float64)
    radius = adjacent_rounding_radius(center)
    radius = np.where(a == b, 0.0, radius)
    upper = np.nextafter(np.abs(center) + radius, np.inf)
    return np.where(a == b, 0.0, upper)


def _block_norms_upper(
    vectors: np.ndarray,
    block_size: int,
) -> np.ndarray:
    array = np.asarray(vectors, dtype=np.float64)
    if array.ndim == 1:
        array = array[np.newaxis, :]
        squeeze = True
    elif array.ndim == 2:
        squeeze = False
    else:
        raise ValueError("block norms require one or two dimensions")
    if block_size <= 0 or array.shape[1] % block_size:
        raise ValueError("invalid block partition")
    reshaped = array.reshape(
        array.shape[0],
        array.shape[1] // block_size,
        block_size,
    )
    result = _l2_upper_last_axis(reshaped)
    return result[0] if squeeze else result


def _leaf_block_radii(
    folded_rows: np.ndarray,
    center: np.ndarray,
    block_size: int,
) -> np.ndarray:
    rows = np.asarray(folded_rows, dtype=np.float64)
    centre = np.asarray(center, dtype=np.float64)
    if (
        rows.ndim != 2
        or rows.shape[1:] != centre.shape
        or rows.shape[0] == 0
        or not np.all(np.isfinite(rows))
    ):
        raise ValueError("invalid leaf rows/center")
    coordinate_upper = _subtraction_abs_upper(rows, centre[np.newaxis, :])
    row_radii = _block_norms_upper(coordinate_upper, block_size)
    required = np.max(row_radii, axis=0)
    return np.where(
        required == 0.0,
        0.0,
        np.nextafter(required, np.inf),
    )


def _combine_parent(
    left: TreeNodeRecord,
    right: TreeNodeRecord,
    *,
    node_id: int,
    block_size: int,
) -> TreeNodeRecord:
    if left.token_stop != right.token_start:
        raise ValueError("tree children are not contiguous")
    if left.center.shape != right.center.shape:
        raise ValueError("tree child dimensions differ")
    distance = _block_norms_upper(
        _subtraction_abs_upper(right.center, left.center),
        block_size,
    )
    right_about_left = _outward_add_nonnegative(
        right.block_radii,
        distance,
    )
    radii = np.maximum(left.block_radii, right_about_left)
    radii = np.where(radii == 0.0, 0.0, np.nextafter(radii, np.inf))
    return TreeNodeRecord(
        node_id=node_id,
        level=max(left.level, right.level) + 1,
        depth=-1,
        token_start=left.token_start,
        token_stop=right.token_stop,
        center_token_id=left.center_token_id,
        left_child=left.node_id,
        right_child=right.node_id,
        center=_immutable_vector(
            left.center,
            length=left.center.size,
            name="parent center",
        ),
        block_radii=_immutable_vector(
            radii,
            length=radii.size,
            name="parent block radii",
        ),
    )


def _assign_depths(
    nodes: Sequence[TreeNodeRecord],
    root_id: int,
) -> list[TreeNodeRecord]:
    result = list(nodes)
    stack = [(int(root_id), 0)]
    seen: set[int] = set()
    while stack:
        node_id, depth = stack.pop()
        if node_id in seen:
            raise ValueError("tree node is reachable more than once")
        seen.add(node_id)
        node = result[node_id]
        result[node_id] = replace(node, depth=depth)
        if node.is_leaf:
            continue
        assert node.left_child is not None and node.right_child is not None
        stack.append((node.right_child, depth + 1))
        stack.append((node.left_child, depth + 1))
    if len(seen) != len(result):
        raise ValueError("tree contains unreachable nodes")
    return result


def _node_layout(dimension: int, block_count: int) -> dict[str, int]:
    center_bytes = dimension * 8
    radius_bytes = block_count * 8
    center_offset = PAGE_BYTES
    radius_offset = center_offset + _aligned_size(center_bytes)
    record_bytes = radius_offset + _aligned_size(radius_bytes)
    return {
        "center_offset": center_offset,
        "center_bytes": center_bytes,
        "radius_offset": radius_offset,
        "radius_bytes": radius_bytes,
        "record_bytes": record_bytes,
        "pages_4k": record_bytes // PAGE_BYTES,
    }


def _node_core_header(
    node: TreeNodeRecord,
    *,
    dimension: int,
    block_size: int,
    layout: Mapping[str, int],
    center_bytes: bytes,
    radius_bytes: bytes,
) -> dict[str, Any]:
    return {
        "schema": TREE_SCHEMA,
        "node_id": node.node_id,
        "level": node.level,
        "depth": node.depth,
        "token_start": node.token_start,
        "token_stop": node.token_stop,
        "token_count": node.token_count,
        "center_token_id": node.center_token_id,
        "left_child": node.left_child,
        "right_child": node.right_child,
        "is_leaf": node.is_leaf,
        "dimension": dimension,
        "block_size": block_size,
        "block_count": dimension // block_size,
        "dtype": "<f8",
        **dict(layout),
        "center_sha256": _sha256_bytes(center_bytes),
        "block_radii_sha256": _sha256_bytes(radius_bytes),
        "maximum_block_radius": float(np.max(node.block_radii)),
        "containment_contract": (
            "leaf=max outward block-L2 exact-row delta; "
            "parent=max(left_radius,right_radius+outward_center_distance)"
        ),
    }


def _write_json_atomic(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return sha256_file(path)


def _write_csv_atomic(
    path: Path,
    rows: Iterable[Mapping[str, Any]],
    *,
    fieldnames: Sequence[str] | None = None,
) -> str:
    materialized = list(rows)
    fields = (
        list(fieldnames)
        if fieldnames is not None
        else list(materialized[0]) if materialized else []
    )
    if not fields:
        raise ValueError(f"CSV {path.name} has no declared fields")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fields,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(materialized)
    os.replace(temporary, path)
    return sha256_file(path)


class TreeStore:
    """Authenticated read-only view of an immutable page-aligned tree."""

    def __init__(
        self,
        root: Path,
        manifest: Mapping[str, Any],
        *,
        verify_file_hash: bool = True,
    ) -> None:
        self.root = Path(root).resolve()
        self.manifest = dict(manifest)
        self.nodes_path = self.root / NODE_FILE_NAME
        if self.manifest.get("schema") != TREE_SCHEMA:
            raise ValueError("tree manifest schema differs")
        self.dimension = int(self.manifest["dimension"])
        self.block_size = int(self.manifest["block_size"])
        self.block_count = int(self.manifest["block_count"])
        self.leaf_size = int(self.manifest["leaf_size"])
        self.row_count = int(self.manifest["row_count"])
        self.root_id = int(self.manifest["root_node_id"])
        self.layout = {
            key: int(self.manifest["node_layout"][key])
            for key in (
                "center_offset",
                "center_bytes",
                "radius_offset",
                "radius_bytes",
                "record_bytes",
                "pages_4k",
            )
        }
        entries = self.manifest.get("nodes")
        if not isinstance(entries, list):
            raise ValueError("tree manifest node index is absent")
        self.index = {int(row["node_id"]): dict(row) for row in entries}
        if len(self.index) != len(entries):
            raise ValueError("tree manifest has duplicate node IDs")
        expected_size = len(entries) * self.layout["record_bytes"]
        if (
            not self.nodes_path.is_file()
            or self.nodes_path.stat().st_size != expected_size
        ):
            raise ValueError("tree node file size differs from manifest")
        if verify_file_hash and sha256_file(self.nodes_path) != str(
            self.manifest["nodes_file_sha256"]
        ):
            raise RecordChecksumError("tree node file SHA-256 differs")
        self._validate_structure()

    @classmethod
    def open(
        cls,
        root: Path,
        *,
        verify_file_hash: bool = True,
    ) -> "TreeStore":
        directory = Path(root).resolve()
        manifest_path = directory / TREE_MANIFEST_NAME
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return cls(directory, manifest, verify_file_hash=verify_file_hash)

    @property
    def node_count(self) -> int:
        return len(self.index)

    @property
    def leaf_count(self) -> int:
        return sum(bool(row["is_leaf"]) for row in self.index.values())

    def _validate_structure(self) -> None:
        if (
            self.dimension <= 0
            or self.block_size <= 0
            or self.dimension % self.block_size
            or self.block_count != self.dimension // self.block_size
            or self.row_count <= 0
            or self.leaf_size <= 0
        ):
            raise ValueError("tree geometry is invalid")
        if set(self.index) != set(range(len(self.index))):
            raise ValueError("tree node IDs are not dense")
        if self.root_id not in self.index:
            raise ValueError("tree root ID is absent")
        seen: set[int] = set()
        stack = [(self.root_id, 0)]
        leaves: list[tuple[int, int]] = []
        while stack:
            node_id, depth = stack.pop()
            if node_id in seen:
                raise ValueError("tree node is multiply reachable")
            seen.add(node_id)
            row = self.index[node_id]
            start = int(row["token_start"])
            stop = int(row["token_stop"])
            if (
                int(row["depth"]) != depth
                or not 0 <= start < stop <= self.row_count
                or int(row["token_count"]) != stop - start
                or int(row["center_token_id"]) != start
            ):
                raise ValueError("tree node range/depth metadata differs")
            left = row["left_child"]
            right = row["right_child"]
            is_leaf = bool(row["is_leaf"])
            if is_leaf:
                if left is not None or right is not None:
                    raise ValueError("leaf declares a child")
                if stop - start > self.leaf_size:
                    raise ValueError("tree leaf exceeds leaf_size")
                leaves.append((start, stop))
            else:
                if left is None or right is None:
                    raise ValueError("internal node lacks two children")
                left_row = self.index[int(left)]
                right_row = self.index[int(right)]
                if (
                    int(left_row["token_start"]) != start
                    or int(left_row["token_stop"])
                    != int(right_row["token_start"])
                    or int(right_row["token_stop"]) != stop
                ):
                    raise ValueError("children do not exactly partition parent")
                stack.append((int(right), depth + 1))
                stack.append((int(left), depth + 1))
        if len(seen) != len(self.index):
            raise ValueError("tree contains unreachable node records")
        if sorted(leaves) != [
            (start, min(start + self.leaf_size, self.row_count))
            for start in range(0, self.row_count, self.leaf_size)
        ]:
            raise ValueError("tree leaves do not exactly cover vocabulary")

    def read_node(
        self,
        node_id: int,
        *,
        stream: Any | None = None,
    ) -> TreeNodeRecord:
        identifier = int(node_id)
        if identifier not in self.index:
            raise IndexError("tree node ID is absent")
        close_stream = stream is None
        source = (
            self.nodes_path.open("rb", buffering=0)
            if stream is None
            else stream
        )
        try:
            offset = identifier * self.layout["record_bytes"]
            source.seek(offset)
            header_page = source.read(PAGE_BYTES)
            header = _decode_header_page(header_page, NODE_MAGIC)
            source.seek(offset + self.layout["center_offset"])
            center_bytes = source.read(self.layout["center_bytes"])
            source.seek(offset + self.layout["radius_offset"])
            radius_bytes = source.read(self.layout["radius_bytes"])
        finally:
            if close_stream:
                source.close()
        if (
            len(center_bytes) != self.layout["center_bytes"]
            or len(radius_bytes) != self.layout["radius_bytes"]
            or _sha256_bytes(center_bytes) != header.get("center_sha256")
            or _sha256_bytes(radius_bytes)
            != header.get("block_radii_sha256")
        ):
            raise RecordChecksumError("tree node payload checksum differs")
        checksum_header = dict(header)
        recorded_checksum = checksum_header.pop(
            "record_checksum_sha256",
            None,
        )
        expected_checksum = _sha256_bytes(
            _canonical_json_bytes(checksum_header)
            + center_bytes
            + radius_bytes
        )
        if recorded_checksum != expected_checksum:
            raise RecordChecksumError("tree node record checksum differs")
        indexed = self.index[identifier]
        for key in (
            "node_id",
            "level",
            "depth",
            "token_start",
            "token_stop",
            "token_count",
            "center_token_id",
            "left_child",
            "right_child",
            "is_leaf",
            "record_checksum_sha256",
            "header_page_sha256",
            "center_sha256",
            "block_radii_sha256",
            "maximum_block_radius",
        ):
            observed = (
                _sha256_bytes(header_page)
                if key == "header_page_sha256"
                else header.get(key)
            )
            if observed != indexed.get(key):
                raise RecordChecksumError(
                    f"tree index/header field {key} differs"
                )
        center = np.frombuffer(center_bytes, dtype="<f8").copy()
        radii = np.frombuffer(radius_bytes, dtype="<f8").copy()
        if (
            center.shape != (self.dimension,)
            or radii.shape != (self.block_count,)
            or not np.all(np.isfinite(center))
            or not np.all(np.isfinite(radii))
            or np.any(radii < 0.0)
        ):
            raise RecordChecksumError("tree node payload values are invalid")
        center.flags.writeable = False
        radii.flags.writeable = False
        return TreeNodeRecord(
            node_id=identifier,
            level=int(header["level"]),
            depth=int(header["depth"]),
            token_start=int(header["token_start"]),
            token_stop=int(header["token_stop"]),
            center_token_id=int(header["center_token_id"]),
            left_child=(
                None
                if header["left_child"] is None
                else int(header["left_child"])
            ),
            right_child=(
                None
                if header["right_child"] is None
                else int(header["right_child"])
            ),
            center=center,
            block_radii=radii,
            record_offset=identifier * self.layout["record_bytes"],
            record_bytes=self.layout["record_bytes"],
            record_checksum_sha256=str(recorded_checksum),
            header_page_sha256=_sha256_bytes(header_page),
            center_sha256=str(header["center_sha256"]),
            block_radii_sha256=str(header["block_radii_sha256"]),
        )

    def validate_parent_containment(self) -> None:
        """Recompute every parent radius from authenticated child records."""

        with self.nodes_path.open("rb", buffering=0) as stream:
            for node_id in range(self.node_count):
                indexed = self.index[node_id]
                if bool(indexed["is_leaf"]):
                    continue
                parent = self.read_node(node_id, stream=stream)
                assert parent.left_child is not None
                assert parent.right_child is not None
                left = self.read_node(parent.left_child, stream=stream)
                right = self.read_node(parent.right_child, stream=stream)
                required = _combine_parent(
                    left,
                    right,
                    node_id=parent.node_id,
                    block_size=self.block_size,
                ).block_radii
                if np.any(parent.block_radii < required):
                    raise ValueError(
                        f"parent node {node_id} radius is insufficient"
                    )


def build_tree_database(
    root: Path,
    *,
    row_reader: Callable[[int, int], np.ndarray],
    row_count: int,
    dimension: int,
    gamma_weight: np.ndarray,
    block_size: int,
    leaf_size: int,
    source_metadata: Mapping[str, Any],
) -> TreeStore:
    """Build or authenticate one immutable streaming folded-row tree."""

    directory = Path(root).resolve()
    manifest_path = directory / TREE_MANIFEST_NAME
    nodes_path = directory / NODE_FILE_NAME
    norm = _immutable_vector(
        gamma_weight,
        length=dimension,
        name="RMSNorm weight",
    )
    if (
        row_count <= 0
        or dimension <= 0
        or block_size <= 0
        or dimension % block_size
        or leaf_size <= 0
    ):
        raise ValueError("invalid tree construction geometry")
    normalized_source_metadata = json.loads(
        _canonical_json_bytes(dict(source_metadata)).decode("utf-8")
    )
    requested_contract = {
        "schema": TREE_SCHEMA,
        "row_count": int(row_count),
        "dimension": int(dimension),
        "block_size": int(block_size),
        "block_count": int(dimension // block_size),
        "leaf_size": int(leaf_size),
        "gamma_float64_sha256": _sha256_bytes(
            np.asarray(norm, dtype="<f8").tobytes()
        ),
        "source_metadata": normalized_source_metadata,
    }
    if manifest_path.exists() or nodes_path.exists():
        if not manifest_path.is_file() or not nodes_path.is_file():
            raise ImmutableDatabaseConflict(
                "immutable tree database is only partially present"
            )
        store = TreeStore.open(directory, verify_file_hash=True)
        for key, value in requested_contract.items():
            if store.manifest.get(key) != value:
                raise ImmutableDatabaseConflict(
                    f"existing immutable tree differs at {key}"
                )
        store.validate_parent_containment()
        return store

    directory.mkdir(parents=True, exist_ok=True)
    nodes: list[TreeNodeRecord] = []
    leaf_ids: list[int] = []
    for start in range(0, row_count, leaf_size):
        stop = min(start + leaf_size, row_count)
        source_rows = np.asarray(row_reader(start, stop), dtype=np.float64)
        if (
            source_rows.shape != (stop - start, dimension)
            or not np.all(np.isfinite(source_rows))
        ):
            raise ValueError("streamed output rows differ from contract")
        folded = np.asarray(source_rows * norm[np.newaxis, :], dtype=np.float64)
        if not np.all(np.isfinite(folded)):
            raise ValueError("folded output rows are nonfinite")
        center = _immutable_vector(
            folded[0],
            length=dimension,
            name="leaf center",
        )
        radii = _immutable_vector(
            _leaf_block_radii(folded, center, block_size),
            length=dimension // block_size,
            name="leaf radii",
        )
        node_id = len(nodes)
        nodes.append(
            TreeNodeRecord(
                node_id=node_id,
                level=0,
                depth=-1,
                token_start=start,
                token_stop=stop,
                center_token_id=start,
                left_child=None,
                right_child=None,
                center=center,
                block_radii=radii,
            )
        )
        leaf_ids.append(node_id)
        del source_rows, folded

    current = leaf_ids
    while len(current) > 1:
        following: list[int] = []
        for index in range(0, len(current), 2):
            if index + 1 == len(current):
                following.append(current[index])
                continue
            parent = _combine_parent(
                nodes[current[index]],
                nodes[current[index + 1]],
                node_id=len(nodes),
                block_size=block_size,
            )
            nodes.append(parent)
            following.append(parent.node_id)
        current = following
    root_id = current[0]
    nodes = _assign_depths(nodes, root_id)
    layout = _node_layout(dimension, dimension // block_size)
    temporary_nodes = directory / f".{NODE_FILE_NAME}.tmp.{os.getpid()}"
    index_rows: list[dict[str, Any]] = []
    try:
        with temporary_nodes.open("xb", buffering=0) as stream:
            for node in nodes:
                center_bytes = np.asarray(
                    node.center,
                    dtype="<f8",
                ).tobytes(order="C")
                radius_bytes = np.asarray(
                    node.block_radii,
                    dtype="<f8",
                ).tobytes(order="C")
                core = _node_core_header(
                    node,
                    dimension=dimension,
                    block_size=block_size,
                    layout=layout,
                    center_bytes=center_bytes,
                    radius_bytes=radius_bytes,
                )
                checksum = _sha256_bytes(
                    _canonical_json_bytes(core)
                    + center_bytes
                    + radius_bytes
                )
                header = {
                    **core,
                    "record_checksum_sha256": checksum,
                }
                header_page = _encode_header_page(NODE_MAGIC, header)
                expected_offset = node.node_id * layout["record_bytes"]
                if stream.tell() != expected_offset:
                    raise AssertionError("node record alignment drifted")
                stream.write(header_page)
                stream.write(center_bytes)
                stream.write(
                    b"\0"
                    * (
                        _aligned_size(len(center_bytes))
                        - len(center_bytes)
                    )
                )
                stream.write(radius_bytes)
                stream.write(
                    b"\0"
                    * (
                        _aligned_size(len(radius_bytes))
                        - len(radius_bytes)
                    )
                )
                index_rows.append(
                    {
                        "node_id": node.node_id,
                        "level": node.level,
                        "depth": node.depth,
                        "token_start": node.token_start,
                        "token_stop": node.token_stop,
                        "token_count": node.token_count,
                        "center_token_id": node.center_token_id,
                        "left_child": node.left_child,
                        "right_child": node.right_child,
                        "is_leaf": node.is_leaf,
                        "record_offset": expected_offset,
                        "record_bytes": layout["record_bytes"],
                        "pages_4k": layout["pages_4k"],
                        "record_checksum_sha256": checksum,
                        "header_page_sha256": _sha256_bytes(header_page),
                        "center_sha256": core["center_sha256"],
                        "block_radii_sha256": core[
                            "block_radii_sha256"
                        ],
                        "maximum_block_radius": core[
                            "maximum_block_radius"
                        ],
                    }
                )
            stream.flush()
            os.fsync(stream.fileno())
        nodes_sha = sha256_file(temporary_nodes)
        manifest = {
            **requested_contract,
            "root_node_id": root_id,
            "node_count": len(nodes),
            "leaf_count": len(leaf_ids),
            "node_layout": layout,
            "nodes_file": NODE_FILE_NAME,
            "nodes_file_bytes": temporary_nodes.stat().st_size,
            "nodes_file_sha256": nodes_sha,
            "total_node_pages_4k": len(nodes) * layout["pages_4k"],
            "leaf_center_contract": "lowest token ID in contiguous leaf",
            "parent_center_contract": "left child center",
            "token_coverage": [0, row_count],
            "nodes": index_rows,
        }
        os.replace(temporary_nodes, nodes_path)
        if manifest_path.exists():
            raise ImmutableDatabaseConflict(
                "tree manifest appeared during immutable construction"
            )
        _write_json_atomic(manifest_path, manifest)
    finally:
        if temporary_nodes.exists():
            temporary_nodes.unlink()
    store = TreeStore.open(directory, verify_file_hash=True)
    store.validate_parent_containment()
    return store


def _residual_layout(block_count: int) -> dict[str, int]:
    payload_bytes = block_count * 8
    payload_offset = PAGE_BYTES
    record_bytes = payload_offset + _aligned_size(payload_bytes)
    return {
        "payload_offset": payload_offset,
        "payload_bytes": payload_bytes,
        "record_bytes": record_bytes,
        "pages_4k": record_bytes // PAGE_BYTES,
    }


class ResidualFrobeniusStore:
    """Authenticated read-only residual-output block metadata."""

    def __init__(
        self,
        root: Path,
        manifest: Mapping[str, Any],
        *,
        verify_file_hash: bool = True,
    ) -> None:
        self.root = Path(root).resolve()
        self.manifest = dict(manifest)
        self.path = self.root / RESIDUAL_FILE_NAME
        if self.manifest.get("schema") != RESIDUAL_SCHEMA:
            raise ValueError("residual metadata schema differs")
        self.block_size = int(self.manifest["block_size"])
        self.block_count = int(self.manifest["block_count"])
        self.layout = {
            key: int(self.manifest["record_layout"][key])
            for key in (
                "payload_offset",
                "payload_bytes",
                "record_bytes",
                "pages_4k",
            )
        }
        records = self.manifest.get("records")
        if not isinstance(records, list):
            raise ValueError("residual metadata record index is absent")
        self.index = {int(row["expert_id"]): dict(row) for row in records}
        if len(self.index) != len(records):
            raise ValueError("residual metadata expert IDs are duplicated")
        expected_size = len(records) * self.layout["record_bytes"]
        if not self.path.is_file() or self.path.stat().st_size != expected_size:
            raise ValueError("residual metadata file size differs")
        if verify_file_hash and sha256_file(self.path) != str(
            self.manifest["records_file_sha256"]
        ):
            raise RecordChecksumError(
                "residual metadata file SHA-256 differs"
            )

    @classmethod
    def open(
        cls,
        root: Path,
        *,
        verify_file_hash: bool = True,
    ) -> "ResidualFrobeniusStore":
        directory = Path(root).resolve()
        manifest = json.loads(
            (directory / RESIDUAL_MANIFEST_NAME).read_text(
                encoding="utf-8"
            )
        )
        return cls(directory, manifest, verify_file_hash=verify_file_hash)

    def read(
        self,
        expert_id: int,
        *,
        stream: Any | None = None,
    ) -> ResidualFrobeniusRecord:
        identifier = int(expert_id)
        if identifier not in self.index:
            raise KeyError(f"residual metadata lacks expert {identifier}")
        indexed = self.index[identifier]
        record_index = int(indexed["record_index"])
        offset = record_index * self.layout["record_bytes"]
        close_stream = stream is None
        source = (
            self.path.open("rb", buffering=0)
            if stream is None
            else stream
        )
        try:
            source.seek(offset)
            header_page = source.read(PAGE_BYTES)
            header = _decode_header_page(header_page, RESIDUAL_MAGIC)
            source.seek(offset + self.layout["payload_offset"])
            payload = source.read(self.layout["payload_bytes"])
        finally:
            if close_stream:
                source.close()
        if (
            len(payload) != self.layout["payload_bytes"]
            or _sha256_bytes(payload) != header.get("payload_sha256")
        ):
            raise RecordChecksumError(
                "residual Frobenius payload checksum differs"
            )
        checksum_header = dict(header)
        recorded_checksum = checksum_header.pop(
            "record_checksum_sha256",
            None,
        )
        expected_checksum = _sha256_bytes(
            _canonical_json_bytes(checksum_header) + payload
        )
        if recorded_checksum != expected_checksum:
            raise RecordChecksumError(
                "residual Frobenius record checksum differs"
            )
        for key in (
            "expert_id",
            "record_index",
            "source_expert_sha256",
            "source_reconstruction_equal",
            "record_checksum_sha256",
            "payload_sha256",
        ):
            if header.get(key) != indexed.get(key):
                raise RecordChecksumError(
                    f"residual index/header field {key} differs"
                )
        header_page_sha = _sha256_bytes(header_page)
        if header_page_sha != indexed.get("header_page_sha256"):
            raise RecordChecksumError(
                "residual header-page checksum differs"
            )
        values = np.frombuffer(payload, dtype="<f8").copy()
        if (
            values.shape != (self.block_count,)
            or np.any(values < 0.0)
            or not np.all(np.isfinite(values))
        ):
            raise RecordChecksumError(
                "residual Frobenius values are invalid"
            )
        values.flags.writeable = False
        return ResidualFrobeniusRecord(
            expert_id=identifier,
            source_expert_sha256=str(header["source_expert_sha256"]),
            reconstruction_equal=bool(
                header["source_reconstruction_equal"]
            ),
            block_frobenius_upper=values,
            record_index=record_index,
            record_offset=offset,
            record_bytes=self.layout["record_bytes"],
            record_checksum_sha256=str(recorded_checksum),
            header_page_sha256=header_page_sha,
            payload_sha256=str(header["payload_sha256"]),
        )


def build_residual_frobenius_database(
    root: Path,
    *,
    model: Any,
    expert_ids: Iterable[int],
    block_size: int,
    model_sha256: str,
) -> ResidualFrobeniusStore:
    """Build immutable selected-expert residual Frobenius metadata."""

    directory = Path(root).resolve()
    manifest_path = directory / RESIDUAL_MANIFEST_NAME
    records_path = directory / RESIDUAL_FILE_NAME
    selected = tuple(sorted(set(map(int, expert_ids))))
    if (
        not selected
        or any(not 0 <= expert < 256 for expert in selected)
        or block_size <= 0
        or RESIDUAL_WIDTH % block_size
    ):
        raise ValueError("invalid residual metadata expert/block selection")
    requested = {
        "schema": RESIDUAL_SCHEMA,
        "model_sha256": str(model_sha256).lower(),
        "layer": FINAL_LAYER,
        "projection": "down",
        "codec": CODEC,
        "matrix_shape": [RESIDUAL_WIDTH, 512],
        "block_size": block_size,
        "block_count": RESIDUAL_WIDTH // block_size,
        "selected_expert_ids": list(selected),
        "norm_contract": (
            "outward scaled Frobenius norm of each contiguous output block; "
            "||R_block x||_2 <= ||R_block||_F ||x||_2"
        ),
    }
    if manifest_path.exists() or records_path.exists():
        if not manifest_path.is_file() or not records_path.is_file():
            raise ImmutableDatabaseConflict(
                "residual metadata database is partially present"
            )
        store = ResidualFrobeniusStore.open(
            directory,
            verify_file_hash=True,
        )
        for key, value in requested.items():
            if store.manifest.get(key) != value:
                raise ImmutableDatabaseConflict(
                    f"existing residual metadata differs at {key}"
                )
        with store.path.open("rb", buffering=0) as stream:
            for expert_id in selected:
                record = store.read(expert_id, stream=stream)
                if not record.reconstruction_equal:
                    raise RecordChecksumError(
                        "stored residual source reconstruction failed"
                    )
        return store

    directory.mkdir(parents=True, exist_ok=True)
    layout = _residual_layout(RESIDUAL_WIDTH // block_size)
    temporary = directory / f".{RESIDUAL_FILE_NAME}.tmp.{os.getpid()}"
    index_rows: list[dict[str, Any]] = []
    down_tensor = model.experts.routed_tensor(FINAL_LAYER, "down")
    try:
        with temporary.open("xb", buffering=0) as stream:
            for record_index, expert_id in enumerate(selected):
                base, residual = model.experts.base_and_residual(
                    FINAL_LAYER,
                    expert_id,
                    "down",
                    CODEC,
                )
                base = np.ascontiguousarray(base, dtype=np.float64)
                residual = np.ascontiguousarray(
                    residual,
                    dtype=np.float64,
                )
                if (
                    base.shape != (RESIDUAL_WIDTH, 512)
                    or residual.shape != (RESIDUAL_WIDTH, 512)
                    or not np.all(np.isfinite(base))
                    or not np.all(np.isfinite(residual))
                ):
                    raise ValueError(
                        "final-down base/residual geometry differs"
                    )
                with model.experts.expert(down_tensor, expert_id) as view:
                    source = np.asarray(
                        view.dequantize(dtype=np.float64),
                        dtype=np.float64,
                    )
                reconstruction_equal = bool(
                    np.array_equal(base + residual, source)
                )
                if not reconstruction_equal:
                    raise RuntimeError(
                        f"expert {expert_id} base+residual reconstruction failed"
                    )
                blocks = residual.reshape(
                    RESIDUAL_WIDTH // block_size,
                    block_size * 512,
                )
                frobenius = _l2_upper_last_axis(blocks)
                payload = np.asarray(
                    frobenius,
                    dtype="<f8",
                ).tobytes(order="C")
                source_sha = model.experts.expert_sha256(
                    FINAL_LAYER,
                    expert_id,
                    "down",
                )
                core = {
                    "schema": RESIDUAL_SCHEMA,
                    "expert_id": expert_id,
                    "record_index": record_index,
                    "model_sha256": str(model_sha256).lower(),
                    "layer": FINAL_LAYER,
                    "projection": "down",
                    "codec": CODEC,
                    "matrix_shape": [RESIDUAL_WIDTH, 512],
                    "block_size": block_size,
                    "block_count": RESIDUAL_WIDTH // block_size,
                    "dtype": "<f8",
                    **layout,
                    "source_expert_sha256": source_sha,
                    "source_reconstruction_equal": reconstruction_equal,
                    "payload_sha256": _sha256_bytes(payload),
                    "arithmetic_bound": (
                        "scaled squares, gamma_(n-1) nonnegative sum, "
                        "outward sqrt and scale multiplication"
                    ),
                }
                checksum = _sha256_bytes(
                    _canonical_json_bytes(core) + payload
                )
                header = {
                    **core,
                    "record_checksum_sha256": checksum,
                }
                header_page = _encode_header_page(
                    RESIDUAL_MAGIC,
                    header,
                )
                expected_offset = record_index * layout["record_bytes"]
                if stream.tell() != expected_offset:
                    raise AssertionError(
                        "residual metadata record alignment drifted"
                    )
                stream.write(header_page)
                stream.write(payload)
                stream.write(
                    b"\0"
                    * (_aligned_size(len(payload)) - len(payload))
                )
                index_rows.append(
                    {
                        "expert_id": expert_id,
                        "record_index": record_index,
                        "record_offset": expected_offset,
                        "record_bytes": layout["record_bytes"],
                        "pages_4k": layout["pages_4k"],
                        "source_expert_sha256": source_sha,
                        "source_reconstruction_equal": (
                            reconstruction_equal
                        ),
                        "maximum_block_frobenius_upper": float(
                            np.max(frobenius)
                        ),
                        "record_checksum_sha256": checksum,
                        "header_page_sha256": _sha256_bytes(header_page),
                        "payload_sha256": core["payload_sha256"],
                    }
                )
                del base, residual, source, blocks, frobenius
            stream.flush()
            os.fsync(stream.fileno())
        records_sha = sha256_file(temporary)
        manifest = {
            **requested,
            "record_layout": layout,
            "record_count": len(index_rows),
            "records_file": RESIDUAL_FILE_NAME,
            "records_file_bytes": temporary.stat().st_size,
            "records_file_sha256": records_sha,
            "total_pages_4k": len(index_rows) * layout["pages_4k"],
            "records": index_rows,
        }
        os.replace(temporary, records_path)
        if manifest_path.exists():
            raise ImmutableDatabaseConflict(
                "residual manifest appeared during immutable construction"
            )
        _write_json_atomic(manifest_path, manifest)
    finally:
        if temporary.exists():
            temporary.unlink()
    return ResidualFrobeniusStore.open(
        directory,
        verify_file_hash=True,
    )


def _multiply_nonnegative_upper(
    left: np.ndarray | float,
    right: np.ndarray | float,
) -> np.ndarray:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if (
        np.any(a < 0.0)
        or np.any(b < 0.0)
        or not np.all(np.isfinite(a))
        or not np.all(np.isfinite(b))
    ):
        raise ValueError("nonnegative product inputs are invalid")
    product = np.nextafter(a * b, np.inf)
    return np.where((a == 0.0) | (b == 0.0), 0.0, product)


def _interval_lower(center: float, radius: float) -> float:
    if not math.isfinite(center) or not math.isfinite(radius) or radius < 0.0:
        raise ValueError("invalid scalar interval")
    lower = float(np.nextafter(center - radius, -np.inf))
    if not math.isfinite(lower):
        raise OverflowError("scalar interval lower endpoint overflowed")
    return lower


def _interval_upper(center: float, radius: float) -> float:
    if not math.isfinite(center) or not math.isfinite(radius) or radius < 0.0:
        raise ValueError("invalid scalar interval")
    upper = float(np.nextafter(center + radius, np.inf))
    if not math.isfinite(upper):
        raise OverflowError("scalar interval upper endpoint overflowed")
    return upper


def _h0_block_abs_upper(h0: IntervalVector, block_size: int) -> np.ndarray:
    if (
        h0.center.shape != h0.radius.shape
        or h0.center.ndim != 1
        or np.any(h0.radius < 0.0)
        or not np.all(np.isfinite(h0.center))
        or not np.all(np.isfinite(h0.radius))
    ):
        raise ValueError("h0 interval is invalid")
    absolute = _outward_add_nonnegative(
        np.abs(h0.center),
        h0.radius,
    )
    return _block_norms_upper(absolute, block_size)


def residual_tail_blocks(
    token: Any,
    residual_records: Mapping[int, ResidualFrobeniusRecord],
    *,
    block_size: int,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Bound the selected-expert residual update in output-space blocks."""

    selected = np.asarray(token.selected_experts, dtype=np.int64)
    routing = np.asarray(token.routing_weights, dtype=np.float64)
    x_down = np.asarray(token.x_down, dtype=np.float64)
    if (
        selected.ndim != 1
        or routing.shape != selected.shape
        or x_down.shape != (selected.size, 512)
        or not np.all(np.isfinite(routing))
        or not np.all(np.isfinite(x_down))
    ):
        raise ValueError("token route geometry differs")
    contributions: list[np.ndarray] = []
    for slot, expert_id_raw in enumerate(selected):
        expert_id = int(expert_id_raw)
        if expert_id not in residual_records:
            raise KeyError(f"residual metadata lacks expert {expert_id}")
        record = residual_records[expert_id]
        x_norm = float(_l2_upper_last_axis(x_down[slot][None, :])[0])
        output = _multiply_nonnegative_upper(
            record.block_frobenius_upper,
            x_norm,
        )
        weighted = _multiply_nonnegative_upper(
            output,
            abs(float(routing[slot])),
        )
        contributions.append(np.asarray(weighted, dtype=np.float64))
    stacked = np.stack(contributions, axis=0)
    total = _nonnegative_sum_upper(stacked, axis=0)
    if total.shape != (RESIDUAL_WIDTH // block_size,):
        raise AssertionError("residual tail block geometry drifted")
    return total, tuple(contributions)


def _row_h0_uppers(
    rows: np.ndarray,
    h0_intervals: Sequence[IntervalVector],
) -> np.ndarray:
    """Upper bounds for every exact-row/contained-h0 combination."""

    matrix = np.asarray(rows, dtype=np.float64)
    if matrix.ndim != 2 or not np.all(np.isfinite(matrix)):
        raise ValueError("folded rows are invalid")
    if not h0_intervals:
        return np.empty((matrix.shape[0], 0), dtype=np.float64)
    centers = np.stack(
        [np.asarray(item.center, dtype=np.float64) for item in h0_intervals],
        axis=0,
    )
    radii = np.stack(
        [np.asarray(item.radius, dtype=np.float64) for item in h0_intervals],
        axis=0,
    )
    if (
        centers.shape != radii.shape
        or centers.shape[1] != matrix.shape[1]
        or np.any(radii < 0.0)
        or not np.all(np.isfinite(centers))
        or not np.all(np.isfinite(radii))
    ):
        raise ValueError("h0 interval batch differs")
    nominal = np.asarray(matrix @ centers.T, dtype=np.float64)
    absolute_dot_upper = _nonnegative_matmul_upper(
        np.abs(matrix),
        np.abs(centers).T,
    )
    operations = 2 * matrix.shape[1] + 1
    arithmetic = _multiply_nonnegative_upper(
        absolute_dot_upper,
        fp_gamma(operations),
    )
    arithmetic = np.nextafter(
        arithmetic + operations * MIN_SUBNORMAL,
        np.inf,
    )
    propagated = _nonnegative_matmul_upper(
        np.abs(matrix),
        radii.T,
    )
    radius = _outward_add_nonnegative(arithmetic, propagated)
    upper = np.nextafter(nominal + radius, np.inf)
    if not np.all(np.isfinite(upper)):
        raise OverflowError("row/h0 upper bound overflowed")
    return upper


def conservative_node_uppers(
    node: TreeNodeRecord,
    runtime_tokens: Sequence[RuntimeToken],
    *,
    block_size: int,
) -> np.ndarray:
    """Upper-bound every row in ``node`` for each runtime token."""

    if not runtime_tokens:
        return np.empty(0, dtype=np.float64)
    base = _row_h0_uppers(
        node.center[np.newaxis, :],
        [item.h0 for item in runtime_tokens],
    )[0]
    h0_blocks = np.stack(
        [item.h0_block_abs_upper for item in runtime_tokens],
        axis=0,
    )
    residual_blocks = np.stack(
        [item.residual_tail_blocks for item in runtime_tokens],
        axis=0,
    )
    deviation = _nonnegative_matmul_upper(
        node.block_radii[np.newaxis, :],
        h0_blocks.T,
    )[0]
    center_norms = _block_norms_upper(node.center, block_size)
    row_norms = _outward_add_nonnegative(
        center_norms,
        node.block_radii,
    )
    residual = _nonnegative_matmul_upper(
        row_norms[np.newaxis, :],
        residual_blocks.T,
    )[0]
    upper = np.nextafter(base + deviation, np.inf)
    upper = np.nextafter(upper + residual, np.inf)
    if not np.all(np.isfinite(upper)):
        raise OverflowError("node upper bound overflowed")
    return upper


def conservative_exact_row_uppers(
    rows: np.ndarray,
    runtime_tokens: Sequence[RuntimeToken],
    *,
    block_size: int,
) -> np.ndarray:
    """Bound exact folded rows with contained h0 and the same residual tail."""

    if not runtime_tokens:
        matrix = np.asarray(rows, dtype=np.float64)
        return np.empty((matrix.shape[0], 0), dtype=np.float64)
    matrix = np.asarray(rows, dtype=np.float64)
    base = _row_h0_uppers(
        matrix,
        [item.h0 for item in runtime_tokens],
    )
    row_norms = _block_norms_upper(matrix, block_size)
    tails = np.stack(
        [item.residual_tail_blocks for item in runtime_tokens],
        axis=0,
    )
    residual = _nonnegative_matmul_upper(row_norms, tails.T)
    upper = np.nextafter(base + residual, np.inf)
    if not np.all(np.isfinite(upper)):
        raise OverflowError("exact-row upper bound overflowed")
    return upper


def _weighted_scalar_interval(
    weight: float,
    center: float,
    radius: float,
) -> tuple[float, float]:
    route = float(weight)
    if (
        not math.isfinite(route)
        or not math.isfinite(center)
        or not math.isfinite(radius)
        or radius < 0.0
    ):
        raise ValueError("weighted scalar interval inputs are invalid")
    product_center = float(route * center)
    product_rounding = (
        0.0
        if route == 0.0 or center == 0.0
        else float(
            adjacent_rounding_radius(
                np.asarray([product_center], dtype=np.float64)
            )[0]
        )
    )
    propagated = float(
        _multiply_nonnegative_upper(abs(route), radius)
    )
    product_radius = float(
        _outward_add_nonnegative(
            np.asarray([propagated]),
            np.asarray([product_rounding]),
        )[0]
    )
    return product_center, product_radius


def candidate_score_interval(
    *,
    token: Any,
    state: TokenState,
    candidate_id: int,
    candidate_folded_row: np.ndarray,
    dual_database_root: Path,
    residual_records: Mapping[int, ResidualFrobeniusRecord],
    per_slot_tail_blocks: Sequence[np.ndarray],
    block_size: int,
) -> tuple[float, float, int, int, int]:
    """Contained candidate score, preferring authenticated T records."""

    row = _immutable_vector(
        candidate_folded_row,
        length=RESIDUAL_WIDTH,
        name="candidate folded row",
    )
    folded_interval = IntervalVector(
        row,
        np.zeros_like(row),
        "exact_dyadic_q8_f32_folded_candidate",
    )
    base_center, base_radius = bilinear_dot_interval(
        folded_interval,
        state.h0,
        method="candidate_g_dot_h0_outward",
    )
    centers = [base_center]
    radii = [base_radius]
    used = 0
    missing = 0
    pages = 0
    row_block_norms = _block_norms_upper(row, block_size)
    for slot, expert_id_raw in enumerate(token.selected_experts):
        expert_id = int(expert_id_raw)
        path = (
            Path(dual_database_root)
            / f"expert_{expert_id:03d}"
            / "T"
            / f"token_{int(candidate_id):06d}.dual"
        )
        weight = float(token.routing_weights[slot])
        if path.is_file():
            stored = read_dual_row(path)
            if (
                stored.identity.kind != "T"
                or stored.identity.expert_id != expert_id
                or stored.identity.token_id != int(candidate_id)
                or stored.provenance.model_sha256 != MODEL_SHA256
                or stored.provenance.source_tensor_sha256
                != residual_records[expert_id].source_expert_sha256
                or stored.interval.center.shape != (512,)
            ):
                raise ValueError(
                    f"candidate T record identity differs: {path}"
                )
            from dual_reference import interval_dot

            dot_center, dot_radius = interval_dot(
                stored.interval,
                np.asarray(token.x_down[slot], dtype=np.float64),
            )
            product_center, product_radius = _weighted_scalar_interval(
                weight,
                dot_center,
                dot_radius,
            )
            centers.append(product_center)
            radii.append(product_radius)
            used += 1
            pages += math.ceil(path.stat().st_size / DUAL_PAGE_BYTES)
        else:
            fallback = float(
                _nonnegative_matmul_upper(
                    row_block_norms[np.newaxis, :],
                    np.asarray(
                        per_slot_tail_blocks[slot],
                        dtype=np.float64,
                    )[:, np.newaxis],
                )[0, 0]
            )
            centers.append(0.0)
            radii.append(fallback)
            missing += 1
    center, radius = scalar_interval_sum(centers, radii)
    return center, radius, used, missing, pages


def _page_ids_for_rows(
    start: int,
    stop: int,
    *,
    tensor_offset: int,
    encoded_row_bytes: int,
) -> set[int]:
    if (
        not 0 <= start < stop
        or tensor_offset < 0
        or encoded_row_bytes <= 0
    ):
        raise ValueError("invalid source-row page range")
    first_byte = tensor_offset + start * encoded_row_bytes
    stop_byte = tensor_offset + stop * encoded_row_bytes
    return set(
        range(
            first_byte // PAGE_BYTES,
            (stop_byte - 1) // PAGE_BYTES + 1,
        )
    )


def search_tree_batch(
    *,
    tree: TreeStore,
    runtime_tokens: Sequence[RuntimeToken],
    folded_row_reader: Callable[[int, int], np.ndarray],
    tensor_offset: int,
    encoded_row_bytes: int,
) -> tuple[tuple[MutableSearchResult, ...], dict[str, Any]]:
    """Shared-read conservative full-vocabulary traversal."""

    if not runtime_tokens:
        raise ValueError("runtime token set is empty")
    results = tuple(MutableSearchResult() for _ in runtime_tokens)
    physical_node_ids: set[int] = set()
    physical_output_pages: set[int] = set()
    stack: list[tuple[int, tuple[int, ...]]] = [
        (tree.root_id, tuple(range(len(runtime_tokens))))
    ]
    with tree.nodes_path.open("rb", buffering=0) as node_stream:
        while stack:
            node_id, token_indices = stack.pop()
            if not token_indices:
                continue
            node = tree.read_node(node_id, stream=node_stream)
            physical_node_ids.add(node_id)
            selected_runtime = [runtime_tokens[index] for index in token_indices]
            uppers = conservative_node_uppers(
                node,
                selected_runtime,
                block_size=tree.block_size,
            )
            unresolved: list[int] = []
            for local, token_index in enumerate(token_indices):
                runtime = runtime_tokens[token_index]
                metrics = results[token_index]
                metrics.visited_nodes += 1
                metrics.tree_node_pages_4k += tree.layout["pages_4k"]
                contains_candidate = (
                    node.token_start
                    <= runtime.candidate_id
                    < node.token_stop
                )
                if (
                    not contains_candidate
                    and runtime.candidate_lower > float(uppers[local])
                ):
                    metrics.nodes_eliminated += 1
                    metrics.tokens_eliminated_by_nodes += node.token_count
                else:
                    unresolved.append(token_index)
            if not unresolved:
                continue
            if not node.is_leaf:
                assert node.left_child is not None
                assert node.right_child is not None
                unresolved_tuple = tuple(unresolved)
                stack.append((node.right_child, unresolved_tuple))
                stack.append((node.left_child, unresolved_tuple))
                continue

            folded_rows = np.asarray(
                folded_row_reader(node.token_start, node.token_stop),
                dtype=np.float64,
            )
            if (
                folded_rows.shape
                != (node.token_count, tree.dimension)
                or not np.all(np.isfinite(folded_rows))
            ):
                raise ValueError("leaf exact folded rows differ")
            leaf_pages = _page_ids_for_rows(
                node.token_start,
                node.token_stop,
                tensor_offset=tensor_offset,
                encoded_row_bytes=encoded_row_bytes,
            )
            physical_output_pages.update(leaf_pages)
            selected_runtime = [
                runtime_tokens[index] for index in unresolved
            ]
            exact_uppers = conservative_exact_row_uppers(
                folded_rows,
                selected_runtime,
                block_size=tree.block_size,
            )
            token_ids = np.arange(
                node.token_start,
                node.token_stop,
                dtype=np.int64,
            )
            for local, token_index in enumerate(unresolved):
                runtime = runtime_tokens[token_index]
                metrics = results[token_index]
                metrics.leaves_refined += 1
                metrics.output_leaf_pages_4k += len(leaf_pages)
                candidate_mask = token_ids == runtime.candidate_id
                competitor_count = int(
                    node.token_count - np.count_nonzero(candidate_mask)
                )
                metrics.exact_rows_refined += competitor_count
                eliminated = (
                    runtime.candidate_lower > exact_uppers[:, local]
                ) & ~candidate_mask
                metrics.tokens_eliminated_by_exact_rows += int(
                    np.count_nonzero(eliminated)
                )
                survivors = (~eliminated) & (~candidate_mask)
                survivor_indices = np.flatnonzero(survivors)
                metrics.survivor_count += int(survivor_indices.size)
                if survivor_indices.size:
                    breaks = np.flatnonzero(
                        np.diff(survivor_indices) != 1
                    )
                    run_starts = np.concatenate(
                        (
                            np.asarray([0], dtype=np.int64),
                            breaks + 1,
                        )
                    )
                    run_stops = np.concatenate(
                        (
                            breaks + 1,
                            np.asarray(
                                [survivor_indices.size],
                                dtype=np.int64,
                            ),
                        )
                    )
                else:
                    run_starts = np.empty(0, dtype=np.int64)
                    run_stops = np.empty(0, dtype=np.int64)
                if survivor_indices.size:
                    encoded_ranges: list[str] = []
                    for run_start, run_stop in zip(
                        run_starts,
                        run_stops,
                        strict=True,
                    ):
                        member_indices = survivor_indices[
                            run_start:run_stop
                        ]
                        encoded_ranges.append(
                            f"{int(token_ids[member_indices[0]])}:"
                            f"{int(token_ids[member_indices[-1]] + 1)}"
                        )
                    assert metrics.survivors is not None
                    metrics.survivors.append(
                        {
                            "token_key": runtime.token_key,
                            "candidate_id": runtime.candidate_id,
                            "competitor_token_start": int(
                                token_ids[survivor_indices[0]]
                            ),
                            "competitor_token_stop_exclusive": int(
                                token_ids[survivor_indices[-1]] + 1
                            ),
                            "competitor_count": int(
                                survivor_indices.size
                            ),
                            "competitor_ranges": ";".join(
                                encoded_ranges
                            ),
                            "leaf_node_id": node.node_id,
                            "candidate_lower": runtime.candidate_lower,
                            "minimum_competitor_upper": float(
                                np.min(
                                    exact_uppers[survivor_indices, local]
                                )
                            ),
                            "maximum_competitor_upper": float(
                                np.max(
                                    exact_uppers[survivor_indices, local]
                                )
                            ),
                            "encoding": (
                                "semicolon_start:stop_exclusive_ranges"
                            ),
                            "reason": (
                                "candidate_lower_not_strictly_above_"
                                "conservative_exact_row_upper"
                            ),
                        }
                    )
    for runtime, metrics in zip(runtime_tokens, results, strict=True):
        assert metrics.survivors is not None
        accounted = (
            metrics.tokens_eliminated_by_nodes
            + metrics.tokens_eliminated_by_exact_rows
            + metrics.survivor_count
        )
        if accounted != tree.row_count - 1:
            raise RuntimeError(
                f"full-vocabulary accounting failed for {runtime.token_key}: "
                f"{accounted} != {tree.row_count - 1}"
            )
    physical = {
        "tree_node_records": len(physical_node_ids),
        "tree_node_pages_4k": (
            len(physical_node_ids) * tree.layout["pages_4k"]
        ),
        "output_weight_unique_pages_4k": len(physical_output_pages),
        "output_weight_page_ids_sha256": _sha256_bytes(
            ",".join(map(str, sorted(physical_output_pages))).encode("ascii")
        ),
    }
    return results, physical


def _validate_dual_prerequisite(
    work: Path,
    dual_run_id: str,
) -> tuple[Path, dict[str, Any]]:
    run_dir = work / "runs" / dual_run_id
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"completed dual pilot prerequisite is absent: {summary_path}"
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (
        summary.get("status") != "pass"
        or str(summary.get("model_sha256", "")).lower() != MODEL_SHA256
        or int(dict(summary.get("tokens", {})).get("total", -1)) != 96
        or int(dict(summary.get("tokens", {})).get("validation", -1)) != 32
        or bool(summary.get("new_method_test_opened", True))
    ):
        raise ValueError("dual pilot prerequisite summary differs")
    outputs = summary.get("outputs")
    if not isinstance(outputs, Mapping):
        raise ValueError("dual pilot output hash manifest is absent")
    for relative, expected in outputs.items():
        path = run_dir / str(relative)
        if not path.is_file() or sha256_file(path) != str(expected):
            raise ValueError(
                f"dual pilot output authentication failed: {relative}"
            )
    database_root = work / "databases" / dual_run_id
    if not database_root.is_dir():
        raise FileNotFoundError(database_root)
    return database_root, summary


def _validate_folded_head_prerequisite(
    work: Path,
) -> tuple[Path, dict[str, Any]]:
    run_dir = work / "runs" / "folded_head"
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    top_relative = "tables/top129_candidates.csv"
    top_path = run_dir / top_relative
    if (
        summary.get("status") != "pass"
        or dict(summary.get("algebraic_contract", {})).get("status")
        != "VALID"
        or bool(summary.get("new_method_test_opened", True))
        or not top_path.is_file()
        or sha256_file(top_path)
        != dict(summary.get("outputs", {})).get(top_relative)
    ):
        raise ValueError("folded-head algebraic/top129 prerequisite differs")
    return top_path, summary


def _validate_run_id(value: str) -> str:
    if not value or any(
        character not in "abcdefghijklmnopqrstuvwxyz0123456789_-"
        for character in value
    ):
        raise ValueError("run_id contains unsupported characters")
    return value


def _tree_node_table_rows(
    tree: TreeStore,
    *,
    run_id: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for node_id in range(tree.node_count):
        source = tree.index[node_id]
        rows.append(
            {
                "schema": SCHEMA,
                "run_id": run_id,
                "tree_schema": TREE_SCHEMA,
                "model_sha256": MODEL_SHA256,
                "node_id": node_id,
                "level": int(source["level"]),
                "depth": int(source["depth"]),
                "token_start": int(source["token_start"]),
                "token_stop_exclusive": int(source["token_stop"]),
                "token_count": int(source["token_count"]),
                "center_token_id": int(source["center_token_id"]),
                "is_leaf": bool(source["is_leaf"]),
                "left_child": source["left_child"],
                "right_child": source["right_child"],
                "block_size": tree.block_size,
                "block_count": tree.block_count,
                "record_offset": int(source["record_offset"]),
                "record_bytes": int(source["record_bytes"]),
                "pages_4k": int(source["pages_4k"]),
                "record_checksum_sha256": source[
                    "record_checksum_sha256"
                ],
                "header_page_sha256": source["header_page_sha256"],
                "center_sha256": source["center_sha256"],
                "block_radii_sha256": source[
                    "block_radii_sha256"
                ],
                "maximum_block_radius": source[
                    "maximum_block_radius"
                ],
                "immutable_database": True,
                "complete_vocabulary_coverage": True,
                "test_opened": False,
            }
        )
    return rows


def _residual_metadata_table_rows(
    store: ResidualFrobeniusStore,
    *,
    run_id: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for expert_id in sorted(store.index):
        source = store.index[expert_id]
        rows.append(
            {
                "schema": SCHEMA,
                "run_id": run_id,
                "residual_schema": RESIDUAL_SCHEMA,
                "model_sha256": MODEL_SHA256,
                "expert_id": expert_id,
                "source_expert_sha256": source[
                    "source_expert_sha256"
                ],
                "source_reconstruction_equal": source[
                    "source_reconstruction_equal"
                ],
                "block_size": store.block_size,
                "block_count": store.block_count,
                "maximum_block_frobenius_upper": source[
                    "maximum_block_frobenius_upper"
                ],
                "record_index": source["record_index"],
                "record_offset": source["record_offset"],
                "record_bytes": source["record_bytes"],
                "pages_4k": source["pages_4k"],
                "record_checksum_sha256": source[
                    "record_checksum_sha256"
                ],
                "header_page_sha256": source["header_page_sha256"],
                "payload_sha256": source["payload_sha256"],
                "immutable_database": True,
                "test_opened": False,
            }
        )
    return rows


def run_pilot(
    *,
    work_dir: Path,
    source_dir: Path,
    model_path: Path,
    run_id: str = "vocabulary_tree",
    dual_run_id: str = "dual_pilot_k8",
    block_size: int = BLOCK_SIZE,
    leaf_size: int = LEAF_SIZE,
) -> dict[str, Any]:
    """Build the genuine tree and validate 32 sealed-from-test tokens."""

    work = Path(work_dir).resolve()
    source = Path(source_dir).resolve()
    model_file = Path(model_path).resolve()
    run_name = _validate_run_id(run_id)
    dual_name = _validate_run_id(dual_run_id)
    if source == work or source in work.parents or work in source.parents:
        raise ValueError("WORK_DIR and TRACE_SOURCE_DIR are not isolated")
    if block_size != BLOCK_SIZE or leaf_size != LEAF_SIZE:
        raise ValueError("genuine pilot requires block_size=32, leaf_size=256")
    model_verification = _validate_model_verification(work, model_file)
    dual_database_root, dual_summary = _validate_dual_prerequisite(
        work,
        dual_name,
    )
    top129_path, folded_summary = _validate_folded_head_prerequisite(
        work
    )
    rankings = load_top129(top129_path)
    loaded_tokens, graph_audits = load_allowed_train_validation(source)
    tokens = tuple(token for token in loaded_tokens if token.split == "validation")
    if len(tokens) != 32 or any("_test_" in token.sequence_id for token in tokens):
        raise ValueError("validation-only token selection differs")
    candidate_ids: list[int] = []
    for token in tokens:
        key = _token_key(
            token.split,
            token.sequence_id,
            token.token_position,
        )
        candidate_ids.append(
            rankings[(key, "high2_centered_shadow")][0].token_id
        )

    run_dir = work / "runs" / run_name
    tables_dir = run_dir / "tables"
    database_root = work / "databases" / run_name
    for directory in (run_dir, tables_dir, database_root):
        directory.mkdir(parents=True, exist_ok=True)
    started_utc = datetime.now(timezone.utc)
    started = time.perf_counter()
    api = _source_api(source)
    candidate_page_ids: set[int] = set()
    candidate_t_paths: set[Path] = set()

    with api["ModelFinalHead"].open(model_file) as model:
        tensor_names = tuple(tensor.name for tensor in model.gguf.tensors)
        biases = output_bias_tensor_names(tensor_names)
        if biases:
            raise RuntimeError(f"output bias tensor(s) present: {biases}")
        output_descriptor = model.gguf.tensor("output.weight")
        norm_descriptor = model.gguf.tensor("output_norm.weight")
        if (
            output_descriptor.type_name != "Q8_0"
            or norm_descriptor.type_name != "F32"
            or tuple(output_descriptor.dimensions)
            != (RESIDUAL_WIDTH, VOCABULARY_ROWS)
        ):
            raise ValueError("exact folded-row source contract differs")
        gamma_weight = _immutable_vector(
            model.output_norm,
            length=RESIDUAL_WIDTH,
            name="output_norm.weight",
        )
        encoded_row_bytes = (RESIDUAL_WIDTH // 32) * 34
        tensor_offset = int(output_descriptor.absolute_offset)
        source_metadata = {
            "model_sha256": MODEL_SHA256,
            "output_tensor_name": "output.weight",
            "output_tensor_type": "Q8_0",
            "output_tensor_dimensions": [
                RESIDUAL_WIDTH,
                VOCABULARY_ROWS,
            ],
            "output_tensor_absolute_offset": tensor_offset,
            "encoded_row_bytes": encoded_row_bytes,
            "norm_tensor_name": "output_norm.weight",
            "norm_tensor_type": "F32",
            "folded_product_contract": (
                "exact dyadic product: widened binary16 Q8 scale * int8 "
                "code * widened binary32 RMS weight"
            ),
        }
        tree = build_tree_database(
            database_root,
            row_reader=model.unembedding.rows,
            row_count=VOCABULARY_ROWS,
            dimension=RESIDUAL_WIDTH,
            gamma_weight=gamma_weight,
            block_size=block_size,
            leaf_size=leaf_size,
            source_metadata=source_metadata,
        )

        states, expert_state_audits = build_token_states(tokens, model)
        if len(states) != len(tokens) or any(
            not state.direct_hidden_contained for state in states
        ):
            raise RuntimeError("dual-pilot h0 state containment failed")
        selected_experts = sorted(
            {
                int(expert_id)
                for token in tokens
                for expert_id in token.selected_experts
            }
        )
        residual_store = build_residual_frobenius_database(
            database_root,
            model=model,
            expert_ids=selected_experts,
            block_size=block_size,
            model_sha256=MODEL_SHA256,
        )
        residual_records: dict[int, ResidualFrobeniusRecord] = {}
        with residual_store.path.open("rb", buffering=0) as stream:
            for expert_id in selected_experts:
                residual_records[expert_id] = residual_store.read(
                    expert_id,
                    stream=stream,
                )

        candidate_row_cache: dict[int, np.ndarray] = {}
        runtime_tokens: list[RuntimeToken] = []
        for token, state, candidate_id in zip(
            tokens,
            states,
            candidate_ids,
            strict=True,
        ):
            tail_blocks, per_slot_tail = residual_tail_blocks(
                token,
                residual_records,
                block_size=block_size,
            )
            if candidate_id not in candidate_row_cache:
                source_row = np.asarray(
                    model.unembedding.rows(candidate_id, candidate_id + 1)[0],
                    dtype=np.float64,
                )
                folded_row = np.asarray(
                    source_row * gamma_weight,
                    dtype=np.float64,
                )
                candidate_row_cache[candidate_id] = _immutable_vector(
                    folded_row,
                    length=RESIDUAL_WIDTH,
                    name="candidate folded row",
                )
            candidate_pages = _page_ids_for_rows(
                candidate_id,
                candidate_id + 1,
                tensor_offset=tensor_offset,
                encoded_row_bytes=encoded_row_bytes,
            )
            candidate_page_ids.update(candidate_pages)
            (
                candidate_center,
                candidate_radius,
                t_used,
                t_missing,
                t_pages,
            ) = candidate_score_interval(
                token=token,
                state=state,
                candidate_id=candidate_id,
                candidate_folded_row=candidate_row_cache[candidate_id],
                dual_database_root=dual_database_root,
                residual_records=residual_records,
                per_slot_tail_blocks=per_slot_tail,
                block_size=block_size,
            )
            candidate_lower = _interval_lower(
                candidate_center,
                candidate_radius,
            )
            candidate_upper = _interval_upper(
                candidate_center,
                candidate_radius,
            )
            candidate_nominal = float(
                candidate_row_cache[candidate_id]
                @ state.direct_full_hidden
            )
            candidate_nominal_contained = bool(
                candidate_lower
                <= candidate_nominal
                <= candidate_upper
            )
            direct_residual = np.asarray(
                state.direct_full_hidden
                - state.direct_shadow_hidden,
                dtype=np.float64,
            )
            direct_residual_norms = _block_norms_upper(
                direct_residual,
                block_size,
            )
            residual_tail_contained = bool(
                np.all(direct_residual_norms <= tail_blocks)
            )
            if (
                not candidate_nominal_contained
                or not residual_tail_contained
            ):
                raise RuntimeError(
                    f"runtime containment audit failed for "
                    f"{token.sequence_id}:{token.token_position}"
                )
            for expert_id_raw in token.selected_experts:
                path = (
                    dual_database_root
                    / f"expert_{int(expert_id_raw):03d}"
                    / "T"
                    / f"token_{candidate_id:06d}.dual"
                )
                if path.is_file():
                    candidate_t_paths.add(path.resolve())
            key = _token_key(
                token.split,
                token.sequence_id,
                token.token_position,
            )
            runtime_tokens.append(
                RuntimeToken(
                    token_key=key,
                    split=token.split,
                    sequence_id=token.sequence_id,
                    token_position=token.token_position,
                    candidate_id=candidate_id,
                    h0=state.h0,
                    h0_block_abs_upper=_h0_block_abs_upper(
                        state.h0,
                        block_size,
                    ),
                    residual_tail_blocks=tail_blocks,
                    candidate_interval_center=candidate_center,
                    candidate_interval_radius=candidate_radius,
                    candidate_lower=candidate_lower,
                    candidate_t_records=t_used,
                    candidate_t_missing=t_missing,
                    candidate_t_pages_4k=t_pages,
                    residual_metadata_records=len(
                        set(map(int, token.selected_experts))
                    ),
                    residual_metadata_pages_4k=(
                        len(set(map(int, token.selected_experts)))
                        * residual_store.layout["pages_4k"]
                    ),
                    output_candidate_pages_4k=len(candidate_pages),
                    route_signature=state.route_signature,
                    candidate_nominal_score=candidate_nominal,
                    candidate_nominal_contained=(
                        candidate_nominal_contained
                    ),
                    direct_residual_tail_contained=(
                        residual_tail_contained
                    ),
                )
            )

        def folded_reader(start: int, stop: int) -> np.ndarray:
            source_rows = np.asarray(
                model.unembedding.rows(start, stop),
                dtype=np.float64,
            )
            return np.asarray(
                source_rows * gamma_weight[np.newaxis, :],
                dtype=np.float64,
            )

        search_results, physical_search = search_tree_batch(
            tree=tree,
            runtime_tokens=runtime_tokens,
            folded_row_reader=folded_reader,
            tensor_offset=tensor_offset,
            encoded_row_bytes=encoded_row_bytes,
        )

    all_complete = all(
        result.survivor_count == 0 for result in search_results
    )
    evidence_grade = COMPLETE_GRADE if all_complete else INCOMPLETE_GRADE
    result_rows: list[dict[str, Any]] = []
    page_rows: list[dict[str, Any]] = []
    survivor_rows: list[dict[str, Any]] = []
    for runtime, result in zip(
        runtime_tokens,
        search_results,
        strict=True,
    ):
        certified = result.survivor_count == 0
        logical_pages = (
            result.tree_node_pages_4k
            + result.output_leaf_pages_4k
            + runtime.output_candidate_pages_4k
            + runtime.candidate_t_pages_4k
            + runtime.residual_metadata_pages_4k
        )
        result_rows.append(
            {
                "schema": SCHEMA,
                "run_id": run_name,
                "evidence_grade": evidence_grade,
                "split": runtime.split,
                "token_key": runtime.token_key,
                "sequence_id": runtime.sequence_id,
                "token_position": runtime.token_position,
                "route_signature": runtime.route_signature,
                "candidate_id": runtime.candidate_id,
                "candidate_source": (
                    "high2_centered_shadow_rank1_label_free"
                ),
                "candidate_interval_center": (
                    runtime.candidate_interval_center
                ),
                "candidate_interval_radius": (
                    runtime.candidate_interval_radius
                ),
                "candidate_lower": runtime.candidate_lower,
                "candidate_nominal_score": (
                    runtime.candidate_nominal_score
                ),
                "candidate_nominal_contained": (
                    runtime.candidate_nominal_contained
                ),
                "direct_residual_tail_contained": (
                    runtime.direct_residual_tail_contained
                ),
                "candidate_t_records_used": (
                    runtime.candidate_t_records
                ),
                "candidate_t_records_missing": (
                    runtime.candidate_t_missing
                ),
                "total_vocabulary_rows": tree.row_count,
                "total_competitors": tree.row_count - 1,
                "visited_nodes": result.visited_nodes,
                "nodes_eliminated": result.nodes_eliminated,
                "tokens_eliminated_by_nodes": (
                    result.tokens_eliminated_by_nodes
                ),
                "leaves_refined": result.leaves_refined,
                "exact_rows_refined": result.exact_rows_refined,
                "tokens_eliminated_by_exact_row_bound": (
                    result.tokens_eliminated_by_exact_rows
                ),
                "surviving_competitors": result.survivor_count,
                "all_competitors_accounted": True,
                "complete_vocabulary_covered": certified,
                "full_vocabulary_elimination_status": (
                    "complete" if certified else "incomplete"
                ),
                "certificate": certified,
                "grade_b2_claim": all_complete,
                "logical_pages_4k": logical_pages,
                "exact_D_survivor_rows_generated": 0,
                "construction_used_label": False,
                "test_opened": False,
            }
        )
        page_rows.append(
            {
                "schema": SCHEMA,
                "run_id": run_name,
                "token_key": runtime.token_key,
                "candidate_id": runtime.candidate_id,
                "tree_node_records_read": result.visited_nodes,
                "tree_node_pages_4k": result.tree_node_pages_4k,
                "output_candidate_pages_4k": (
                    runtime.output_candidate_pages_4k
                ),
                "output_leaf_pages_4k": result.output_leaf_pages_4k,
                "candidate_t_records_read": (
                    runtime.candidate_t_records
                ),
                "candidate_t_pages_4k": (
                    runtime.candidate_t_pages_4k
                ),
                "residual_metadata_records_read": (
                    runtime.residual_metadata_records
                ),
                "residual_metadata_pages_4k": (
                    runtime.residual_metadata_pages_4k
                ),
                "total_logical_pages_4k": logical_pages,
                "page_size_bytes": PAGE_BYTES,
                "accounting_scope": (
                    "logical_query_payload_pages_excluding_one_time_"
                    "database_authentication"
                ),
                "test_opened": False,
            }
        )
        assert result.survivors is not None
        for row in result.survivors:
            survivor_rows.append(
                {
                    "schema": SCHEMA,
                    "run_id": run_name,
                    "evidence_grade": evidence_grade,
                    **row,
                    "exact_D_generated": False,
                    "construction_used_label": False,
                    "test_opened": False,
                }
            )

    node_rows = _tree_node_table_rows(tree, run_id=run_name)
    residual_rows = _residual_metadata_table_rows(
        residual_store,
        run_id=run_name,
    )
    table_hashes = {
        "tables/vocabulary_tree_nodes.csv": _write_csv_atomic(
            tables_dir / "vocabulary_tree_nodes.csv",
            node_rows,
        ),
        "tables/vocabulary_tree_results.csv": _write_csv_atomic(
            tables_dir / "vocabulary_tree_results.csv",
            result_rows,
        ),
        "tables/vocabulary_tree_page_reads.csv": _write_csv_atomic(
            tables_dir / "vocabulary_tree_page_reads.csv",
            page_rows,
        ),
        "tables/surviving_competitors.csv": _write_csv_atomic(
            tables_dir / "surviving_competitors.csv",
            survivor_rows,
            fieldnames=(
                "schema",
                "run_id",
                "evidence_grade",
                "token_key",
                "candidate_id",
                "competitor_token_start",
                "competitor_token_stop_exclusive",
                "competitor_count",
                "competitor_ranges",
                "leaf_node_id",
                "candidate_lower",
                "minimum_competitor_upper",
                "maximum_competitor_upper",
                "encoding",
                "reason",
                "exact_D_generated",
                "construction_used_label",
                "test_opened",
            ),
        ),
        "tables/residual_frobenius_metadata.csv": _write_csv_atomic(
            tables_dir / "residual_frobenius_metadata.csv",
            residual_rows,
        ),
    }
    elapsed = time.perf_counter() - started
    physical_candidate_t_pages = sum(
        math.ceil(path.stat().st_size / PAGE_BYTES)
        for path in candidate_t_paths
    )
    resolved_config = {
        "schema": SCHEMA,
        "run_id": run_name,
        "work_dir": str(work),
        "source_dir": str(source),
        "model_path": str(model_file),
        "model_sha256": MODEL_SHA256,
        "dual_run_id": dual_name,
        "dual_database_root": str(dual_database_root),
        "top129_path": str(top129_path),
        "top129_sha256": sha256_file(top129_path),
        "folded_head_summary_sha256": sha256_file(
            work / "runs" / "folded_head" / "summary.json"
        ),
        "folded_head_algebraic_contract_status": folded_summary[
            "algebraic_contract"
        ]["status"],
        "validation_token_count": len(tokens),
        "validation_only": True,
        "candidate_source": "high2_centered_shadow_rank1_label_free",
        "block_size": block_size,
        "leaf_size": leaf_size,
        "tree_database_root": str(database_root),
        "tree_manifest_sha256": sha256_file(
            database_root / TREE_MANIFEST_NAME
        ),
        "residual_manifest_sha256": sha256_file(
            database_root / RESIDUAL_MANIFEST_NAME
        ),
        "survivor_encoding": (
            "one row per token/leaf with semicolon "
            "start:stop_exclusive ranges"
        ),
        "exact_D_survivor_generation_enabled": False,
        "test_selectable": False,
        "test_opened": False,
        "tie_convention": TIE_CONVENTION,
        "page_accounting_contract": (
            "query payload pages are reported separately from one-time "
            "manifest and full-file checksum authentication"
        ),
    }
    config_hash = _write_json_atomic(
        run_dir / "resolved_config.json",
        resolved_config,
    )
    provenance = {
        "schema": SCHEMA,
        "run_id": run_name,
        "started_utc": started_utc.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "python_executable": sys.executable,
        "python_dont_write_bytecode": bool(sys.dont_write_bytecode),
        "python_env_dont_write_bytecode": os.environ.get(
            "PYTHONDONTWRITEBYTECODE"
        ),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "model_verification": model_verification,
        "dual_summary_sha256": sha256_file(
            work / "runs" / dual_name / "summary.json"
        ),
        "dual_summary_status": dual_summary["status"],
        "folded_head_summary_sha256": sha256_file(
            work / "runs" / "folded_head" / "summary.json"
        ),
        "folded_head_algebraic_contract": folded_summary[
            "algebraic_contract"
        ],
        "top129_sha256": sha256_file(top129_path),
        "graph_audits": list(graph_audits),
        "expert_state_audits": expert_state_audits,
        "tree_database": {
            "manifest_sha256": sha256_file(
                database_root / TREE_MANIFEST_NAME
            ),
            "nodes_file_sha256": tree.manifest[
                "nodes_file_sha256"
            ],
            "node_count": tree.node_count,
            "leaf_count": tree.leaf_count,
        },
        "residual_database": {
            "manifest_sha256": sha256_file(
                database_root / RESIDUAL_MANIFEST_NAME
            ),
            "records_file_sha256": residual_store.manifest[
                "records_file_sha256"
            ],
            "record_count": len(residual_store.index),
        },
        "source_files": {
            name: sha256_file(work / "src" / name)
            for name in (
                "vocabulary_tree_pilot.py",
                "vocabulary_tree.py",
                "dual_pilot.py",
                "dual_database.py",
                "dual_reference.py",
                "pair_difference.py",
                "folded_head.py",
            )
        },
        "implementation_files": {
            str(relative).replace("\\", "/"): sha256_file(work / relative)
            for relative in (
                Path("src") / "vocabulary_tree_pilot.py",
                Path("scripts") / "build_vocabulary_tree.ps1",
                Path("tests") / "test_vocabulary_tree_pilot.py",
            )
        },
        "outputs": {**table_hashes, "resolved_config.json": config_hash},
        "new_method_test_opened": False,
    }
    provenance_hash = _write_json_atomic(
        run_dir / "provenance.json",
        provenance,
    )
    summary = {
        "schema": SCHEMA,
        "run_id": run_name,
        "status": "pass",
        "evidence_grade": evidence_grade,
        "claim_scope": (
            "contained full-vocabulary conservative search for 32 validation "
            "tokens; a token is certified only when all 248319 competitors "
            "are eliminated"
        ),
        "model_sha256": MODEL_SHA256,
        "tokens": {
            "total": len(runtime_tokens),
            "certified": sum(
                result.survivor_count == 0 for result in search_results
            ),
            "incomplete": sum(
                result.survivor_count != 0 for result in search_results
            ),
        },
        "tree": {
            "vocabulary_rows": tree.row_count,
            "node_count": tree.node_count,
            "leaf_count": tree.leaf_count,
            "block_size": tree.block_size,
            "leaf_size": tree.leaf_size,
            "immutable": True,
            "parent_containment_revalidated": True,
            "nodes_file_sha256": tree.manifest["nodes_file_sha256"],
        },
        "elimination": {
            "full_vocabulary_status": (
                "complete" if all_complete else "incomplete"
            ),
            "surviving_competitors": sum(
                result.survivor_count for result in search_results
            ),
            "visited_nodes": sum(
                result.visited_nodes for result in search_results
            ),
            "nodes_eliminated": sum(
                result.nodes_eliminated for result in search_results
            ),
            "tokens_eliminated_by_nodes": sum(
                result.tokens_eliminated_by_nodes
                for result in search_results
            ),
            "tokens_eliminated_by_exact_row_bound": sum(
                result.tokens_eliminated_by_exact_rows
                for result in search_results
            ),
            "exact_D_survivor_rows_generated": 0,
        },
        "candidate_lower": {
            "T_records_used": sum(
                item.candidate_t_records for item in runtime_tokens
            ),
            "T_records_missing": sum(
                item.candidate_t_missing for item in runtime_tokens
            ),
            "construction_used_label": False,
        },
        "soundness": {
            "candidate_nominal_containment_failures": sum(
                not item.candidate_nominal_contained
                for item in runtime_tokens
            ),
            "direct_residual_tail_containment_failures": sum(
                not item.direct_residual_tail_contained
                for item in runtime_tokens
            ),
            "tree_parent_containment_revalidated": True,
            "full_competitor_accounting_failures": 0,
        },
        "page_accounting": {
            "scope": (
                "logical query payload pages plus shared requested payload "
                "pages; one-time authentication scans reported separately"
            ),
            "logical_pages_4k": sum(
                int(row["total_logical_pages_4k"])
                for row in page_rows
            ),
            "shared_physical_tree_node_pages_4k": physical_search[
                "tree_node_pages_4k"
            ],
            "shared_physical_output_leaf_unique_pages_4k": (
                physical_search["output_weight_unique_pages_4k"]
            ),
            "shared_physical_output_candidate_unique_pages_4k": len(
                candidate_page_ids
            ),
            "shared_physical_candidate_T_pages_4k": (
                physical_candidate_t_pages
            ),
            "shared_physical_residual_metadata_pages_4k": (
                residual_store.manifest["total_pages_4k"]
            ),
            "one_time_authentication_pages_4k": (
                math.ceil(
                    (database_root / TREE_MANIFEST_NAME).stat().st_size
                    / PAGE_BYTES
                )
                + int(tree.manifest["total_node_pages_4k"])
                + math.ceil(
                    (
                        database_root / RESIDUAL_MANIFEST_NAME
                    ).stat().st_size
                    / PAGE_BYTES
                )
                + int(residual_store.manifest["total_pages_4k"])
            ),
        },
        "grade_b2_certificate_claim": all_complete,
        "new_method_test_opened": False,
        "construction_elapsed_seconds": elapsed,
        "outputs": {
            **table_hashes,
            "resolved_config.json": config_hash,
            "provenance.json": provenance_hash,
        },
    }
    _write_json_atomic(run_dir / "summary.json", summary)
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build and run the conservative full-vocabulary folded g-tree."
        )
    )
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-id", default="vocabulary_tree")
    parser.add_argument("--dual-run-id", default="dual_pilot_k8")
    parser.add_argument("--block-size", type=int, default=BLOCK_SIZE)
    parser.add_argument("--leaf-size", type=int, default=LEAF_SIZE)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    summary = run_pilot(
        work_dir=Path(arguments.work_dir),
        source_dir=Path(arguments.source_dir),
        model_path=Path(arguments.model),
        run_id=arguments.run_id,
        dual_run_id=arguments.dual_run_id,
        block_size=arguments.block_size,
        leaf_size=arguments.leaf_size,
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "run_id": summary["run_id"],
                "evidence_grade": summary["evidence_grade"],
                "tokens": summary["tokens"],
                "full_vocabulary_status": summary["elimination"][
                    "full_vocabulary_status"
                ],
                "surviving_competitors": summary["elimination"][
                    "surviving_competitors"
                ],
                "grade_b2_certificate_claim": summary[
                    "grade_b2_certificate_claim"
                ],
                "new_method_test_opened": summary[
                    "new_method_test_opened"
                ],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
