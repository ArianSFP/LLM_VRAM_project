"""Checksummed, page-aligned, resumable pilot storage for signed dual rows."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from dual_reference import IntervalVector


FORMAT_MAGIC = "RANKBOUNDS_SIGNED_DUAL_ROW"
FORMAT_VERSION = 1
PAGE_BYTES = 4096


def _canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _aligned_size(length: int, alignment: int = PAGE_BYTES) -> int:
    if length < 0 or alignment <= 0:
        raise ValueError("invalid alignment request")
    return ((length + alignment - 1) // alignment) * alignment


def _require_sha256(value: str, name: str) -> str:
    normalized = str(value).lower()
    if len(normalized) != 64 or any(
        character not in "0123456789abcdef" for character in normalized
    ):
        raise ValueError(f"{name} is not a SHA-256 digest")
    return normalized


@dataclass(frozen=True)
class DualRowIdentity:
    kind: str
    expert_id: int
    token_id: int | None
    candidate_id: int | None
    competitor_id: int | None

    def validate(self) -> None:
        if self.kind not in {"T", "D"}:
            raise ValueError("dual row kind must be T or D")
        if not 0 <= int(self.expert_id) < 256:
            raise ValueError("expert ID is outside [0,256)")
        if self.kind == "T":
            if (
                self.token_id is None
                or self.candidate_id is not None
                or self.competitor_id is not None
            ):
                raise ValueError("T identity requires only token_id")
        else:
            if (
                self.token_id is not None
                or self.candidate_id is None
                or self.competitor_id is None
                or self.candidate_id == self.competitor_id
            ):
                raise ValueError("D identity requires a distinct token pair")
        for value in (self.token_id, self.candidate_id, self.competitor_id):
            if value is not None and not 0 <= int(value) < 248_320:
                raise ValueError("token ID is outside the vocabulary")

    def as_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "kind": self.kind,
            "expert_id": int(self.expert_id),
            "token_id": None if self.token_id is None else int(self.token_id),
            "candidate_id": (
                None if self.candidate_id is None else int(self.candidate_id)
            ),
            "competitor_id": (
                None if self.competitor_id is None else int(self.competitor_id)
            ),
        }


@dataclass(frozen=True)
class DualRowProvenance:
    model_sha256: str
    trace_sha256: str
    source_tensor_sha256: str
    construction_method: str
    arithmetic_bound: str
    source_tensor_name: str = "blk.39.ffn_down_exps.weight"

    def as_dict(self) -> dict[str, str]:
        if not self.construction_method or not self.arithmetic_bound:
            raise ValueError("construction method and arithmetic bound are required")
        return {
            "model_sha256": _require_sha256(
                self.model_sha256, "model_sha256"
            ),
            "trace_sha256": _require_sha256(
                self.trace_sha256, "trace_sha256"
            ),
            "source_tensor_sha256": _require_sha256(
                self.source_tensor_sha256, "source_tensor_sha256"
            ),
            "source_tensor_name": str(self.source_tensor_name),
            "construction_method": str(self.construction_method),
            "arithmetic_bound": str(self.arithmetic_bound),
        }


@dataclass(frozen=True)
class StoredDualRow:
    path: Path
    identity: DualRowIdentity
    provenance: DualRowProvenance
    interval: IntervalVector
    header: Mapping[str, Any]


def _payload_bytes(interval: IntervalVector) -> tuple[bytes, bytes]:
    center = np.asarray(interval.center, dtype="<f8")
    radius = np.asarray(interval.radius, dtype="<f8")
    if (
        center.ndim != 1
        or radius.shape != center.shape
        or center.size == 0
        or not np.all(np.isfinite(center))
        or not np.all(np.isfinite(radius))
        or np.any(radius < 0.0)
    ):
        raise ValueError("invalid dual-row interval")
    return center.tobytes(order="C"), radius.tobytes(order="C")


def _record_header(
    identity: DualRowIdentity,
    provenance: DualRowProvenance,
    interval: IntervalVector,
    *,
    extra: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], bytes, bytes]:
    center_bytes, radius_bytes = _payload_bytes(interval)
    center_offset = PAGE_BYTES
    radius_offset = center_offset + _aligned_size(len(center_bytes))
    total_bytes = radius_offset + _aligned_size(len(radius_bytes))
    core: dict[str, Any] = {
        "magic": FORMAT_MAGIC,
        "format_version": FORMAT_VERSION,
        "identity": identity.as_dict(),
        "provenance": provenance.as_dict(),
        "method": interval.method,
        "dtype": "<f8",
        "coordinate_count": int(interval.center.size),
        "alignment_bytes": PAGE_BYTES,
        "center_offset": center_offset,
        "center_bytes": len(center_bytes),
        "center_sha256": _sha256(center_bytes),
        "radius_offset": radius_offset,
        "radius_bytes": len(radius_bytes),
        "radius_sha256": _sha256(radius_bytes),
        "total_bytes": total_bytes,
        "extra": dict(extra or {}),
    }
    checksum_basis = _canonical_json(core) + center_bytes + radius_bytes
    core["record_checksum_sha256"] = _sha256(checksum_basis)
    return core, center_bytes, radius_bytes


def _encode_header(header: Mapping[str, Any]) -> bytes:
    serialized = _canonical_json(header) + b"\n"
    if len(serialized) > PAGE_BYTES:
        raise ValueError("dual-row metadata exceeds one header page")
    return serialized + b"\0" * (PAGE_BYTES - len(serialized))


def write_dual_row(
    path: str | Path,
    identity: DualRowIdentity,
    provenance: DualRowProvenance,
    interval: IntervalVector,
    *,
    extra: Mapping[str, Any] | None = None,
    resume: bool = True,
) -> tuple[StoredDualRow, bool]:
    """Atomically write a row or validate and reuse an identical checkpoint.

    Returns ``(record, created)``. Existing but non-identical records are a
    blocking error; they are never silently overwritten.
    """

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    header, center_bytes, radius_bytes = _record_header(
        identity, provenance, interval, extra=extra
    )
    if destination.exists():
        if not resume:
            raise FileExistsError(destination)
        existing = read_dual_row(destination)
        if (
            dict(existing.header) != header
            or not np.array_equal(existing.interval.center, interval.center)
            or not np.array_equal(existing.interval.radius, interval.radius)
        ):
            raise ValueError(
                f"existing checkpoint differs from requested row: {destination}"
            )
        return existing, False

    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.partial"
    )
    if temporary.exists():
        raise FileExistsError(temporary)
    try:
        with temporary.open("xb", buffering=0) as stream:
            stream.write(_encode_header(header))
            stream.write(center_bytes)
            stream.write(
                b"\0" * (_aligned_size(len(center_bytes)) - len(center_bytes))
            )
            stream.write(radius_bytes)
            stream.write(
                b"\0" * (_aligned_size(len(radius_bytes)) - len(radius_bytes))
            )
            stream.flush()
            os.fsync(stream.fileno())
        if temporary.stat().st_size != int(header["total_bytes"]):
            raise IOError("dual-row file byte count differs from header")
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return read_dual_row(destination), True


def _parse_header(page: bytes) -> dict[str, Any]:
    if len(page) != PAGE_BYTES:
        raise ValueError("truncated dual-row header")
    serialized = page.split(b"\0", 1)[0].rstrip(b"\n")
    try:
        header = json.loads(serialized.decode("ascii"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid dual-row header JSON") from exc
    if (
        not isinstance(header, dict)
        or header.get("magic") != FORMAT_MAGIC
        or header.get("format_version") != FORMAT_VERSION
    ):
        raise ValueError("unsupported dual-row record")
    return header


def read_dual_row(path: str | Path) -> StoredDualRow:
    source = Path(path)
    with source.open("rb", buffering=0) as stream:
        header = _parse_header(stream.read(PAGE_BYTES))
        if source.stat().st_size != int(header["total_bytes"]):
            raise ValueError("dual-row file size/checkpoint header mismatch")
        count = int(header["coordinate_count"])
        byte_count = count * 8
        if (
            header.get("dtype") != "<f8"
            or int(header["center_bytes"]) != byte_count
            or int(header["radius_bytes"]) != byte_count
            or int(header["center_offset"]) % PAGE_BYTES
            or int(header["radius_offset"]) % PAGE_BYTES
        ):
            raise ValueError("invalid dual-row payload layout")
        stream.seek(int(header["center_offset"]))
        center_bytes = stream.read(byte_count)
        stream.seek(int(header["radius_offset"]))
        radius_bytes = stream.read(byte_count)
    if (
        len(center_bytes) != byte_count
        or _sha256(center_bytes) != header["center_sha256"]
        or len(radius_bytes) != byte_count
        or _sha256(radius_bytes) != header["radius_sha256"]
    ):
        raise ValueError("dual-row payload checksum mismatch")

    checksum_header = dict(header)
    recorded_checksum = checksum_header.pop("record_checksum_sha256", None)
    expected_checksum = _sha256(
        _canonical_json(checksum_header) + center_bytes + radius_bytes
    )
    if recorded_checksum != expected_checksum:
        raise ValueError("dual-row record checksum mismatch")
    center = np.frombuffer(center_bytes, dtype="<f8").copy()
    radius = np.frombuffer(radius_bytes, dtype="<f8").copy()
    if not np.all(np.isfinite(center)) or not np.all(np.isfinite(radius)):
        raise ValueError("dual-row payload contains nonfinite values")
    if np.any(radius < 0.0):
        raise ValueError("dual-row payload contains a negative radius")

    identity_data = header["identity"]
    identity = DualRowIdentity(
        kind=str(identity_data["kind"]),
        expert_id=int(identity_data["expert_id"]),
        token_id=identity_data["token_id"],
        candidate_id=identity_data["candidate_id"],
        competitor_id=identity_data["competitor_id"],
    )
    identity.validate()
    provenance_data = header["provenance"]
    provenance = DualRowProvenance(
        model_sha256=str(provenance_data["model_sha256"]),
        trace_sha256=str(provenance_data["trace_sha256"]),
        source_tensor_sha256=str(provenance_data["source_tensor_sha256"]),
        source_tensor_name=str(provenance_data["source_tensor_name"]),
        construction_method=str(provenance_data["construction_method"]),
        arithmetic_bound=str(provenance_data["arithmetic_bound"]),
    )
    provenance.as_dict()
    return StoredDualRow(
        path=source,
        identity=identity,
        provenance=provenance,
        interval=IntervalVector(center, radius, str(header["method"])),
        header=header,
    )


def inventory_database(root: str | Path) -> dict[str, int]:
    """Validate all records and return exact static/page accounting."""

    directory = Path(root)
    files = sorted(directory.rglob("*.dual")) if directory.exists() else []
    logical_payload = 0
    static_bytes = 0
    t_rows = 0
    d_rows = 0
    values_stored = 0
    for path in files:
        record = read_dual_row(path)
        logical_payload += int(record.header["center_bytes"]) + int(
            record.header["radius_bytes"]
        )
        static_bytes += path.stat().st_size
        values_stored += int(record.header["coordinate_count"]) * 2
        if record.identity.kind == "T":
            t_rows += 1
        else:
            d_rows += 1
    return {
        "files": len(files),
        "t_rows": t_rows,
        "d_rows": d_rows,
        "values_stored": values_stored,
        "logical_payload_bytes": logical_payload,
        "static_bytes": static_bytes,
        "four_kib_pages": static_bytes // PAGE_BYTES,
    }
