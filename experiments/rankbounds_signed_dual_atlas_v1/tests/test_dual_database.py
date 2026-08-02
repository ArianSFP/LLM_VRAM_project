from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from dual_database import (
    PAGE_BYTES,
    DualRowIdentity,
    DualRowProvenance,
    inventory_database,
    read_dual_row,
    write_dual_row,
)
from dual_reference import IntervalVector


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("ascii")).hexdigest()


def _provenance() -> DualRowProvenance:
    return DualRowProvenance(
        model_sha256=_digest("model"),
        trace_sha256=_digest("trace"),
        source_tensor_sha256=_digest("expert"),
        construction_method="float64_center_outward_gamma",
        arithmetic_bound="componentwise_binary64_radius",
    )


def test_aligned_record_roundtrip_and_resume(tmp_path: Path) -> None:
    path = tmp_path / "expert_007" / "d_10_20.dual"
    row = IntervalVector(
        np.linspace(-2.0, 2.0, 512),
        np.full(512, 2.0**-40),
        "synthetic_outward",
    )
    identity = DualRowIdentity("D", 7, None, 10, 20)
    first, created = write_dual_row(
        path,
        identity,
        _provenance(),
        row,
        extra={"route_signature": [7, 3, 9]},
    )
    assert created
    assert path.stat().st_size == 3 * PAGE_BYTES
    assert int(first.header["center_offset"]) % PAGE_BYTES == 0
    assert int(first.header["radius_offset"]) % PAGE_BYTES == 0
    before = path.read_bytes()
    second, created_again = write_dual_row(
        path,
        identity,
        _provenance(),
        row,
        extra={"route_signature": [7, 3, 9]},
    )
    assert not created_again
    assert path.read_bytes() == before
    assert np.array_equal(second.interval.center, row.center)
    assert np.array_equal(second.interval.radius, row.radius)


def test_corruption_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "t.dual"
    row = IntervalVector(np.arange(16.0), np.zeros(16), "exact")
    write_dual_row(
        path,
        DualRowIdentity("T", 2, 123, None, None),
        _provenance(),
        row,
    )
    payload = bytearray(path.read_bytes())
    payload[PAGE_BYTES + 3] ^= 1
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="checksum"):
        read_dual_row(path)


def test_existing_mismatch_is_never_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "row.dual"
    identity = DualRowIdentity("T", 2, 123, None, None)
    first = IntervalVector(np.ones(8), np.zeros(8), "exact")
    write_dual_row(path, identity, _provenance(), first)
    original = path.read_bytes()
    second = IntervalVector(np.ones(8) * 2.0, np.zeros(8), "exact")
    with pytest.raises(ValueError, match="differs"):
        write_dual_row(path, identity, _provenance(), second)
    assert path.read_bytes() == original


def test_inventory_validates_and_accounts_pages(tmp_path: Path) -> None:
    row = IntervalVector(np.ones(512), np.zeros(512), "exact")
    write_dual_row(
        tmp_path / "t.dual",
        DualRowIdentity("T", 1, 4, None, None),
        _provenance(),
        row,
    )
    write_dual_row(
        tmp_path / "d.dual",
        DualRowIdentity("D", 1, None, 4, 5),
        _provenance(),
        row,
    )
    inventory = inventory_database(tmp_path)
    assert inventory == {
        "files": 2,
        "t_rows": 1,
        "d_rows": 1,
        "values_stored": 2048,
        "logical_payload_bytes": 16384,
        "static_bytes": 24576,
        "four_kib_pages": 6,
    }


@pytest.mark.parametrize(
    "identity",
    [
        DualRowIdentity("X", 0, 1, None, None),
        DualRowIdentity("T", 256, 1, None, None),
        DualRowIdentity("D", 0, None, 1, 1),
        DualRowIdentity("D", 0, 1, 2, 3),
    ],
)
def test_invalid_identity_is_rejected(
    tmp_path: Path, identity: DualRowIdentity
) -> None:
    row = IntervalVector(np.ones(4), np.zeros(4), "exact")
    with pytest.raises(ValueError):
        write_dual_row(tmp_path / "bad.dual", identity, _provenance(), row)
