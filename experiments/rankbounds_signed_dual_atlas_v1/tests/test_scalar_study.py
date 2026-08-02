from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from activation_codebook import train_residual_product_vq
from dual_reference import IntervalVector
from scalar_lookup import build_scalar_lookup_table
from scalar_study import (
    _weighted_lookup_margin,
    persist_scalar_table,
)


def test_scalar_table_persistence_is_aligned_and_resumable(
    tmp_path: Path,
) -> None:
    model = train_residual_product_vq(
        np.arange(8 * 16, dtype=np.float64).reshape(8, 16) * 2.0**-8,
        block_size=4,
        codebook_size=4,
        stage_count=2,
        iterations=2,
    )
    coefficient = IntervalVector(
        np.linspace(-1.0, 1.0, 16),
        np.full(16, 2.0**-45),
        "contained",
    )
    table = build_scalar_lookup_table(coefficient, model)
    path = tmp_path / "table.scalar"
    first = persist_scalar_table(
        path=path,
        table=table,
        source_dual_checksum="a" * 64,
        model_id="synthetic",
    )
    second = persist_scalar_table(
        path=path,
        table=table,
        source_dual_checksum="a" * 64,
        model_id="synthetic",
    )
    assert first.created and not second.created
    assert first.static_bytes % 4096 == 0
    assert first.checksum == second.checksum


def test_scalar_table_corruption_fails_closed(tmp_path: Path) -> None:
    model = train_residual_product_vq(
        np.arange(8 * 8, dtype=np.float64).reshape(8, 8) * 2.0**-8,
        block_size=4,
        codebook_size=2,
        stage_count=1,
        iterations=1,
    )
    table = build_scalar_lookup_table(
        IntervalVector(np.ones(8), np.zeros(8), "exact"),
        model,
    )
    path = tmp_path / "bad.scalar"
    persist_scalar_table(
        path=path,
        table=table,
        source_dual_checksum="b" * 64,
        model_id="synthetic",
    )
    payload = bytearray(path.read_bytes())
    payload[4096] ^= 1
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="checksum"):
        persist_scalar_table(
            path=path,
            table=table,
            source_dual_checksum="b" * 64,
            model_id="synthetic",
        )


def test_independent_lookup_uncertainties_never_cancel() -> None:
    class Evaluation:
        center = 1.0
        radius = 0.25

    center, radius = _weighted_lookup_margin(
        0.0,
        0.0,
        [(1.0, Evaluation()), (-1.0, Evaluation())],
    )
    assert abs(center) == 0.0
    assert radius >= 0.5
