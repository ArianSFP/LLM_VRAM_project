from __future__ import annotations

import hashlib

import numpy as np
import pytest

from src.k2_down_geometry import (
    DOWN_WIDTH,
    EVIDENCE_GRADE,
    GeometryContractError,
    _array_hash,
    _projection_directional_rows,
    _read_freeze,
    _row_identity,
    make_captured_layer_inputs,
    recompute_q_selected_bit_exact,
)


def _captured() -> object:
    return make_captured_layer_inputs(
        layer=38,
        routes=np.arange(8, dtype=np.int32),
        route_weights=np.asarray(
            [0.2, 0.18, 0.16, 0.14, 0.12, 0.1, 0.06, 0.04],
            dtype=np.float32,
        ),
        x_down=np.arange(8 * DOWN_WIDTH, dtype=np.float32).reshape(8, DOWN_WIDTH)
        / np.float32(1000.0),
    )


def test_captured_payload_requires_exact_source_dtypes() -> None:
    with pytest.raises(GeometryContractError, match="x_down dtype"):
        make_captured_layer_inputs(
            layer=38,
            routes=np.arange(8, dtype=np.int32),
            route_weights=np.ones(8, dtype=np.float32),
            x_down=np.ones((8, DOWN_WIDTH), dtype=np.float64),
        )


def test_captured_payload_is_copied_and_read_only() -> None:
    routes = np.arange(8, dtype=np.int32)
    captured = make_captured_layer_inputs(
        layer=38,
        routes=routes,
        route_weights=np.ones(8, dtype=np.float32),
        x_down=np.ones((8, DOWN_WIDTH), dtype=np.float32),
    )
    routes[0] = 99
    assert int(captured.routes[0]) == 0
    assert not captured.routes.flags.writeable
    assert not captured.route_weights.flags.writeable
    assert not captured.x_down.flags.writeable


def test_q_selected_is_bit_exact_and_route_weight_is_not_squared() -> None:
    q = np.arange(3 * 11, dtype=np.float64).reshape(3, 11) / 17.0
    weights = np.asarray(
        [0.21, 0.18, 0.16, 0.14, 0.11, 0.09, 0.07, 0.04],
        dtype=np.float32,
    )
    selected = recompute_q_selected_bit_exact(q, weights)
    expected = q[:, None, :] * weights.astype(np.float64)[None, :, None]
    assert np.array_equal(selected, expected)
    twice = expected * weights.astype(np.float64)[None, :, None]
    assert not np.array_equal(selected, twice)


class _FakeQ8Store:
    def __init__(self, *, corrupt: bool = False) -> None:
        self.corrupt = corrupt

    def tensor_metadata(self, layer: int, expert: int, projection: str) -> dict[str, object]:
        return {
            "layer": layer,
            "expert": expert,
            "projection": projection,
            "file_offset": 1000 + expert * 17,
            "encoded_bytes": 17,
        }

    def raw_codes_and_scales(self, layer: int, expert: int, projection: str) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.asarray([0x3C00 + expert], dtype="<u2"),
            np.asarray([expert - 4], dtype=np.int8),
        )

    def base_and_residual(self, layer: int, expert: int, projection: str, codec: str) -> tuple[np.ndarray, np.ndarray]:
        base = np.full((4, DOWN_WIDTH), float(expert), dtype=np.float64)
        residual = np.zeros((4, DOWN_WIDTH), dtype=np.float64)
        residual[:, expert] = np.arange(1.0, 5.0)
        return base, residual

    def dequantized_matrix(self, layer: int, expert: int, projection: str, dtype: object) -> np.ndarray:
        base, residual = self.base_and_residual(layer, expert, projection, "high2_centered")
        result = base + residual
        if self.corrupt and expert == 3:
            result[0, 0] = np.nextafter(result[0, 0], np.inf)
        return result

    def expert_sha256(self, layer: int, expert: int, projection: str) -> str:
        return hashlib.sha256(f"{layer}:{expert}:{projection}".encode()).hexdigest()


def test_projection_rows_bind_expert_order_and_exact_reconstruction() -> None:
    q = np.arange(8, dtype=np.float64).reshape(2, 4) / 9.0
    captured = _captured()
    result = _projection_directional_rows(
        q_aggregate=q, captured=captured, q8_store=_FakeQ8Store()
    )
    assert result.routes == tuple(range(8))
    assert result.exact_rows.shape == (2, 8, DOWN_WIDTH)
    assert result.reconstruction_failures == 0
    assert all(row["exact_q8_reconstruction"] is True for row in result.projection_records)
    assert [row["slot"] for row in result.projection_records] == list(range(8))


def test_projection_reconstruction_failure_blocks() -> None:
    with pytest.raises(GeometryContractError, match="Q8 reconstruction failed"):
        _projection_directional_rows(
            q_aggregate=np.ones((1, 4), dtype=np.float64),
            captured=_captured(),
            q8_store=_FakeQ8Store(corrupt=True),
        )


def test_gate_a1_freeze_is_access_order_bound() -> None:
    freeze, path, digest = _read_freeze()
    assert freeze["status"] == "frozen"
    assert freeze["genuine_boundary_metric_access_before_freeze"] is False
    assert freeze["historical_run_07_metrics_used_to_select_or_modify_thresholds"] is False
    assert path.is_file()
    assert len(digest) == 64


def test_diagnostic_rows_cannot_be_promoted_by_caller() -> None:
    row = _row_identity(
        run_id="test",
        competitor=1528,
        layer=38,
        expert=9,
        route_weight=0.25,
        precision_stage="D4",
    )
    assert row["evidence_grade"] == EVIDENCE_GRADE
    assert row["gate_a_status"] == "incomplete_gate_a2_not_authorized"
    assert row["complete_vocabulary_status"] == "incomplete_top_k_diagnostic"
    assert row["held_out_status"] == "closed"


def test_array_hash_binds_dtype_shape_and_content() -> None:
    base = np.arange(8, dtype=np.float32)
    assert _array_hash(base) != _array_hash(base.astype(np.float64))
    assert _array_hash(base) != _array_hash(base.reshape(2, 4))
    changed = base.copy()
    changed[0] = 1.0
    assert _array_hash(base) != _array_hash(changed)
