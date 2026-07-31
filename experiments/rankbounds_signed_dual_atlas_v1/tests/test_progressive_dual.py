from __future__ import annotations

import numpy as np
import pytest

from dual_reference import IntervalVector
from progressive_dual import (
    difference_of_encoded_t_stages,
    encode_progressive,
)


def _reference(values: np.ndarray, radii: np.ndarray | float) -> IntervalVector:
    return IntervalVector(
        np.asarray(values, dtype=np.float64),
        np.broadcast_to(np.asarray(radii, dtype=np.float64), values.shape).copy(),
        "test",
    )


@pytest.mark.parametrize("block_size", [1, 2, 4, 8, 16])
def test_nested_progressive_coefficient_intervals(block_size: int) -> None:
    values = np.array(
        [
            -9.0,
            -1.0,
            -0.0,
            0.0,
            np.nextafter(0.0, 1.0),
            -np.nextafter(0.0, 1.0),
            0.125,
            0.5,
            1.0,
            1.5,
            7.999,
            -8.001,
            2.0**-500,
            -(2.0**-500),
            2.0**500,
            -(2.0**500),
        ],
        dtype=np.float64,
    )
    encoding = encode_progressive(
        _reference(values, np.spacing(np.abs(values) + 1.0)),
        block_size=block_size,
    )
    previous = None
    for stage in encoding.stages:
        assert np.all(stage.contains(encoding.reference))
        if previous is not None:
            assert np.all(stage.lower >= previous.lower)
            assert np.all(stage.upper <= previous.upper)
            assert np.all(
                stage.center == previous.center + stage.center_correction
            )
        previous = stage


def test_zero_exact_endpoints_and_no_saturation() -> None:
    values = np.array([0.0, -0.0, 2.0**700, -(2.0**700)])
    encoding = encode_progressive(
        _reference(values, 0.0), block_size=2, stages=(4, 8, 16, 32)
    )
    assert np.all(encoding.exact_stage.lower == values)
    assert np.all(encoding.exact_stage.upper == values)
    assert np.all(np.isfinite(encoding.stages[0].lower))
    assert np.all(np.isfinite(encoding.stages[0].upper))


def test_sign_changes_remain_contained_and_shrink() -> None:
    reference = _reference(
        np.array([-0.01, 0.01, -2.0, 2.0]),
        np.array([0.02, 0.02, 0.25, 0.25]),
    )
    encoding = encode_progressive(reference, block_size=2)
    widths = [stage.upper - stage.lower for stage in encoding.stages]
    for earlier, later in zip(widths[:-1], widths[1:], strict=True):
        assert np.all(later <= earlier)


def test_separate_t_pair_quantization_is_contained() -> None:
    candidate_ref = _reference(np.array([100.0, -100.0, 2.0, -2.0]), 1e-12)
    competitor_ref = _reference(
        np.array([99.99, -99.99, 1.99, -1.99]), 1e-12
    )
    candidate = encode_progressive(candidate_ref, block_size=2)
    competitor = encode_progressive(competitor_ref, block_size=2)
    exact_difference_lower = candidate_ref.lower - competitor_ref.upper
    exact_difference_upper = candidate_ref.upper - competitor_ref.lower
    for left, right in zip(candidate.stages, competitor.stages, strict=True):
        pair = difference_of_encoded_t_stages(left, right, 2)
        assert np.all(pair.lower <= exact_difference_lower)
        assert np.all(pair.upper >= exact_difference_upper)


def test_direct_pair_quantization_is_materially_tighter_after_cancellation() -> None:
    candidate_ref = _reference(
        np.array([1000.25, -1000.25, 999.75, -999.75]), 0.0
    )
    competitor_ref = _reference(
        np.array([1000.24, -1000.24, 999.74, -999.74]), 0.0
    )
    direct_ref = _reference(
        candidate_ref.center - competitor_ref.center, 0.0
    )

    candidate = encode_progressive(
        candidate_ref, block_size=4, stages=(4,), include_exact=False
    )
    competitor = encode_progressive(
        competitor_ref, block_size=4, stages=(4,), include_exact=False
    )
    direct = encode_progressive(
        direct_ref, block_size=4, stages=(4,), include_exact=False
    )
    separate_pair = difference_of_encoded_t_stages(
        candidate.stages[0], competitor.stages[0], 4
    )

    assert np.all(separate_pair.lower <= direct_ref.lower)
    assert np.all(separate_pair.upper >= direct_ref.upper)
    assert np.all(direct.stages[0].contains(direct_ref))
    separate_radius = float(np.linalg.norm(separate_pair.coefficient_radius))
    direct_radius = float(
        np.linalg.norm(direct.stages[0].coefficient_radius)
    )
    assert separate_radius > 1000.0 * direct_radius


def test_invalid_stage_order_fails_closed() -> None:
    with pytest.raises(ValueError):
        encode_progressive(
            _reference(np.ones(4), 0.0),
            block_size=2,
            stages=(8, 4),
        )
