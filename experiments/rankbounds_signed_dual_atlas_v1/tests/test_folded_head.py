from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from folded_head import (  # noqa: E402
    ALGEBRAIC_CONTRACT_STATUS,
    CONTAINED_PROOF_DATABASE_STATUS,
    EVIDENCE_GRADE,
    TRAIN_SEQUENCE_IDS,
    _merge_stream_topk,
    allowed_trace_paths,
    dense_folded_head_comparison,
    lowest_id_argmax,
    output_bias_tensor_names,
    rmsnorm_denominator,
)


def test_nominal_grade_b_does_not_claim_contained_b2() -> None:
    assert EVIDENCE_GRADE == (
        "grade_b_nominal_continuous_dequantized_full_q8"
    )
    assert ALGEBRAIC_CONTRACT_STATUS == "VALID"
    assert "grade_b2_reserved" in CONTAINED_PROOF_DATABASE_STATUS


def test_rmsnorm_common_denominator_cancels_for_argmax() -> None:
    hidden = np.array([1.25, -0.5, 2.0, 0.75], dtype=np.float64)
    gamma = np.array([0.5, 1.5, -0.25, 2.0], dtype=np.float64)
    head = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [1.0, -1.0, 0.5, 2.0],
        ],
        dtype=np.float64,
    )
    result = dense_folded_head_comparison(
        head,
        hidden,
        gamma,
        epsilon=1.0e-6,
    )
    assert result["denominator"] > 0.0
    assert result["full_argmax"] == result["folded_argmax"]
    assert np.allclose(
        result["full_scores"],
        result["folded_scores"] / result["denominator"],
        rtol=2.0e-15,
        atol=0.0,
    )


def test_output_bias_detection_is_fail_closed() -> None:
    assert output_bias_tensor_names(
        ["output.weight", "output_norm.weight"]
    ) == ()
    assert output_bias_tensor_names(
        ["output.weight", "output.bias", "lm_head.bias"]
    ) == ("lm_head.bias", "output.bias")


def test_positive_denominator_including_zero_hidden() -> None:
    denominator = rmsnorm_denominator(
        np.zeros(8, dtype=np.float64),
        epsilon=4.0e-6,
    )
    assert denominator == pytest.approx(2.0e-3)
    assert denominator > 0.0
    with pytest.raises(ValueError, match="finite and positive"):
        rmsnorm_denominator(np.zeros(8), epsilon=0.0)
    with pytest.raises(ValueError, match="finite and positive"):
        rmsnorm_denominator(np.zeros(8), epsilon=-1.0)


def test_lowest_token_id_wins_exact_ties() -> None:
    scores = np.array([-2.0, 7.0, 7.0, 6.0, 7.0], dtype=np.float64)
    assert lowest_id_argmax(scores) == 1


def test_streamed_topk_is_score_then_lowest_id_deterministic() -> None:
    ids = np.full((1, 3), -1, dtype=np.int64)
    scores = np.full((1, 3), -np.inf, dtype=np.float64)
    _merge_stream_topk(
        ids,
        scores,
        np.array([[1.0], [5.0], [5.0], [2.0]], dtype=np.float64),
        0,
    )
    _merge_stream_topk(
        ids,
        scores,
        np.array([[5.0], [4.0]], dtype=np.float64),
        4,
    )
    assert ids.tolist() == [[1, 2, 4]]
    assert scores.tolist() == [[5.0, 5.0, 5.0]]


def test_explicit_allowlist_ignores_test_and_rejects_test_split(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="train/validation"):
        allowed_trace_paths(
            tmp_path / "root-does-not-need-to-exist",
            "test",
        )

    trace_root = tmp_path / "corpus"
    trace_root.mkdir()
    expected: list[Path] = []
    for sequence_id in TRAIN_SEQUENCE_IDS:
        path = trace_root / f"{sequence_id}__offset_000"
        path.mkdir()
        expected.append(path.resolve())
    forbidden = trace_root / "technical_test_01__offset_000"
    forbidden.mkdir()

    selected = allowed_trace_paths(trace_root, "train")
    assert selected == tuple(expected)
    assert forbidden.resolve() not in selected
