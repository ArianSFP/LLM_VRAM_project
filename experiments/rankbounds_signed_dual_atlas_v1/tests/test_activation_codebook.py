from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from activation_codebook import (
    ProductCodebookStage,
    ResidualVQModel,
    encode_activation,
    propose_codeword_indices,
    train_residual_product_vq,
)


def _manual_model() -> ResidualVQModel:
    first = ProductCodebookStage(
        0,
        np.array(
            [
                [[0.0, 0.0], [1.0, -1.0]],
                [[0.0, 0.0], [0.5, 0.25]],
            ],
            dtype=np.float64,
        ),
    )
    second = ProductCodebookStage(
        1,
        np.array(
            [
                [[0.0, 0.0], [0.25, 0.25]],
                [[0.0, 0.0], [-0.25, 0.125]],
            ],
            dtype=np.float64,
        ),
    )
    return ResidualVQModel(4, 2, (first, second))


def test_activation_reconstruction_and_residual_norm_containment() -> None:
    model = _manual_model()
    activation = np.array([1.25, -0.75, 0.25, 0.375], dtype=np.float64)
    encoding = encode_activation(model, activation)
    selected_sum = np.zeros_like(activation)
    for record in encoding.stages:
        selected_sum += record.selected_codewords.reshape(-1)
        true_residual = activation - selected_sum
        true_block_norms = np.linalg.norm(true_residual.reshape(2, 2), axis=1)
        assert record.contains_activation(activation)
        assert np.all(record.residual.contains(true_residual))
        assert np.all(record.residual_block_l2_upper >= true_block_norms)
        assert record.residual_l2_upper >= np.linalg.norm(true_residual)


def test_multistage_residual_vq_remains_contained_and_refines() -> None:
    model = _manual_model()
    activation = np.array([1.25, -0.75, 0.25, 0.375], dtype=np.float64)
    encoding = encode_activation(model, activation)
    first, second = encoding.stages
    assert first.contains_activation(activation)
    assert second.contains_activation(activation)
    assert second.residual_l2_upper < first.residual_l2_upper
    assert np.all(second.proposed_indices == np.array([1, 1]))


def test_residual_can_dominate_without_invalidating_containment() -> None:
    stage = ProductCodebookStage(
        0, np.zeros((2, 1, 2), dtype=np.float64)
    )
    model = ResidualVQModel(4, 2, (stage,))
    activation = np.array([32.0, -16.0, 8.0, -4.0], dtype=np.float64)
    record = encode_activation(model, activation).final_stage
    assert record.contains_activation(activation)
    assert record.residual_l2_upper >= np.linalg.norm(activation)
    assert record.residual_l2_upper > 35.0


def test_nearest_proposal_tie_uses_lowest_index() -> None:
    stage = ProductCodebookStage(
        0, np.array([[[-1.0], [1.0]]], dtype=np.float64)
    )
    indices = propose_codeword_indices(np.array([0.0]), stage)
    assert indices.tolist() == [0]


def test_training_is_deterministic() -> None:
    samples = np.array(
        [
            [0.0, 0.0, 1.0, 1.0],
            [0.25, 0.0, 1.0, 0.75],
            [1.0, 1.0, 0.0, 0.0],
            [0.75, 1.0, 0.25, 0.0],
            [-1.0, -1.0, 0.5, 0.5],
            [-0.75, -1.0, 0.5, 0.25],
        ],
        dtype=np.float64,
    )
    left = train_residual_product_vq(
        samples,
        block_size=2,
        codebook_size=2,
        stage_count=2,
        iterations=8,
        seed=20260730,
    )
    right = train_residual_product_vq(
        samples,
        block_size=2,
        codebook_size=2,
        stage_count=2,
        iterations=8,
        seed=20260730,
    )
    assert left.sha256 == right.sha256
    assert all(
        np.array_equal(a.codewords, b.codewords)
        for a, b in zip(left.stages, right.stages, strict=True)
    )
