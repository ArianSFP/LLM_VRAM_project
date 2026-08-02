from __future__ import annotations

import numpy as np
import pytest

from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.adjoint_capture import (
    AdjointSample,
    reject_forbidden_fields,
    sample_digest,
)


def _sample(value: float = 1.0) -> AdjointSample:
    return AdjointSample(
        sequence="train_sequence",
        token_position=3,
        layer=39,
        projection="down",
        candidate=7,
        competitor=9,
        adjoint=np.asarray([value, -2.0], dtype=np.float64),
        trace_sha256="a" * 64,
    )


def test_adjoint_digest_is_deterministic_and_content_bound() -> None:
    assert sample_digest([_sample()]) == sample_digest([_sample()])
    assert sample_digest([_sample()]) != sample_digest([_sample(2.0)])


@pytest.mark.parametrize(
    "payload",
    [
        {"full_hidden": [1.0]},
        {"nested": {"correction_hidden": [1.0]}},
        {"target_logits": [0.0, 1.0]},
        {"exact_hidden_correction": [1.0]},
    ],
)
def test_adjoint_training_rejects_forbidden_deployment_fields(payload: dict) -> None:
    with pytest.raises(ValueError):
        reject_forbidden_fields(payload)
