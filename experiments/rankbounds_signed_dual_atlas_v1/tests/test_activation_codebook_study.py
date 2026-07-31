from __future__ import annotations

from dataclasses import dataclass
import json
import sys
from pathlib import Path

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from activation_codebook import (  # noqa: E402
    CodebookStudyConfiguration,
    ProductCodebookStage,
    ResidualVQModel,
    activation_pool_sha256,
    extract_activation_samples,
    load_persisted_residual_vq_model,
    persist_residual_vq_model,
    samples_matrix,
    study_configurations,
)


@dataclass
class FakeToken:
    split: str
    sequence_id: str
    sample_id: str
    token_position: int
    selected_experts: np.ndarray
    x_down: np.ndarray
    trace_manifest_sha256: str = "a" * 64

    @property
    def authoritative_target(self) -> int:
        raise AssertionError("label field must never be accessed")


def _token(split: str, sequence: str, position: int = 0) -> FakeToken:
    return FakeToken(
        split=split,
        sequence_id=sequence,
        sample_id=f"{sequence}:{position}",
        token_position=position,
        selected_experts=np.arange(8, dtype=np.int64),
        x_down=np.arange(8 * 512, dtype=np.float64).reshape(8, 512) / 1024.0,
    )


def test_label_free_activation_extraction() -> None:
    train, validation = extract_activation_samples(
        (
            _token("train", "tiny_train"),
            _token("validation", "tiny_validation"),
        ),
        strict_frozen_counts=False,
    )
    assert len(train) == 8
    assert len(validation) == 8
    assert samples_matrix(train).shape == (8, 512)
    assert activation_pool_sha256(train) == activation_pool_sha256(train)
    assert train[0].route_signature == "0,1,2,3,4,5,6,7"


@pytest.mark.parametrize(
    ("split", "sequence"),
    (
        ("test", "code_test_01"),
        ("train", "code_test_01"),
        ("validation", "dialogue_test_01"),
    ),
)
def test_test_record_is_rejected(split: str, sequence: str) -> None:
    with pytest.raises(ValueError, match="test|train/validation"):
        extract_activation_samples(
            (_token(split, sequence),),
            strict_frozen_counts=False,
        )


def test_cross_split_sequence_overlap_is_rejected() -> None:
    with pytest.raises(ValueError, match="overlap"):
        extract_activation_samples(
            (
                _token("train", "same_sequence"),
                _token("validation", "same_sequence"),
            ),
            strict_frozen_counts=False,
        )


def test_frozen_study_grid_is_exact() -> None:
    observed = [
        (
            config.block_size,
            config.codebook_size,
            config.stage_count,
            config.iterations,
            config.seed,
        )
        for config in study_configurations()
    ]
    assert observed == [
        (8, 16, 4, 6, 20260730),
        (16, 16, 4, 6, 20260730),
        (32, 16, 4, 6, 20260730),
        (64, 16, 4, 6, 20260730),
        (16, 64, 4, 6, 20260730),
        (16, 256, 2, 4, 20260730),
    ]


def test_persisted_model_roundtrip_and_checksum_failure(
    tmp_path: Path,
) -> None:
    configuration = CodebookStudyConfiguration(
        block_size=16,
        codebook_size=2,
        stage_count=2,
        iterations=3,
    )
    rng = np.random.default_rng(9)
    stages = tuple(
        ProductCodebookStage(
            index,
            rng.normal(size=(32, 2, 16)).astype(np.float64),
        )
        for index in range(2)
    )
    model = ResidualVQModel(
        512,
        16,
        stages,
        training_seed=configuration.seed,
        training_iterations=configuration.iterations,
    )
    model_dir = tmp_path / configuration.model_id
    metadata = persist_residual_vq_model(
        model,
        model_dir,
        work_dir=WORK_DIR,
        configuration=configuration,
        training_pool_sha256="b" * 64,
        build_seconds=1.25,
        serialization_seconds=0.125,
    )
    loaded, loaded_metadata = load_persisted_residual_vq_model(
        model_dir,
        configuration=configuration,
        training_pool_sha256="b" * 64,
    )
    assert loaded.sha256 == model.sha256 == metadata["codebook_sha256"]
    assert loaded_metadata["training_split"] == "train_only"
    assert loaded_metadata["validation_vectors_used_for_training"] == 0
    assert loaded_metadata["test_vectors_used"] == 0

    stage_path = model_dir / "stage_00.f64"
    payload = bytearray(stage_path.read_bytes())
    payload[0] ^= 1
    stage_path.write_bytes(payload)
    with pytest.raises(ValueError, match="checksum"):
        load_persisted_residual_vq_model(
            model_dir,
            configuration=configuration,
            training_pool_sha256="b" * 64,
        )


def test_persistence_rejects_output_outside_work_dir(tmp_path: Path) -> None:
    configuration = CodebookStudyConfiguration(16, 1, 1, 1)
    stage = ProductCodebookStage(
        0, np.zeros((32, 1, 16), dtype=np.float64)
    )
    model = ResidualVQModel(
        512,
        16,
        (stage,),
        training_seed=configuration.seed,
        training_iterations=1,
    )
    with pytest.raises(ValueError, match="escapes WORK_DIR"):
        persist_residual_vq_model(
            model,
            Path.home() / "forbidden_activation_model",
            work_dir=WORK_DIR,
            configuration=configuration,
            training_pool_sha256="c" * 64,
            build_seconds=0.0,
            serialization_seconds=0.0,
        )

